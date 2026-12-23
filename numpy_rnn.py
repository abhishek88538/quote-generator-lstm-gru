"""Pure-NumPy inference engine for Keras LSTM and GRU next-word models.

Zero TensorFlow/Keras dependency at runtime so the Streamlit app runs reliably
in any Python environment (3.11/3.12/3.13+) and on Streamlit Community Cloud.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    # Numerically stable sigmoid
    x_clip = np.clip(x, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x)


class SimpleTokenizer:
    """Lightweight JSON-backed replacement for Keras Tokenizer at inference time."""

    def __init__(self, word_index: dict[str, int], num_words: int, oov_token: str = "<OOV>"):
        self.word_index = word_index
        self.num_words = int(num_words)
        self.oov_token = oov_token
        self.oov_index = word_index.get(oov_token)

    @classmethod
    def from_json(cls, path: str | Path) -> "SimpleTokenizer":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(
            word_index=data["word_index"],
            num_words=int(data["num_words"]),
            oov_token=data.get("oov_token", "<OOV>"),
        )

    def texts_to_sequences(self, texts: list[str]) -> list[list[int]]:
        sequences: list[list[int]] = []
        for text in texts:
            seq: list[int] = []
            for word in text.split():
                idx = self.word_index.get(word)
                if idx is not None and idx < self.num_words:
                    seq.append(idx)
                elif self.oov_index is not None and self.oov_index < self.num_words:
                    seq.append(self.oov_index)
            sequences.append(seq)
        return sequences


class NumpyRNNModel:
    """Drop-in pure-NumPy forward pass matching Keras Embedding -> LSTM/GRU -> Dense."""

    def __init__(self, architecture: str, weights_path: str | Path):
        self.architecture = architecture.upper()
        data = np.load(weights_path)
        self.embedding = data["embedding"].astype(np.float32)
        self.kernel = data["kernel"].astype(np.float32)
        self.recurrent_kernel = data["recurrent_kernel"].astype(np.float32)
        self.rnn_bias = data["rnn_bias"].astype(np.float32)
        self.dense_kernel = data["dense_kernel"].astype(np.float32)
        self.dense_bias = data["dense_bias"].astype(np.float32)
        self.units = int(self.recurrent_kernel.shape[0])

    def _forward_lstm(self, x_seq: np.ndarray) -> np.ndarray:
        u = self.units
        h = np.zeros(u, dtype=np.float32)
        c = np.zeros(u, dtype=np.float32)
        k, rk, b = self.kernel, self.recurrent_kernel, self.rnn_bias

        for t in range(x_seq.shape[0]):
            z = x_seq[t] @ k + h @ rk + b
            i = _sigmoid(z[:u])
            f = _sigmoid(z[u : 2 * u])
            c_hat = np.tanh(z[2 * u : 3 * u])
            o = _sigmoid(z[3 * u :])
            c = f * c + i * c_hat
            h = o * np.tanh(c)
        return h

    def _forward_gru(self, x_seq: np.ndarray) -> np.ndarray:
        u = self.units
        h = np.zeros(u, dtype=np.float32)
        k, rk = self.kernel, self.recurrent_kernel
        b_in, b_rec = self.rnn_bias[0], self.rnn_bias[1]

        for t in range(x_seq.shape[0]):
            matrix_x = x_seq[t] @ k + b_in
            matrix_inner = h @ rk + b_rec

            z = _sigmoid(matrix_x[:u] + matrix_inner[:u])
            r = _sigmoid(matrix_x[u : 2 * u] + matrix_inner[u : 2 * u])
            hh = np.tanh(matrix_x[2 * u :] + r * matrix_inner[2 * u :])
            h = z * h + (1.0 - z) * hh
        return h

    def predict(self, padded_batch: np.ndarray, verbose: int = 0) -> np.ndarray:
        """Return softmax probability rows with shape (batch, vocab_size)."""
        outputs = np.empty((padded_batch.shape[0], self.dense_bias.shape[0]), dtype=np.float32)
        for row_idx in range(padded_batch.shape[0]):
            x_seq = self.embedding[padded_batch[row_idx]]
            if self.architecture == "LSTM":
                h = self._forward_lstm(x_seq)
            elif self.architecture == "GRU":
                h = self._forward_gru(x_seq)
            else:
                raise ValueError(f"Unsupported architecture: {self.architecture}")
            logits = h @ self.dense_kernel + self.dense_bias
            outputs[row_idx] = _softmax(logits)
        return outputs
