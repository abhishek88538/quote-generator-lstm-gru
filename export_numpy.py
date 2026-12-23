"""Export trained Keras LSTM/GRU models and tokenizer to lightweight NumPy/JSON files.

Also numerically verifies that the pure-NumPy forward pass matches Keras output.
"""

import json
import os
import pickle
from pathlib import Path

import numpy as np

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import tensorflow as tf  # noqa: E402

from numpy_rnn import NumpyRNNModel, SimpleTokenizer  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"


def export_tokenizer(metrics: dict):
    tok_path = MODELS_DIR / "tokenizer.pkl"
    with open(tok_path, "rb") as f:
        tok = pickle.load(f)

    vocab_size = int(metrics["hyperparameters"]["vocab_size"])
    vocab_payload = {
        "num_words": vocab_size,
        "oov_token": tok.oov_token or "<OOV>",
        "word_index": {
            word: int(idx)
            for word, idx in tok.word_index.items()
            if int(idx) < vocab_size
        },
    }
    vocab_out = MODELS_DIR / "vocab.json"
    with open(vocab_out, "w", encoding="utf-8") as f:
        json.dump(vocab_payload, f)
    print(f"Exported {vocab_out.name}: {len(vocab_payload['word_index'])} words ({vocab_out.stat().st_size / 1024:.1f} KB)")
    return tok, SimpleTokenizer.from_json(vocab_out)


def export_model(name: str, max_len: int, vocab_size: int) -> tuple[str, float]:
    keras_path = MODELS_DIR / f"{name.lower()}_model.keras"
    model = tf.keras.models.load_model(keras_path, compile=False)

    # Layer order: Embedding, SpatialDropout1D, LSTM/GRU, Dropout, Dense
    emb_w = model.layers[0].get_weights()[0].astype(np.float32)
    rnn_w = model.layers[2].get_weights()
    dense_k, dense_b = model.layers[4].get_weights()

    kernel = rnn_w[0].astype(np.float32)
    recurrent_kernel = rnn_w[1].astype(np.float32)
    rnn_bias = rnn_w[2].astype(np.float32)

    out_path = MODELS_DIR / f"{name.lower()}_weights.npz"
    np.savez_compressed(
        out_path,
        embedding=emb_w,
        kernel=kernel,
        recurrent_kernel=recurrent_kernel,
        rnn_bias=rnn_bias,
        dense_kernel=dense_k.astype(np.float32),
        dense_bias=dense_b.astype(np.float32),
    )
    size_mb = round(out_path.stat().st_size / (1024 * 1024), 2)

    # Verify numerical equivalence against Keras on random token sequences
    np_model = NumpyRNNModel(name, out_path)
    rng = np.random.default_rng(42)
    test_batch = rng.integers(0, vocab_size, size=(8, max_len), dtype=np.int32)
    test_batch[:, :10] = 0  # exercise pre-padding too

    keras_probs = model.predict(test_batch, verbose=0)
    numpy_probs = np_model.predict(test_batch)
    max_diff = float(np.max(np.abs(keras_probs - numpy_probs)))
    assert max_diff < 1e-5, f"{name} mismatch too large: {max_diff}"

    print(f"Verified {name}: {out_path.name} ({size_mb} MB) | max_abs_diff={max_diff:.2e}")
    return f"models/{out_path.name}", size_mb


def main():
    metrics_path = MODELS_DIR / "metrics.json"
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    max_len = int(metrics["hyperparameters"]["max_len"])
    vocab_size = int(metrics["hyperparameters"]["vocab_size"])

    keras_tok, simple_tok = export_tokenizer(metrics)
    sample_texts = ["life is", "don't stop believing", "unknownword123 the world"]
    assert keras_tok.texts_to_sequences(sample_texts) == simple_tok.texts_to_sequences(sample_texts)
    print("Verified SimpleTokenizer matches Keras Tokenizer exactly!")

    for name in ("LSTM", "GRU"):
        rel_path, size_mb = export_model(name, max_len, vocab_size)
        metrics["models"][name]["weights_file"] = rel_path
        metrics["models"][name]["weights_size_mb"] = size_mb

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print("Updated models/metrics.json with NumPy weights metadata.")


if __name__ == "__main__":
    main()
