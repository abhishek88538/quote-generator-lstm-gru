"""Train LSTM and GRU next-word prediction models on the quotes dataset."""

import json
import math
import os
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import GRU, LSTM, Dense, Dropout, Embedding, SpatialDropout1D
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

from text_utils import OOV_TOKEN, clean_text, generate_text

SEED = 42
VOCAB_SIZE = 5000
MAX_LEN = 30
EMBEDDING_DIM = 64
RNN_UNITS = 128
EPOCHS = 18
BATCH_SIZE = 256
VAL_SPLIT = 0.1
LEARNING_RATE = 3e-3

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_CANDIDATES = [
    BASE_DIR / "data" / "qoute_dataset.csv",
    Path(r"C:\Users\abhis\Downloads\qoute_dataset.csv"),
]


def locate_dataset() -> Path:
    for path in DATA_CANDIDATES:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Could not find qoute_dataset.csv in ./data/ or Downloads folder."
    )


def prepare_data(csv_path: Path):
    df = pd.read_csv(csv_path)
    raw_quotes = df["quote"].dropna().astype(str)
    cleaned_quotes = raw_quotes.map(clean_text)
    cleaned_quotes = cleaned_quotes[cleaned_quotes.str.split().str.len() >= 2]

    word_lengths = cleaned_quotes.str.split().str.len()
    tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token=OOV_TOKEN, filters="")
    tokenizer.fit_on_texts(cleaned_quotes)

    effective_vocab = min(VOCAB_SIZE, len(tokenizer.word_index) + 1)
    oov_idx = tokenizer.word_index.get(OOV_TOKEN, 1)

    sequences = tokenizer.texts_to_sequences(cleaned_quotes)

    X_list, y_list = [], []
    total_tokens = 0
    kept_tokens = 0
    for seq in sequences:
        total_tokens += len(seq)
        for i in range(1, len(seq)):
            target = seq[i]
            # Train only on in-vocabulary real words (skip OOV target)
            if 0 < target < effective_vocab and target != oov_idx:
                ctx = seq[max(0, i - MAX_LEN) : i]
                X_list.append(ctx)
                y_list.append(target)
                kept_tokens += 1

    X = pad_sequences(X_list, maxlen=MAX_LEN, padding="pre", dtype="int32")
    y = np.array(y_list, dtype=np.int32)

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(X))
    X, y = X[perm], y[perm]

    val_size = int(len(X) * VAL_SPLIT)
    X_val, y_val = X[:val_size], y[:val_size]
    X_train, y_train = X[val_size:], y[val_size:]

    dataset_stats = {
        "raw_rows": int(len(df)),
        "usable_quotes": int(len(cleaned_quotes)),
        "unique_authors": int(df["Author"].dropna().nunique()) if "Author" in df.columns else 0,
        "total_tokens": int(total_tokens),
        "unique_words_raw": int(len(tokenizer.word_index)),
        "vocab_size": int(effective_vocab),
        "vocab_coverage_pct": round(100.0 * kept_tokens / max(total_tokens, 1), 2),
        "max_len": int(MAX_LEN),
        "num_train_samples": int(len(X_train)),
        "num_val_samples": int(len(X_val)),
        "quote_len_median": float(np.median(word_lengths)),
        "quote_len_p90": float(np.percentile(word_lengths, 90)),
        "quote_len_max": int(word_lengths.max()),
    }
    return tokenizer, effective_vocab, X_train, y_train, X_val, y_val, dataset_stats


def build_model(architecture: str, vocab_size: int) -> Sequential:
    model = Sequential(name=f"{architecture.lower()}_quote_generator")
    model.add(Embedding(input_dim=vocab_size, output_dim=EMBEDDING_DIM))
    model.add(SpatialDropout1D(0.15))
    if architecture.upper() == "LSTM":
        model.add(LSTM(RNN_UNITS))
    elif architecture.upper() == "GRU":
        model.add(GRU(RNN_UNITS))
    else:
        raise ValueError(f"Unsupported architecture: {architecture}")
    model.add(Dropout(0.25))
    model.add(Dense(vocab_size, activation="softmax"))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.SparseTopKCategoricalAccuracy(k=5, name="top5_acc"),
        ],
    )
    return model


def train_one(
    architecture: str,
    vocab_size: int,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
):
    print(f"\n{'=' * 60}\nTraining {architecture} model...\n{'=' * 60}")
    model = build_model(architecture, vocab_size)
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-4, verbose=1),
    ]

    t0 = time.time()
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1,
    )
    elapsed = time.time() - t0

    val_loss, val_acc, val_top5 = model.evaluate(X_val, y_val, batch_size=BATCH_SIZE, verbose=0)
    perplexity = math.exp(min(val_loss, 20.0))

    model_path = MODELS_DIR / f"{architecture.lower()}_model.keras"
    model.save(model_path, include_optimizer=False)
    file_size_mb = model_path.stat().st_size / (1024 * 1024)

    summary = {
        "architecture": architecture,
        "model_file": f"models/{model_path.name}",
        "file_size_mb": round(file_size_mb, 2),
        "params": int(model.count_params()),
        "epochs_run": int(len(history.history["loss"])),
        "best_epoch": int(np.argmin(history.history["val_loss"]) + 1),
        "train_time_sec": round(elapsed, 1),
        "val_loss": round(float(val_loss), 4),
        "val_accuracy": round(float(val_acc), 4),
        "val_top5_accuracy": round(float(val_top5), 4),
        "val_perplexity": round(float(perplexity), 2),
        "history": {
            k: [round(float(v), 4) for v in vals]
            for k, vals in history.history.items()
        },
    }
    print(
        f"{architecture} done in {elapsed:.1f}s | val_loss={val_loss:.4f} | "
        f"val_acc={val_acc:.4f} | val_top5={val_top5:.4f} | ppl={perplexity:.2f} | "
        f"size={file_size_mb:.2f} MB"
    )
    return model, summary


def main():
    os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = locate_dataset()
    print(f"Loading dataset from: {csv_path}")

    tokenizer, vocab_size, X_train, y_train, X_val, y_val, dataset_stats = prepare_data(csv_path)
    print("Dataset stats:", json.dumps(dataset_stats, indent=2))

    # Save tokenizer and max_len cleanly
    with open(MODELS_DIR / "tokenizer.pkl", "wb") as f:
        pickle.dump(tokenizer, f)
    with open(MODELS_DIR / "max_len.pkl", "wb") as f:
        pickle.dump(MAX_LEN, f)

    lstm_model, lstm_metrics = train_one("LSTM", vocab_size, X_train, y_train, X_val, y_val)
    gru_model, gru_metrics = train_one("GRU", vocab_size, X_train, y_train, X_val, y_val)

    # Generate quick qualitative sanity-check samples
    sample_seeds = ["life is", "love is the", "you must be", "the world as"]
    samples = {}
    for seed in sample_seeds:
        lstm_text, _ = generate_text(lstm_model, tokenizer, seed, MAX_LEN, vocab_size, n_words=8, greedy=True)
        gru_text, _ = generate_text(gru_model, tokenizer, seed, MAX_LEN, vocab_size, n_words=8, greedy=True)
        samples[seed] = {"LSTM": lstm_text, "GRU": gru_text}
        print(f"Seed '{seed}':\n  LSTM -> {lstm_text}\n  GRU  -> {gru_text}")

    metadata = {
        "dataset": dataset_stats,
        "hyperparameters": {
            "vocab_size": vocab_size,
            "max_len": MAX_LEN,
            "embedding_dim": EMBEDDING_DIM,
            "rnn_units": RNN_UNITS,
            "batch_size": BATCH_SIZE,
            "max_epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "val_split": VAL_SPLIT,
        },
        "models": {
            "LSTM": lstm_metrics,
            "GRU": gru_metrics,
        },
        "samples": samples,
    }

    with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved all models and metrics to: {MODELS_DIR}")


if __name__ == "__main__":
    main()

