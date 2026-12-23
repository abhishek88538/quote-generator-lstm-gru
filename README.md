# Quote Next-Word Generator (LSTM vs GRU)

An interactive deep learning web application built with **TensorFlow/Keras** and **Streamlit** that predicts the next word and generates quote continuations using both **LSTM** and **GRU** recurrent neural networks.

## Features

- **Generate Quote** — Enter any starting phrase (or pick a quick prompt), choose **LSTM** or **GRU**, switch between **Temperature Sampling** and **Greedy (Argmax)** decoding, and view top-K next-word probability bars plus a step-by-step generation trace.
- **Compare LSTM vs GRU** — Run both architectures side by side on the same seed phrase and compare next-word predictions, confidence scores, perplexity, and generated text.
- **Training & Architecture** — Explore validation loss and Top-1 / Top-5 accuracy curves, dataset statistics, and hyperparameters loaded dynamically from `models/metrics.json`.
- **Zero-TensorFlow Inference Runtime** — Models are trained with TensorFlow/Keras (`train.py`) and exported to compressed NumPy weights + JSON vocabulary (`export_numpy.py`), matching Keras output to `< 1e-6` max error. The Streamlit app runs with **zero TensorFlow/Keras/pickle dependencies** in any Python version (3.11/3.12/3.13+) and boots in under a second on Streamlit Community Cloud!

## Model Performance

Trained on **3,024 usable quotes** (`1,005` authors, `74,979` training transitions, `8,330` validation transitions, `5,000`-word vocabulary covering `93.72%` of tokens, `30`-token sliding context window):

| Model | Parameters | Size (MB) | Best Epoch | Train Time (s) | Val Loss | Val Top-1 Acc | Val Top-5 Acc | Val Perplexity |
|-------|------------|-----------|------------|----------------|----------|---------------|---------------|----------------|
| **LSTM** | `1,063,816` | `4.08` | `6 / 9` | `248.3` | `5.6667` | `12.26%` | `28.43%` | `289.09` |
| **GRU** | `1,039,496` | `3.99` | `5 / 8` | `156.7` | **`5.5784`** | **`13.12%`** | **`29.35%`** | **`264.66`** |

> On this dataset, **GRU** trained **~37% faster** with fewer parameters while achieving lower validation loss/perplexity and higher Top-1 & Top-5 accuracy than LSTM.

## Architecture

Both models share the same preprocessing pipeline and layer structure:

```text
Input Tokens (batch, 30)
  └─ Embedding(vocab_size=5000, output_dim=64)
  └─ SpatialDropout1D(0.15)
  └─ LSTM(128)  OR  GRU(128)
  └─ Dropout(0.25)
  └─ Dense(vocab_size=5000, activation="softmax")
```

- **Optimizer:** Adam (`lr=0.003`) with `ReduceLROnPlateau`
- **Callbacks:** `EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)`
- **Saved format:** Native `.keras` models with `include_optimizer=False` for fast cloning and deployment

## Project Structure

```text
quote-generator-lstm-gru/
├── app.py                           # Streamlit web application (zero-TF runtime)
├── numpy_rnn.py                     # Pure-NumPy LSTM/GRU forward pass & tokenizer
├── export_numpy.py                  # Exports .keras models to .npz + vocab.json
├── train.py                         # Reproducible LSTM & GRU training script
├── text_utils.py                    # Shared cleaning & generation utilities
├── requirements.txt                 # Lightweight deployment dependencies
├── .streamlit/
│   └── config.toml                  # Dark editorial Streamlit theme
├── data/
│   └── qoute_dataset.csv            # Quotes dataset (3,038 rows)
├── models/
│   ├── lstm_weights.npz             # Pure-NumPy LSTM weights (3.74 MB)
│   ├── gru_weights.npz              # Pure-NumPy GRU weights (3.67 MB)
│   ├── vocab.json                   # JSON vocabulary (80 KB)
│   ├── lstm_model.keras             # Trained Keras LSTM model (4.08 MB)
│   ├── gru_model.keras              # Trained Keras GRU model (3.99 MB)
│   ├── tokenizer.pkl                # Fitted Keras tokenizer
│   ├── max_len.pkl                  # Context window length (30)
│   └── metrics.json                 # Training history, metrics, and dataset stats
├── Project with LSTM and GRU.ipynb  # Original exploration notebook
└── RNN.ipynb                        # SimpleRNN sentiment demo notebook
```

## Run Locally

```bash
git clone https://github.com/abhishek88538/quote-generator-lstm-gru.git
cd quote-generator-lstm-gru
pip install -r requirements.txt
streamlit run app.py
```

To retrain both models from scratch:

```bash
python train.py
```

## Deploy on Streamlit Community Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
2. Click **Create app** → select repository `abhishek88538/quote-generator-lstm-gru`.
3. Set branch to `main` and main file path to `app.py`.
4. Click **Deploy!** (all trained models and `requirements.txt` are already included in the repo).

## Notes

- The original `lstm_model.h5` exported during initial exploration was unbuilt/untrained (`0` weights, `14.9 KB`), so both **LSTM** and **GRU** were properly trained with a 30-word sliding context window and validation early stopping via `train.py`.

