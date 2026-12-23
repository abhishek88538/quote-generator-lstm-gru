"""Streamlit web app for Next-Word Quote Generation using LSTM and GRU."""

import json
import pickle
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from text_utils import clean_text, generate_text, predict_next_word_probs

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

SEED_PRESETS = [
    "life is",
    "love is the",
    "you must be",
    "the world as",
    "happiness is",
    "never give up",
    "it is our choices",
    "dream as if",
]

st.set_page_config(
    page_title="Quote Generator | LSTM & GRU",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .hero-subtitle {
        color: #A7B0C0;
        font-size: 1.05rem;
        margin-top: -0.6rem;
        margin-bottom: 1.2rem;
    }
    .quote-card {
        background: linear-gradient(135deg, rgba(124, 92, 255, 0.14), rgba(22, 27, 38, 0.95));
        border: 1px solid rgba(124, 92, 255, 0.38);
        border-radius: 14px;
        padding: 1.4rem 1.6rem;
        margin: 0.6rem 0 1.2rem 0;
    }
    .quote-label {
        color: #A594FF;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 0.5rem;
    }
    .quote-text {
        color: #F5F7FB;
        font-size: 1.32rem;
        line-height: 1.55;
        font-style: italic;
        margin: 0;
    }
    .seed-span {
        color: #C7CEDC;
        font-weight: 500;
    }
    .gen-span {
        color: #FFFFFF;
        font-weight: 700;
    }
    .compare-card {
        background: #161B26;
        border: 1px solid rgba(255, 255, 255, 0.10);
        border-radius: 12px;
        padding: 1.15rem 1.3rem;
        min-height: 160px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading LSTM & GRU models...")
def load_artifacts():
    import tensorflow as tf

    metrics_path = MODELS_DIR / "metrics.json"
    tokenizer_path = MODELS_DIR / "tokenizer.pkl"
    max_len_path = MODELS_DIR / "max_len.pkl"

    missing = [p.name for p in (metrics_path, tokenizer_path, max_len_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing trained artifacts in models/: {', '.join(missing)}. Run `python train.py` first."
        )

    with open(metrics_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    with open(tokenizer_path, "rb") as f:
        tokenizer = pickle.load(f)
    with open(max_len_path, "rb") as f:
        max_len = int(pickle.load(f))

    models = {}
    for name in ("LSTM", "GRU"):
        model_rel = metadata["models"][name]["model_file"]
        model_path = BASE_DIR / model_rel
        if not model_path.exists():
            raise FileNotFoundError(f"Missing model file: {model_path}")
        models[name] = tf.keras.models.load_model(model_path, compile=False)

    vocab_size = int(metadata["hyperparameters"]["vocab_size"])
    return models, tokenizer, max_len, vocab_size, metadata


def make_prob_chart(candidates: list[tuple[str, float]], color: str = "#7C5CFF") -> alt.Chart:
    df = pd.DataFrame(candidates, columns=["Word", "Probability"])
    df["Percent"] = (df["Probability"] * 100).round(2)
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=5, color=color)
        .encode(
            x=alt.X("Percent:Q", title="Probability (%)"),
            y=alt.Y("Word:N", sort="-x", title=None),
            tooltip=["Word:N", alt.Tooltip("Percent:Q", format=".2f", title="Prob (%)")],
        )
        .properties(height=max(200, len(df) * 32))
    )


def format_quote_html(seed: str, full_text: str) -> str:
    seed_clean = seed.strip()
    if full_text.lower().startswith(seed_clean.lower()):
        generated_part = full_text[len(seed_clean) :]
        return (
            f'<span class="seed-span">&ldquo;{seed_clean}</span>'
            f'<span class="gen-span">{generated_part}&rdquo;</span>'
        )
    return f'<span class="gen-span">&ldquo;{full_text}&rdquo;</span>'


def set_seed_preset(preset: str):
    st.session_state["seed_input"] = preset
    st.session_state["cmp_seed_input"] = preset


def main():
    try:
        models, tokenizer, max_len, vocab_size, metadata = load_artifacts()
    except Exception as exc:
        st.error(f"Failed to load models: {exc}")
        st.stop()

    dataset = metadata["dataset"]
    hparams = metadata["hyperparameters"]
    lstm_meta = metadata["models"]["LSTM"]
    gru_meta = metadata["models"]["GRU"]

    if "seed_input" not in st.session_state:
        st.session_state["seed_input"] = "life is"
    if "cmp_seed_input" not in st.session_state:
        st.session_state["cmp_seed_input"] = "life is"

    # Header
    st.title("✨ Quote Next-Word Generator")
    st.markdown(
        '<p class="hero-subtitle">'
        "Interactive Deep Learning app comparing <b>LSTM</b> and <b>GRU</b> recurrent neural networks "
        "trained on thousands of famous quotes."
        "</p>",
        unsafe_allow_html=True,
    )

    # Sidebar controls
    with st.sidebar:
        st.header("Generation Settings")
        selected_model = st.radio(
            "Model Architecture",
            options=["LSTM", "GRU"],
            index=0,
            horizontal=True,
            help="Choose which recurrent network powers the Generate tab.",
        )
        n_words = st.slider("Words to generate", min_value=1, max_value=30, value=12)
        sampling_mode = st.radio(
            "Decoding Strategy",
            options=["Temperature Sampling", "Greedy (Argmax)"],
            index=0,
            help="Greedy always picks the highest-probability word; sampling adds creative variety.",
        )
        greedy = sampling_mode.startswith("Greedy")
        temperature = st.slider(
            "Temperature",
            min_value=0.2,
            max_value=1.5,
            value=0.8,
            step=0.1,
            disabled=greedy,
            help="Lower = more focused & predictable; Higher = more creative & diverse.",
        )
        top_k = st.slider("Top-K next-word candidates", min_value=3, max_value=12, value=8)

        st.divider()
        st.subheader("Quick Seed Prompts")
        preset_cols = st.columns(2)
        for idx, preset in enumerate(SEED_PRESETS):
            preset_cols[idx % 2].button(
                preset,
                key=f"preset_{idx}",
                width="stretch",
                on_click=set_seed_preset,
                args=(preset,),
            )

        st.divider()
        st.caption(
            f"Vocab: `{vocab_size:,}` words • Context: `{max_len}` tokens • "
            f"Quotes: `{dataset['usable_quotes']:,}`"
        )

    tab_gen, tab_cmp, tab_metrics = st.tabs(
        ["🪄 Generate Quote", "⚔️ Compare LSTM vs GRU", "📊 Training & Architecture"]
    )

    # ---------- TAB 1: GENERATE QUOTE ----------
    with tab_gen:
        col_input, col_btn = st.columns([4, 1], vertical_alignment="bottom")
        with col_input:
            seed_text = st.text_input(
                "Enter a starting phrase",
                key="seed_input",
                placeholder="e.g., love is the",
            )
        with col_btn:
            generate_clicked = st.button(
                "Generate Quote", type="primary", width="stretch"
            )

        if not seed_text.strip():
            st.info("Enter a starting phrase or pick a preset from the sidebar to generate text.")
        else:
            cleaned_seed = clean_text(seed_text)
            if not cleaned_seed:
                st.warning("Please enter at least one alphabetic word.")
            else:
                model = models[selected_model]
                # Trigger generation automatically on first load or when button/settings change
                next_word, top_candidates = predict_next_word_probs(
                    model=model,
                    tokenizer=tokenizer,
                    seed_text=seed_text,
                    max_len=max_len,
                    vocab_size=vocab_size,
                    top_k=top_k,
                    temperature=temperature,
                    greedy=greedy,
                )

                # Store generation per click or initial seed change
                gen_key = (selected_model, seed_text.strip(), n_words, round(temperature, 2), greedy)
                if generate_clicked or st.session_state.get("last_gen_key") != gen_key:
                    full_text, steps = generate_text(
                        model=model,
                        tokenizer=tokenizer,
                        seed_text=seed_text,
                        max_len=max_len,
                        vocab_size=vocab_size,
                        n_words=n_words,
                        temperature=temperature,
                        greedy=greedy,
                    )
                    st.session_state["last_gen_key"] = gen_key
                    st.session_state["last_gen_result"] = (full_text, steps)

                full_text, steps = st.session_state["last_gen_result"]

                st.markdown(
                    f"""
                    <div class="quote-card">
                        <div class="quote-label">{selected_model} &bull; {sampling_mode}</div>
                        <p class="quote-text">{format_quote_html(seed_text, full_text)}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Top Predicted Next Word", f'"{next_word}"' if next_word else "—")
                m2.metric(
                    "Top Candidate Prob",
                    f"{top_candidates[0][1] * 100:.1f}%" if top_candidates else "—",
                )
                m3.metric("Words Generated", len(steps))
                m4.metric("Model Val Perplexity", f"{metadata['models'][selected_model]['val_perplexity']:.1f}")

                left, right = st.columns([1.2, 1])
                with left:
                    st.subheader(f"Top-{len(top_candidates)} Next-Word Probabilities")
                    if top_candidates:
                        color = "#7C5CFF" if selected_model == "LSTM" else "#00C2A8"
                        st.altair_chart(make_prob_chart(top_candidates, color=color), width="stretch")
                with right:
                    st.subheader("Step-by-Step Trace")
                    if steps:
                        trace_df = pd.DataFrame(
                            [
                                {
                                    "Step": s["step"],
                                    "Chosen Word": s["word"],
                                    "Confidence": f"{s['probability'] * 100:.1f}%",
                                    "Top Alternatives": ", ".join(w for w, _ in s["top_5"][:3]),
                                }
                                for s in steps
                            ]
                        )
                        st.dataframe(trace_df, hide_index=True, width="stretch", height=290)

    # ---------- TAB 2: COMPARE LSTM VS GRU ----------
    with tab_cmp:
        st.subheader("Side-by-Side Architecture Comparison")
        cmp_seed = st.text_input(
            "Seed phrase to compare both models",
            key="cmp_seed_input",
        )
        cmp_words = st.slider("Comparison length (words)", 3, 25, 10, key="cmp_words")

        if st.button("Run Comparison", type="primary") or cmp_seed.strip():
            if not clean_text(cmp_seed):
                st.warning("Please enter at least one alphabetic word.")
            else:
                col_lstm, col_gru = st.columns(2)
                for col, name, accent in (
                    (col_lstm, "LSTM", "#7C5CFF"),
                    (col_gru, "GRU", "#00C2A8"),
                ):
                    with col:
                        full_text, _ = generate_text(
                            model=models[name],
                            tokenizer=tokenizer,
                            seed_text=cmp_seed,
                            max_len=max_len,
                            vocab_size=vocab_size,
                            n_words=cmp_words,
                            temperature=temperature,
                            greedy=greedy,
                        )
                        next_w, cands = predict_next_word_probs(
                            model=models[name],
                            tokenizer=tokenizer,
                            seed_text=cmp_seed,
                            max_len=max_len,
                            vocab_size=vocab_size,
                            top_k=5,
                            temperature=temperature,
                            greedy=greedy,
                        )
                        m_info = metadata["models"][name]
                        st.markdown(
                            f"""
                            <div class="compare-card" style="border-top: 3px solid {accent};">
                                <div class="quote-label" style="color: {accent};">{name} Model &bull; PPL {m_info['val_perplexity']}</div>
                                <p class="quote-text" style="font-size: 1.12rem;">{format_quote_html(cmp_seed, full_text)}</p>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        c1, c2 = st.columns(2)
                        c1.metric("Next Word", f'"{next_w}"' if next_w else "—")
                        c2.metric("Top-5 Val Acc", f"{m_info['val_top5_accuracy'] * 100:.2f}%")
                        if cands:
                            st.altair_chart(make_prob_chart(cands, color=accent), width="stretch")

    # ---------- TAB 3: TRAINING & ARCHITECTURE ----------
    with tab_metrics:
        st.subheader("Model Performance Summary")
        summary_df = pd.DataFrame(
            [
                {
                    "Model": name,
                    "Parameters": f"{info['params']:,}",
                    "Size (MB)": info["file_size_mb"],
                    "Best Epoch": f"{info['best_epoch']} / {info['epochs_run']}",
                    "Train Time (s)": info["train_time_sec"],
                    "Val Loss": info["val_loss"],
                    "Val Acc (Top-1)": f"{info['val_accuracy'] * 100:.2f}%",
                    "Val Acc (Top-5)": f"{info['val_top5_accuracy'] * 100:.2f}%",
                    "Val Perplexity": info["val_perplexity"],
                }
                for name, info in (("LSTM", lstm_meta), ("GRU", gru_meta))
            ]
        )
        st.dataframe(summary_df, hide_index=True, width="stretch")

        st.subheader("Training & Validation Curves")
        rows = []
        for name, info in (("LSTM", lstm_meta), ("GRU", gru_meta)):
            hist = info["history"]
            for ep in range(len(hist["loss"])):
                rows.append(
                    {
                        "Epoch": ep + 1,
                        "Model": name,
                        "Train Loss": hist["loss"][ep],
                        "Val Loss": hist["val_loss"][ep],
                        "Train Acc": hist["accuracy"][ep] * 100,
                        "Val Acc": hist["val_accuracy"][ep] * 100,
                        "Val Top-5 Acc": hist["val_top5_acc"][ep] * 100,
                    }
                )
        hist_df = pd.DataFrame(rows)

        c_loss, c_acc = st.columns(2)
        with c_loss:
            loss_long = hist_df.melt(
                id_vars=["Epoch", "Model"],
                value_vars=["Train Loss", "Val Loss"],
                var_name="Split",
                value_name="Loss",
            )
            chart_loss = (
                alt.Chart(loss_long)
                .mark_line(point=True)
                .encode(
                    x="Epoch:Q",
                    y=alt.Y("Loss:Q", scale=alt.Scale(zero=False)),
                    color=alt.Color("Model:N", scale=alt.Scale(domain=["LSTM", "GRU"], range=["#7C5CFF", "#00C2A8"])),
                    strokeDash="Split:N",
                    tooltip=["Model", "Split", "Epoch", alt.Tooltip("Loss:Q", format=".4f")],
                )
                .properties(title="Cross-Entropy Loss", height=300)
            )
            st.altair_chart(chart_loss, width="stretch")

        with c_acc:
            acc_long = hist_df.melt(
                id_vars=["Epoch", "Model"],
                value_vars=["Val Acc", "Val Top-5 Acc"],
                var_name="Metric",
                value_name="Accuracy (%)",
            )
            chart_acc = (
                alt.Chart(acc_long)
                .mark_line(point=True)
                .encode(
                    x="Epoch:Q",
                    y=alt.Y("Accuracy (%):Q"),
                    color=alt.Color("Model:N", scale=alt.Scale(domain=["LSTM", "GRU"], range=["#7C5CFF", "#00C2A8"])),
                    strokeDash="Metric:N",
                    tooltip=["Model", "Metric", "Epoch", alt.Tooltip("Accuracy (%):Q", format=".2f")],
                )
                .properties(title="Validation Accuracy (Top-1 & Top-5)", height=300)
            )
            st.altair_chart(chart_acc, width="stretch")

        st.subheader("Dataset & Pipeline Details")
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Usable Quotes", f"{dataset['usable_quotes']:,}")
        d2.metric("Unique Authors", f"{dataset['unique_authors']:,}")
        d3.metric("Train Transitions", f"{dataset['num_train_samples']:,}")
        d4.metric("Vocab Coverage", f"{dataset['vocab_coverage_pct']:.1f}%")

        with st.expander("Architecture & Hyperparameters"):
            st.markdown(
                f"""
                Both models share the exact same preprocessing, sliding context window (`{hparams['max_len']}` tokens),
                embedding layer, and vocabulary (`{hparams['vocab_size']:,}` words):

                ```text
                Input Tokens (batch, {hparams['max_len']})
                  └─ Embedding(vocab_size={hparams['vocab_size']}, dim={hparams['embedding_dim']})
                  └─ SpatialDropout1D(0.15)
                  └─ LSTM({hparams['rnn_units']})  OR  GRU({hparams['rnn_units']})
                  └─ Dropout(0.25)
                  └─ Dense(vocab_size={hparams['vocab_size']}, activation="softmax")
                ```

                - **Optimizer:** Adam (`lr={hparams['learning_rate']}`) with `ReduceLROnPlateau`
                - **Regularization:** `SpatialDropout1D(0.15)`, `Dropout(0.25)`, `EarlyStopping(patience=3)`
                - **Batch size:** `{hparams['batch_size']}` • **Validation split:** `{int(hparams['val_split'] * 100)}%`
                - **Inference safeguards:** masks `<PAD>` (0) and `<OOV>` tokens and suppresses immediate exact word repeats.
                """
            )


if __name__ == "__main__":
    main()
