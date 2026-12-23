"""Shared text preprocessing and next-word generation utilities."""

import re
import numpy as np

OOV_TOKEN = "<OOV>"


def pre_pad_sequence(seq: list[int], max_len: int) -> np.ndarray:
    """Pre-pad or truncate an integer token sequence to shape (1, max_len)."""
    arr = np.zeros((1, max_len), dtype=np.int32)
    if seq:
        truncated = seq[-max_len:]
        arr[0, -len(truncated) :] = truncated
    return arr


def clean_text(text: str) -> str:
    """Normalize quotes, punctuation, and whitespace while keeping contractions."""
    if text is None:
        return ""
    text = str(text).lower()
    # Normalize curly quotes / apostrophes and dashes
    text = (
        text.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", " ")
        .replace("\u201d", " ")
        .replace("\u2014", " ")
        .replace("\u2013", " ")
        .replace("-", " ")
    )
    # Keep ASCII letters, apostrophes, and spaces
    text = re.sub(r"[^a-z' ]+", " ", text)
    # Remove apostrophes not inside a word (e.g., leading/trailing quotes)
    text = re.sub(r"(?<!\w)'|'(?!\w)", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_index_to_word(tokenizer, vocab_size: int) -> dict[int, str]:
    """Build index -> word lookup strictly within vocab_size."""
    return {
        idx: word
        for word, idx in tokenizer.word_index.items()
        if 0 < idx < vocab_size
    }


def predict_next_word_probs(
    model,
    tokenizer,
    seed_text: str,
    max_len: int,
    vocab_size: int,
    top_k: int = 5,
    temperature: float = 1.0,
    greedy: bool = True,
    banned_indices: set[int] | None = None,
    recent_indices: dict[int, int] | None = None,
    repetition_penalty: float = 1.25,
) -> tuple[str, list[tuple[str, float]]]:
    """Predict the next word and return (chosen_word, top_k [(word, prob), ...])."""
    cleaned = clean_text(seed_text)
    seq = tokenizer.texts_to_sequences([cleaned])[0]
    padded = pre_pad_sequence(seq, max_len)

    probs = model.predict(padded, verbose=0)[0].astype(np.float64)

    # Mask padding (0), OOV token, and any explicitly banned tokens
    probs[0] = 0.0
    oov_idx = tokenizer.word_index.get(OOV_TOKEN)
    if oov_idx is not None and oov_idx < len(probs):
        probs[oov_idx] = 0.0
    if banned_indices:
        for idx in banned_indices:
            if 0 <= idx < len(probs):
                probs[idx] = 0.0

    # Gently penalize recently repeated words to prevent looping
    if recent_indices and repetition_penalty > 1.0:
        for idx, count in recent_indices.items():
            if 0 < idx < len(probs) and probs[idx] > 0:
                probs[idx] /= repetition_penalty ** count

    prob_sum = probs.sum()
    if prob_sum <= 0:
        return "", []
    probs = probs / prob_sum

    # Temperature scaling (applied for display/sampling)
    temp = max(float(temperature), 0.1)
    if not greedy and abs(temp - 1.0) > 1e-6:
        logits = np.log(np.clip(probs, 1e-12, 1.0)) / temp
        logits -= logits.max()
        scaled = np.exp(logits)
        # Keep zeroed tokens strictly zero
        scaled[probs <= 0] = 0.0
        scaled_sum = scaled.sum()
        if scaled_sum > 0:
            probs = scaled / scaled_sum

    idx_to_word = build_index_to_word(tokenizer, vocab_size)

    top_k = max(1, min(int(top_k), len(probs) - 1))
    top_indices = np.argpartition(probs, -top_k)[-top_k:]
    top_indices = top_indices[np.argsort(probs[top_indices])[::-1]]
    top_candidates = [
        (idx_to_word[int(i)], float(probs[int(i)]))
        for i in top_indices
        if int(i) in idx_to_word and probs[int(i)] > 0
    ]

    if not top_candidates:
        return "", []

    if greedy:
        chosen_word = top_candidates[0][0]
    else:
        # Sample from top-p/top-k probability mass for coherent diversity
        sample_k = min(20, len(probs) - 1)
        cand_idx = np.argpartition(probs, -sample_k)[-sample_k:]
        cand_probs = probs[cand_idx]
        cand_sum = cand_probs.sum()
        if cand_sum <= 0:
            chosen_word = top_candidates[0][0]
        else:
            cand_probs = cand_probs / cand_sum
            picked = int(np.random.choice(cand_idx, p=cand_probs))
            chosen_word = idx_to_word.get(picked, top_candidates[0][0])

    return chosen_word, top_candidates


def generate_text(
    model,
    tokenizer,
    seed_text: str,
    max_len: int,
    vocab_size: int,
    n_words: int = 12,
    temperature: float = 0.8,
    greedy: bool = False,
) -> tuple[str, list[dict]]:
    """Generate n_words sequentially and return (full_text, step_details)."""
    current = seed_text.strip()
    steps = []
    recent_words: list[str] = clean_text(current).split()[-8:]

    for step in range(int(n_words)):
        # Discourage immediate back-to-back exact word repetition
        banned = set()
        if recent_words:
            last_idx = tokenizer.word_index.get(recent_words[-1])
            if last_idx is not None:
                banned.add(last_idx)

        # Count recent words (last 8 tokens) for gentle repetition penalty
        recent_counts: dict[int, int] = {}
        for w in recent_words[-8:]:
            idx = tokenizer.word_index.get(w)
            if idx is not None:
                recent_counts[idx] = recent_counts.get(idx, 0) + 1

        word, top_k = predict_next_word_probs(
            model=model,
            tokenizer=tokenizer,
            seed_text=current,
            max_len=max_len,
            vocab_size=vocab_size,
            top_k=5,
            temperature=temperature,
            greedy=greedy,
            banned_indices=banned,
            recent_indices=recent_counts,
            repetition_penalty=1.35,
        )
        if not word:
            break

        chosen_prob = next((p for w, p in top_k if w == word), top_k[0][1] if top_k else 0.0)
        steps.append(
            {
                "step": step + 1,
                "word": word,
                "probability": chosen_prob,
                "top_5": top_k,
            }
        )
        current = f"{current} {word}".strip()
        recent_words.append(word)

    return current, steps

