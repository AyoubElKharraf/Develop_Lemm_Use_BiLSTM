"""Interface web simple (Streamlit) pour le lemmatiseur arabe BiLSTM Filtré."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
import torch

from src.core.arabic_utils import normalize_arabic
from src.core.config import ProjectConfig, load_config, resolve_device
from src.data_pipeline.dataset import build_candidate_mask, resolve_lmor_candidates, resolve_word_id
from src.engine.predict import _load_artifacts
from src.models import BiLSTMFiltered


def load_lemmatizer_resources(
    checkpoint_path: str | Path | None = None,
) -> tuple[
    ProjectConfig,
    torch.device,
    BiLSTMFiltered,
    dict[str, int],
    dict[str, str],
    dict[str, list[int]],
]:
    """Charge la configuration, les artefacts et le modèle BiLSTMFiltré entraîné."""
    cfg = load_config(create_dirs=False, apply_seed=False)
    device = torch.device(resolve_device(cfg.training.device))
    word2id, id2lemma, lmor = _load_artifacts(cfg)

    ckpt_path = (
        Path(checkpoint_path)
        if checkpoint_path is not None
        else cfg.paths.checkpoints_dir / "bilstm_filtered.pt"
    )
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint introuvable : {ckpt_path}. Entraînez d'abord le modèle (`python -m src.engine.train`)."
        )

    state = torch.load(ckpt_path, map_location=device)
    model_state = state.get("model_state_dict", state) if isinstance(state, dict) else state
    ckpt_model_cfg = state.get("model_config", {}) if isinstance(state, dict) else {}

    model = BiLSTMFiltered(
        vocab_words_size=len(word2id),
        vocab_lemmas_size=len(id2lemma),
        embed_dim=int(ckpt_model_cfg.get("embed_dim", cfg.model.embed_dim)),
        hidden_dim=int(ckpt_model_cfg.get("hidden_dim", cfg.model.hidden_dim)),
        dropout=float(ckpt_model_cfg.get("dropout", cfg.model.dropout)),
        padding_idx=cfg.data.pad_token_id,
        bidirectional=bool(ckpt_model_cfg.get("bidirectional", cfg.model.bidirectional)),
    ).to(device)
    model.load_state_dict(model_state)
    model.eval()
    return cfg, device, model, word2id, id2lemma, lmor


@st.cache_resource(show_spinner="Chargement du modèle BiLSTM Filtré...")
def get_cached_resources() -> tuple[
    ProjectConfig,
    torch.device,
    BiLSTMFiltered,
    dict[str, int],
    dict[str, str],
    dict[str, list[int]],
]:
    return load_lemmatizer_resources()


def lemmatize_to_records(
    text: str,
    resources: tuple[
        ProjectConfig,
        torch.device,
        BiLSTMFiltered,
        dict[str, int],
        dict[str, str],
        dict[str, list[int]],
    ],
) -> list[dict[str, Any]]:
    """Lemmatise une phrase arabe et retourne une liste de lignes pour le tableur."""
    raw_tokens = [tok for tok in text.strip().split() if tok]
    if not raw_tokens:
        return []

    cfg, device, model, word2id, id2lemma, lmor = resources
    vocab_lemmas_size = len(id2lemma)
    tokens_norm = [normalize_arabic(tok) for tok in raw_tokens]

    unk_id = cfg.data.unk_token_id
    word_ids = torch.tensor(
        [[resolve_word_id(tok, word2id, unk_id) for tok in tokens_norm]],
        dtype=torch.long,
        device=device,
    )
    candidate_mask, _ = build_candidate_mask(
        tokens_norm, lmor, vocab_lemmas_size, device=device
    )

    with torch.no_grad():
        logits = model(word_ids, candidate_mask)
        probs = torch.softmax(logits, dim=-1)
        best_probs, best_ids = probs.max(dim=-1)

    rows: list[dict[str, Any]] = []
    for idx, (raw_tok, tok_norm, pred_id, prob) in enumerate(
        zip(raw_tokens, tokens_norm, best_ids[0].tolist(), best_probs[0].tolist()),
        start=1,
    ):
        candidates, _ = resolve_lmor_candidates(tok_norm, lmor, vocab_lemmas_size)
        rows.append(
            {
                "#": idx,
                "Mot": raw_tok,
                "Mot normalisé": tok_norm,
                "Lemme vocalisé": id2lemma.get(str(pred_id), cfg.data.unk_lemma),
                "Probabilité (%)": round(float(prob) * 100.0, 2),
                "Lexique L_mor": f"{len(candidates)} candidat(s)" if candidates else "OOV (repli)",
            }
        )
    return rows


def main() -> None:
    st.set_page_config(page_title="Lemmatiseur", layout="centered")
    st.markdown(
        """
        <style>
        .main-title {
            text-align: center;
            margin-bottom: 1.2rem;
        }
        textarea {
            direction: rtl;
            text-align: right;
            font-size: 1.15rem !important;
        }
        </style>
        <h1 class="main-title">Lemmatiseur</h1>
        """,
        unsafe_allow_html=True,
    )

    try:
        resources = get_cached_resources()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    with st.form("lemmatize_form"):
        phrase = st.text_area(
            "Phrase en arabe :",
            placeholder="أدخل الجملة العربية هنا... مثال: ذهب الطالب إلى المدرسة",
            height=110,
        )
        submitted = st.form_submit_button("Lemmatiser", type="primary", width="stretch")

    if submitted:
        if not phrase.strip():
            st.warning("Veuillez saisir une phrase en arabe.")
            return

        rows = lemmatize_to_records(phrase, resources)
        if not rows:
            st.warning("Aucun mot détecté dans la phrase.")
            return

        df = pd.DataFrame(rows)
        st.dataframe(df, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
