"""Interface web Streamlit pour le lemmatiseur arabe BiLSTM Filtré.

Liaison projet :
  - Onglet 1 (Lemmatiseur interactif) : réutilise `_load_artifacts()` (`predict.py`),
    `tokenize_for_inference()` / `normalize_arabic()` (`arabic_utils.py`),
    `build_candidate_mask()` (`dataset.py`) et `BiLSTMFiltered` (`bilstm_filtered.py`).
  - Onglet 2 (Comparaison des 3 Jeux de Test) : lit `reports/eval_summary.json` et
    appelle `inspect_split_errors()` (`evaluate.py`) pour l'inspection sur échantillon.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
import torch

from src.core.arabic_utils import normalize_arabic, tokenize_for_inference
from src.core.config import ProjectConfig, load_config, resolve_device
from src.data_pipeline.dataset import build_candidate_mask, resolve_lmor_candidates, resolve_word_id
from src.engine.evaluate import inspect_split_errors
from src.engine.predict import _load_artifacts
from src.models import BiLSTMFiltered
from src.morphology.morph_analyzer import build_runtime_resolver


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
    raw_tokens = tokenize_for_inference(text)
    if not raw_tokens:
        return []

    cfg, device, model, word2id, id2lemma, lmor = resources
    vocab_lemmas_size = len(id2lemma)
    lemma2id = {lem: int(idx) for idx, lem in id2lemma.items()}
    external_resolver = build_runtime_resolver(cfg, lemma2id)
    tokens_norm = [normalize_arabic(tok) for tok in raw_tokens]

    unk_id = cfg.data.unk_token_id
    word_ids = torch.tensor(
        [[resolve_word_id(tok, word2id, unk_id) for tok in tokens_norm]],
        dtype=torch.long,
        device=device,
    )
    candidate_mask, _ = build_candidate_mask(
        tokens_norm,
        lmor,
        vocab_lemmas_size,
        device=device,
        external_resolver=external_resolver,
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
        candidates, _ = resolve_lmor_candidates(
            tok_norm, lmor, vocab_lemmas_size, external_resolver=external_resolver
        )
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


def load_eval_summary(cfg: ProjectConfig) -> dict[str, Any] | None:
    """Charge reports/eval_summary.json s'il existe."""
    report_path = cfg.paths.reports_dir / "eval_summary.json"
    if not report_path.is_file():
        return None
    return json.loads(report_path.read_text(encoding="utf-8"))


def render_comparison_tab(cfg: ProjectConfig) -> None:
    """Affiche la comparaison côte à côte des 3 jeux de test (PADT, NEMLAR, AlKhalil)."""
    st.subheader("Comparaison des 3 Jeux de Test (UD_Arabic-PADT, NEMLAR, AlKhalil)")

    if st.button("Actualiser depuis eval_summary.json"):
        st.rerun()

    summary = load_eval_summary(cfg)
    if not summary:
        st.info(
            "Aucun fichier `reports/eval_summary.json` trouvé. "
            "Exécutez `python -m src.engine.evaluate` pour générer les métriques."
        )
        return

    corpus_specs = [
        ("UD_Arabic-PADT", "dataset_a_test", "test.jsonl"),
        ("NEMLAR", "dataset_b_external_test", "external_test.jsonl"),
        ("AlKhalil", "dataset_b_alkhalil_test", "external_test_alkhalil.jsonl"),
    ]

    rows: list[dict[str, Any]] = []
    cols = st.columns(3)
    for col, (label, key, default_split) in zip(cols, corpus_specs):
        metrics = summary.get(key)
        with col:
            if not metrics:
                st.warning(f"{label} : données absentes")
                continue
            acc = float(metrics.get("accuracy", 0.0))
            norm_acc = float(metrics.get("normalized_accuracy", 0.0))
            fallback = float(metrics.get("fallback_rate", 0.0))
            st.metric(
                label=label,
                value=f"{acc:.2f} %",
                delta=f"Norm: {norm_acc:.2f}% | Fallback: {fallback:.2f}%",
                delta_color="off",
            )
            rows.append(
                {
                    "Corpus": label,
                    "Fichier": metrics.get("split", default_split),
                    "Phrases": int(metrics.get("sentences", 0)),
                    "Tokens": int(metrics.get("total_tokens", 0)),
                    "Exactitude (%)": acc,
                    "Exact. Normalisée (%)": norm_acc,
                    "Mots Ambigus (%)": float(metrics.get("ambiguous_accuracy", 0.0)),
                    "Fallback OOV (%)": fallback,
                    "Vitesse (mots/s)": float(metrics.get("tokens_per_sec", 0.0)),
                }
            )

    if not rows:
        return

    comp_df = pd.DataFrame(rows)
    st.dataframe(comp_df, width="stretch", hide_index=True)

    st.subheader("Visualisation comparative (%)")
    chart_df = comp_df.set_index("Corpus")[
        ["Exactitude (%)", "Exact. Normalisée (%)", "Fallback OOV (%)"]
    ]
    st.bar_chart(chart_df)

    st.divider()
    st.subheader("Inspection rapide des erreurs & écarts (échantillon)")
    split_options = {
        "UD_Arabic-PADT (test.jsonl)": "test.jsonl",
        "NEMLAR (external_test.jsonl)": "external_test.jsonl",
        "AlKhalil (external_test_alkhalil.jsonl)": "external_test_alkhalil.jsonl",
        "Diagnostic (diagnostic_test.jsonl)": "diagnostic_test.jsonl",
    }
    selected_label = st.selectbox("Corpus à inspecter :", list(split_options.keys()))
    if st.button("Inspecter un échantillon d'erreurs (max 15)"):
        split_file = split_options[selected_label]
        if not (cfg.paths.processed_dir / split_file).is_file():
            st.warning(f"Fichier introuvable : {split_file}")
            return
        with st.spinner("Inspection sur échantillon..."):
            report = inspect_split_errors(
                split_file, cfg, limit_errors=15, max_sentences=150
            )
        c1, c2, c3 = st.columns(3)
        c1.metric("Écarts vocalisation (tashkeel)", report["tashkeel_only_errors"])
        c2.metric("Erreurs OOV (repli)", report["oov_fallback_errors"])
        c3.metric("Erreurs L_mor / contexte", report["lmor_choice_errors"])
        if report["errors"]:
            err_df = pd.DataFrame(report["errors"])[
                [
                    "token_norm",
                    "expected_lemma",
                    "predicted_lemma",
                    "prob",
                    "is_fallback",
                    "error_type",
                ]
            ]
            err_df.columns = [
                "Mot norm.",
                "Lemme attendu",
                "Lemme prédit",
                "Proba",
                "OOV (repli)",
                "Type d'erreur",
            ]
            st.dataframe(err_df, width="stretch", hide_index=True)
        else:
            st.success("Aucune erreur détectée sur cet échantillon.")


def main() -> None:
    st.set_page_config(page_title="Lemmatiseur", layout="wide")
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
        <h1 class="main-title">Lemmatiseur Arabe — BiLSTM Filtré</h1>
        """,
        unsafe_allow_html=True,
    )

    try:
        resources = get_cached_resources()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    cfg = resources[0]
    tab_lemmatize, tab_compare = st.tabs(
        ["Lemmatiseur interactif", "Comparaison des 3 Jeux de Test"]
    )

    with tab_lemmatize:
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
            else:
                rows = lemmatize_to_records(phrase, resources)
                if not rows:
                    st.warning("Aucun mot détecté dans la phrase.")
                else:
                    df = pd.DataFrame(rows)
                    st.dataframe(df, width="stretch", hide_index=True)

                    n_total = len(rows)
                    oov_rows = [r for r in rows if r["Lexique L_mor"] == "OOV (repli)"]
                    low_conf_rows = [
                        r for r in rows if float(r["Probabilité (%)"]) < 50.0 and r not in oov_rows
                    ]
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Tokens analysés", n_total)
                    m2.metric("Couverts par L_mor", n_total - len(oov_rows))
                    m3.metric("Cas OOV (repli)", len(oov_rows))

                    if oov_rows:
                        oov_list = ", ".join(
                            f"{r['Mot']} → {r['Lemme vocalisé']} ({r['Probabilité (%)']}%)"
                            for r in oov_rows
                        )
                        st.warning(f"Cas OOV (repli anti-NaN) détectés : {oov_list}")
                    if low_conf_rows:
                        low_list = ", ".join(
                            f"{r['Mot']} → {r['Lemme vocalisé']} ({r['Probabilité (%)']}%)"
                            for r in low_conf_rows
                        )
                        st.info(f"Confiance faible (< 50 %) : {low_list}")

    with tab_compare:
        render_comparison_tab(cfg)


if __name__ == "__main__":
    main()
