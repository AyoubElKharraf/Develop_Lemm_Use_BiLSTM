"""Interface web Streamlit unifiée comparant Lemm_BiLSTM (Baseline) et Lemm_BiLSTM_ExternalMorph (+ CAMeL Tools).

Structure :
  - 2 onglets principaux :
      1. Lemm_BiLSTM — Baseline (L_mor train + repli clitiques)
      2. Lemm_BiLSTM_ExternalMorph (+ CAMeL Tools calima-msa-r13)
  - Chaque onglet contient 2 sous-onglets :
      a) Métriques & Résultats (cartes, tableau détaillé, graphique, inspection d'erreurs)
      b) Tests & Exemples interactifs (exemples pré-remplis + saisie libre RTL)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
import torch

ROOT_DIR = Path(__file__).resolve().parent
EXTERNAL_DIR = ROOT_DIR / "Lemm_BiLSTM_ExternalMorph"
BASELINE_DIR = ROOT_DIR / "Lemm_BiLSTM"

# Utilise les modules de Lemm_BiLSTM_ExternalMorph (compatibles avec les deux configs)
if str(EXTERNAL_DIR) not in sys.path:
    sys.path.insert(0, str(EXTERNAL_DIR))

from src.core.arabic_utils import normalize_arabic, tokenize_for_inference
from src.core.config import ProjectConfig, load_config, resolve_device
from src.data_pipeline.dataset import build_candidate_mask, resolve_lmor_candidates, resolve_word_id
from src.engine.evaluate import inspect_split_errors
from src.models import BiLSTMFiltered
from src.morphology.morph_analyzer import build_runtime_resolver

EXAMPLE_SENTENCES = {
    "Phrase simple + clitique (PADT)": "ذهب الطالب إلى المدرسة.",
    "Mots OOV résolus par CAMeL (قرا / السائح)": "فالمهندس يطور البرمجيات قرا السائح.",
    "Clitiques + enclitiques (وتدور / كتابه)": "وتدور الأرض حول الشمس وكتابه جديد.",
    "Phrase académique": "يكتب الباحث مقالا علميا عن اللسانيات الحاسوبية.",
}


@st.cache_resource(show_spinner="Chargement du modèle et des ressources...")
def load_variant_resources(project_dir_str: str) -> dict[str, Any]:
    """Charge config, artefacts, checkpoint et résolveur pour un dossier projet donné."""
    project_dir = Path(project_dir_str)
    cfg = load_config(project_dir / "config.yaml", create_dirs=False, apply_seed=False)
    device = torch.device(resolve_device(cfg.training.device))

    vocab_words = json.loads((cfg.paths.artifacts_dir / "vocab_words.json").read_text(encoding="utf-8"))
    vocab_lemmas = json.loads((cfg.paths.artifacts_dir / "vocab_lemmas.json").read_text(encoding="utf-8"))
    lmor = json.loads((cfg.paths.artifacts_dir / "lmor.json").read_text(encoding="utf-8"))

    word2id: dict[str, int] = vocab_words["token2id"]
    id2lemma: dict[str, str] = vocab_lemmas["id2token"]
    lemma2id: dict[str, int] = vocab_lemmas["token2id"]

    ckpt_path = cfg.paths.checkpoints_dir / "bilstm_filtered.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint introuvable : {ckpt_path}")

    state = torch.load(ckpt_path, map_location=device)
    model_state = state.get("model_state_dict", state) if isinstance(state, dict) else state
    ckpt_cfg = state.get("model_config", {}) if isinstance(state, dict) else {}

    model = BiLSTMFiltered(
        vocab_words_size=len(word2id),
        vocab_lemmas_size=len(id2lemma),
        embed_dim=int(ckpt_cfg.get("embed_dim", cfg.model.embed_dim)),
        hidden_dim=int(ckpt_cfg.get("hidden_dim", cfg.model.hidden_dim)),
        dropout=float(ckpt_cfg.get("dropout", cfg.model.dropout)),
        padding_idx=cfg.data.pad_token_id,
        bidirectional=bool(ckpt_cfg.get("bidirectional", cfg.model.bidirectional)),
    ).to(device)
    model.load_state_dict(model_state)
    model.eval()

    resolver = build_runtime_resolver(cfg, lemma2id)

    return {
        "cfg": cfg,
        "device": device,
        "model": model,
        "word2id": word2id,
        "id2lemma": id2lemma,
        "lmor": lmor,
        "resolver": resolver,
    }


def load_summary(cfg: ProjectConfig) -> dict[str, Any] | None:
    report_path = cfg.paths.reports_dir / "eval_summary.json"
    if not report_path.is_file():
        return None
    return json.loads(report_path.read_text(encoding="utf-8"))


def run_lemmatization(text: str, res: dict[str, Any]) -> list[dict[str, Any]]:
    """Exécute l'inférence détaillée sur une phrase pour la variante sélectionnée."""
    raw_tokens = tokenize_for_inference(text)
    if not raw_tokens:
        return []

    cfg: ProjectConfig = res["cfg"]
    device: torch.device = res["device"]
    model: BiLSTMFiltered = res["model"]
    word2id: dict[str, int] = res["word2id"]
    id2lemma: dict[str, str] = res["id2lemma"]
    lmor: dict[str, list[int]] = res["lmor"]
    resolver = res["resolver"]

    vocab_lemmas_size = len(id2lemma)
    tokens_norm = [normalize_arabic(tok) for tok in raw_tokens]
    word_ids = torch.tensor(
        [[resolve_word_id(tok, word2id, cfg.data.unk_token_id) for tok in tokens_norm]],
        dtype=torch.long,
        device=device,
    )
    candidate_mask, _ = build_candidate_mask(
        tokens_norm,
        lmor,
        vocab_lemmas_size,
        device=device,
        external_resolver=resolver,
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
        valid_ids, is_fallback = resolve_lmor_candidates(
            tok_norm, lmor, vocab_lemmas_size, external_resolver=resolver
        )
        if is_fallback:
            status = "OOV (repli)"
        elif len(valid_ids) > 1:
            status = f"Ambigu ({len(valid_ids)} cand.)"
        else:
            status = "Unique (L_mor)"

        rows.append(
            {
                "#": idx,
                "Mot": raw_tok,
                "Normalisé": tok_norm,
                "Lemme vocalisé": id2lemma.get(str(pred_id), cfg.data.unk_lemma),
                "Probabilité (%)": round(float(prob) * 100.0, 2),
                "Statut L_mor": status,
            }
        )
    return rows


def render_metrics_subtab(variant_key: str, res: dict[str, Any], subtitle: str) -> None:
    """Sous-onglet 1 : métriques détaillées, graphiques et inspection d'erreurs."""
    cfg: ProjectConfig = res["cfg"]
    st.caption(subtitle)

    summary = load_summary(cfg)
    if not summary:
        st.warning(f"Aucun fichier `eval_summary.json` trouvé dans `{cfg.paths.reports_dir}`.")
        return

    c_info1, c_info2, c_info3, c_info4 = st.columns(4)
    c_info1.metric("Vocabulaire mots |V_m|", f"{summary.get('vocab_words_size', 0):,}")
    c_info2.metric("Vocabulaire lemmes |V_l|", f"{summary.get('vocab_lemmas_size', 0):,}")
    ext_active = cfg.morphology.use_external_analyzer
    c_info3.metric("Analyseur externe", "CAMeL Tools" if ext_active else "Désactivé (L_mor seul)")
    c_info4.metric("Device", str(summary.get("device", "cpu")).upper())

    st.markdown("#### Résultats par corpus")
    corpus_specs = [
        ("UD_Arabic-PADT (test)", "dataset_a_test", "test.jsonl"),
        ("NEMLAR (external)", "dataset_b_external_test", "external_test.jsonl"),
        ("AlKhalil (external)", "dataset_b_alkhalil_test", "external_test_alkhalil.jsonl"),
    ]

    cols = st.columns(3)
    table_rows: list[dict[str, Any]] = []
    for col, (label, key, default_split) in zip(cols, corpus_specs):
        m = summary.get(key)
        with col:
            if not m:
                st.info(f"{label} : absent")
                continue
            acc = float(m.get("accuracy", 0.0))
            norm_acc = float(m.get("normalized_accuracy", 0.0))
            fb = float(m.get("fallback_rate", 0.0))
            st.metric(
                label=label,
                value=f"{acc:.2f} %",
                delta=f"Norm: {norm_acc:.2f}% | Fallback: {fb:.2f}%",
                delta_color="off",
            )
            table_rows.append(
                {
                    "Corpus": label,
                    "Fichier": m.get("split", default_split),
                    "Phrases": int(m.get("sentences", 0)),
                    "Tokens": int(m.get("total_tokens", 0)),
                    "Corrects": int(m.get("correct_tokens", 0)),
                    "Exactitude (%)": acc,
                    "Normalisée (%)": norm_acc,
                    "Ambigus (%)": float(m.get("ambiguous_accuracy", 0.0)),
                    "Fallback OOV (%)": fb,
                    "Temps (s)": float(m.get("elapsed_sec", 0.0)),
                    "Débit (mots/s)": float(m.get("tokens_per_sec", 0.0)),
                }
            )

    if table_rows:
        df = pd.DataFrame(table_rows)
        st.dataframe(df, width="stretch", hide_index=True)

        st.markdown("#### Visualisation comparative (%)")
        chart_df = df.set_index("Corpus")[["Exactitude (%)", "Normalisée (%)", "Fallback OOV (%)"]]
        st.bar_chart(chart_df)

    st.divider()
    st.markdown("#### Inspection rapide d'erreurs sur échantillon")
    split_options = {
        "UD_Arabic-PADT (test.jsonl)": "test.jsonl",
        "NEMLAR (external_test.jsonl)": "external_test.jsonl",
        "AlKhalil (external_test_alkhalil.jsonl)": "external_test_alkhalil.jsonl",
        "Diagnostic (diagnostic_test.jsonl)": "diagnostic_test.jsonl",
    }
    chosen_label = st.selectbox(
        "Corpus à inspecter :",
        list(split_options.keys()),
        key=f"select_split_{variant_key}",
    )
    if st.button("Lancer l'inspection (max 15 erreurs)", key=f"btn_inspect_{variant_key}"):
        split_file = split_options[chosen_label]
        if not (cfg.paths.processed_dir / split_file).is_file():
            st.warning(f"Fichier introuvable : {split_file}")
            return
        with st.spinner("Inspection en cours..."):
            report = inspect_split_errors(split_file, cfg, limit_errors=15, max_sentences=120)
        e1, e2, e3 = st.columns(3)
        e1.metric("Écarts vocalisation (tashkeel)", report["tashkeel_only_errors"])
        e2.metric("Erreurs OOV (repli)", report["oov_fallback_errors"])
        e3.metric("Erreurs L_mor / contexte", report["lmor_choice_errors"])
        if report["errors"]:
            err_df = pd.DataFrame(report["errors"])[
                ["token_norm", "expected_lemma", "predicted_lemma", "prob", "is_fallback", "error_type"]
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


def render_examples_subtab(variant_key: str, res: dict[str, Any]) -> None:
    """Sous-onglet 2 : tests interactifs avec exemples rapides et saisie RTL."""
    st.markdown("#### Exemples rapides pour la démonstration")
    state_key = f"text_input_{variant_key}"
    if state_key not in st.session_state:
        st.session_state[state_key] = EXAMPLE_SENTENCES["Mots OOV résolus par CAMeL (قرا / السائح)"]

    btn_cols = st.columns(len(EXAMPLE_SENTENCES))
    for col, (label, sent) in zip(btn_cols, EXAMPLE_SENTENCES.items()):
        if col.button(label, key=f"ex_{variant_key}_{label}", width="stretch"):
            st.session_state[state_key] = sent

    phrase = st.text_area(
        "Phrase arabe à tester :",
        key=state_key,
        height=100,
    )

    if st.button("Lemmatiser la phrase", type="primary", key=f"run_{variant_key}", width="stretch"):
        if not phrase.strip():
            st.warning("Veuillez saisir une phrase en arabe.")
            return

        rows = run_lemmatization(phrase, res)
        if not rows:
            st.warning("Aucun mot détecté.")
            return

        df = pd.DataFrame(rows)
        st.dataframe(df, width="stretch", hide_index=True)

        n_total = len(rows)
        oov_rows = [r for r in rows if r["Statut L_mor"] == "OOV (repli)"]
        amb_rows = [r for r in rows if str(r["Statut L_mor"]).startswith("Ambigu")]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Tokens analysés", n_total)
        m2.metric("Couverts par L_mor", n_total - len(oov_rows))
        m3.metric("Mots ambigus", len(amb_rows))
        m4.metric("Cas OOV (repli)", len(oov_rows))

        if oov_rows:
            oov_txt = ", ".join(
                f"{r['Mot']} → {r['Lemme vocalisé']} ({r['Probabilité (%)']}%)" for r in oov_rows
            )
            st.warning(f"Cas OOV (repli anti-NaN) : {oov_txt}")
        else:
            st.success("100 % des mots de cette phrase sont couverts par L_mor (0 fallback OOV).")


def render_variant_tab(variant_key: str, project_dir: Path, subtitle: str) -> None:
    """Affiche un onglet principal contenant ses 2 sous-onglets (Métriques & Tests)."""
    if not project_dir.is_dir():
        st.error(f"Dossier projet introuvable : {project_dir}")
        return

    try:
        res = load_variant_resources(str(project_dir))
    except FileNotFoundError as exc:
        st.error(str(exc))
        return

    sub_metrics, sub_tests = st.tabs(["📊 Métriques & Résultats", "🧪 Tests & Exemples"])
    with sub_metrics:
        render_metrics_subtab(variant_key, res, subtitle)
    with sub_tests:
        render_examples_subtab(variant_key, res)


def main() -> None:
    st.set_page_config(
        page_title="BiLSTM Filtré — Baseline vs ExternalMorph",
        layout="wide",
    )
    st.markdown(
        """
        <style>
        .main-title {
            text-align: center;
            margin-bottom: 0.4rem;
        }
        .sub-title {
            text-align: center;
            color: #666;
            margin-bottom: 1.2rem;
        }
        textarea {
            direction: rtl;
            text-align: right;
            font-size: 1.15rem !important;
        }
        </style>
        <h1 class="main-title">Lemmatiseur Arabe par BiLSTM Filtré</h1>
        <p class="sub-title">Comparaison Baseline (L_mor PADT train) vs Analyseur Externe (CAMeL Tools) — Ayoub &amp; Samir</p>
        """,
        unsafe_allow_html=True,
    )

    tab_base, tab_ext = st.tabs(
        [
            "1. Lemm_BiLSTM (Baseline)",
            "2. Lemm_BiLSTM_ExternalMorph (+ CAMeL Tools)",
        ]
    )

    with tab_base:
        render_variant_tab(
            "baseline",
            BASELINE_DIR,
            "Lexique L_mor construit uniquement sur UD_Arabic-PADT train + repli proclitiques/enclitiques (use_external_analyzer: false).",
        )

    with tab_ext:
        render_variant_tab(
            "external",
            EXTERNAL_DIR,
            "Baseline + enrichissement runtime par CAMeL Tools (calima-msa-r13), filtré strictement sur V_l (zéro fuite).",
        )


if __name__ == "__main__":
    main()
