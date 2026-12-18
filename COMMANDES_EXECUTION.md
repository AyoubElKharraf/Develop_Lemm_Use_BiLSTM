# Guide d'Exécution — État Courant du Projet

Le projet est organisé en **deux variantes prêtes à l'emploi** (modèle entraîné, artefacts et rapports d'évaluation déjà générés) :

1. **`Lemm_BiLSTM/` (Baseline) :** lexique $L_{mor}$ issu de `UD_Arabic-PADT train` + repli sans proclitiques/enclitiques (`use_external_analyzer: false`).
2. **`Lemm_BiLSTM_ExternalMorph/` (+ CAMeL Tools) :** même modèle et même règle zéro fuite, enrichi au runtime par **CAMeL Tools (`calima-msa-r13`)** filtré sur $V_l$ (`use_external_analyzer: true`).
3. **`dashboard_app.py` (racine) :** interface Streamlit unifiée comparant côte à côte **Baseline** vs **ExternalMorph**.

---

## Option A — Démonstration Rapide (Modèle & Rapports déjà générés)

Depuis le dossier racine **`Projet/`** :

```powershell
# 1. Activer l'environnement virtuel (Windows PowerShell)
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
& "C:\Users\DELL\Documents\Master\Master_M2I\SEMESTRE 3\Module 4 - Cybersécurité CEH\Projet\llm-jailbreak-detection-benchmark\.venv\Scripts\Activate.ps1"

# 2. Lancer le tableau de bord unifié (Baseline vs ExternalMorph + CAMeL Tools)
python -m streamlit run dashboard_app.py
```

### Vérifications rapides en CLI (Baseline vs ExternalMorph)

```powershell
# --- Baseline (Lemm_BiLSTM) ---
cd Lemm_BiLSTM
pytest -v                                                              # 14/14 tests
python -m src.engine.evaluate --show-only                              # Comparatif 3 corpus + jauges ASCII
python -m src.engine.predict --text "ذهب الطالب إلى المدرسة. فالمهندس يطور البرمجيات قرا السائح." --inspect-oov
python -m src.engine.evaluate --inspect-errors external_test.jsonl --limit-errors 6

# --- ExternalMorph (+ CAMeL Tools) ---
cd ..\Lemm_BiLSTM_ExternalMorph
pytest -v                                                              # 14/14 tests
python -m src.engine.evaluate --show-only                              # Comparatif 3 corpus avec CAMeL Tools
python -m src.engine.predict --text "ذهب الطالب إلى المدرسة. فالمهندس يطور البرمجيات قرا السائح." --inspect-oov
```

---

## Option B — Ré-exécution Complète de A à Z

### Étape 1 — Environnement & dépendances
```powershell
cd Lemm_BiLSTM
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
pip install pandas fastparquet streamlit    # Pour .parquet (AlKhalil) et interface web
```

*(Pour la variante **`Lemm_BiLSTM_ExternalMorph/`**, installer en plus CAMeL Tools et sa base morphologique :)*
```powershell
pip install camel-tools
python -m camel_tools.cli.camel_data -i morphology-db-msa-r13
```

### Étape 2 — Vérifier la configuration
```powershell
python -c "import src.core.config; print('config OK')"
```

### Étape 3 — Prétraiter les données (Dataset A & Datasets B)
```powershell
# Dataset A (UD_Arabic-PADT) + Dataset B2 (Nemlar)
python -m src.data_pipeline.preprocess --dataset-b nemlar

# Générer aussi Dataset B1 (AlKhalilCorpusLemmas) + Nemlar sans re-traiter PADT
python -m src.data_pipeline.preprocess --dataset-b both --only-dataset-b
```

### Étape 4 — Construire $V_m$, $V_l$ et $L_{mor}$ (train.jsonl uniquement, zéro fuite)
```powershell
python -m src.morphology.vocab_lexicon
```

### Étape 5 — Tests unitaires & Entraînement
```powershell
pytest -v
python -m src.engine.train
```

### Étape 6 — Évaluation Multi-Corpus & Interfaces
```powershell
# Évaluation complète sur UD_Arabic-PADT, NEMLAR et AlKhalil -> reports/eval_summary.json
python -m src.engine.evaluate

# Affichage instantané du comparatif et inspection d'erreurs
python -m src.engine.evaluate --show-only
python -m src.engine.evaluate --inspect-errors external_test.jsonl --limit-errors 6

# Interface web par variante (app.py) ou unifiée (dashboard_app.py à la racine)
python -m streamlit run app.py
cd ..
python -m streamlit run dashboard_app.py
```
