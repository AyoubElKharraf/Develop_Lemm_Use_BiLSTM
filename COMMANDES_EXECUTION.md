# Guide d'Exécution Complet (de A à Z)

Ce fichier récapitule toutes les commandes pour exécuter le projet **Lemmatiseur Arabe par BiLSTM Filtré** étape par étape, depuis le dossier **`Lemm_BiLSTM/`**.

---

## Étape 1 — Se placer dans le projet et activer l'environnement Python

```powershell
cd Lemm_BiLSTM

# Créer un environnement virtuel (si ce n'est pas déjà fait)
python -m venv .venv

# Activer l'environnement virtuel (Windows PowerShell)
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1

# Installer les dépendances
python -m pip install --upgrade pip
pip install -r requirements.txt
```

*(Optionnel : si vous souhaitez aussi lire le fichier `.parquet` d'AlKhalilCorpusLemmas, ajoutez `pip install pandas fastparquet` ; pour l'interface web, ajoutez `pip install streamlit`.)*

---

## Étape 2 — Vérifier la configuration

```powershell
python -c "import src.core.config; print('config OK')"
```

---

## Étape 3 — Préparer les données (Dataset A & Dataset B)

```powershell
# Télécharger/copier UD_Arabic-PADT et prétraiter Dataset A + Dataset B (Nemlar)
python -m src.data_pipeline.preprocess --dataset-b nemlar

# (Optionnel) Générer aussi AlKhalilCorpusLemmas en plus de Nemlar
python -m src.data_pipeline.preprocess --dataset-b both --only-dataset-b
```

---

## Étape 4 — Construire les vocabulaires ($V_m$, $V_l$) et le lexique $L_{mor}$ (zéro fuite)

```powershell
# Construit artifacts/vocab_words.json, vocab_lemmas.json et lmor.json depuis train.jsonl uniquement
python -m src.morphology.vocab_lexicon
```

---

## Étape 5 — Exécuter les tests unitaires

```powershell
# Valider les 14 tests (normalisation, MWT, non-fuite, masque 3D, repli anti-NaN, modèle, pipeline)
pytest -v
```

---

## Étape 6 — Entraîner le modèle BiLSTM Filtré

```powershell
# Entraîne le modèle sur train.jsonl / dev.jsonl et sauvegarde checkpoints/bilstm_filtered.pt
python -m src.engine.train
```

---

## Étape 7 — Évaluer et comparer les 3 corpus

```powershell
# Évaluer sur UD_Arabic-PADT (test), NEMLAR et AlKhalil -> reports/eval_summary.json
python -m src.engine.evaluate

# Ré-afficher instantanément le tableau comparatif et les barres ASCII
python -m src.engine.evaluate --show-only

# Inspecter un échantillon d'erreurs sur un corpus (ex. external_test.jsonl)
python -m src.engine.evaluate --inspect-errors external_test.jsonl --limit-errors 6
```

---

## Étape 8 — Tester l'inférence (CLI & Interface Web)

```powershell
# Inférence en ligne de commande avec inspection L_mor / OOV (repli)
python -m src.engine.predict --text "ذهب الطالب إلى المدرسة. فالمهندس يطور البرمجيات." --inspect-oov

# Lancer l'interface graphique Streamlit (Lemmatiseur interactif + Comparaison des 3 Jeux de Test)
streamlit run app.py

# Ou lancer le tableau de bord unifié depuis le dossier racine (Baseline vs CAMeL Tools)
cd ..
streamlit run dashboard_app.py
```
