---
dataset_info:
  features:
  - name: Sentence
    dtype: string
  - name: Lemma
    dtype: string
  splits:
  - name: train
    num_bytes: 22518769
    num_examples: 117710
  download_size: 12252585
  dataset_size: 22518769
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
---
