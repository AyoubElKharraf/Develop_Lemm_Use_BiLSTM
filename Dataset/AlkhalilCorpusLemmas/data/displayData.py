# import sys
# sys.path.insert(0, "libs")

# import pandas as pd

# df = pd.read_parquet("train-00000-of-00001.parquet")
# print(df.head())

#####

import pandas as pd

df = pd.read_parquet("train-00000-of-00001.parquet")

print("Dimensions (lignes, colonnes) :", df.shape)
print("\nValeurs manquantes :\n", df.isnull().sum())
print("\nExemple complet (ligne 0) :")
print("Phrase :", df.loc[0, "Sentence"])
print("Lemmes :", df.loc[0, "Lemma"])
