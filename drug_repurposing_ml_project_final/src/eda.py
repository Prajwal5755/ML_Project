import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

os.makedirs("reports", exist_ok=True)

df = pd.read_csv("data/bindingdb_small.csv")

print(df.head())

print(df.info())

print(df.isnull().sum())

print(df.shape)

df["interaction"] = (df["IC50"] < 1000).astype(int)

plt.figure(figsize=(6,5))

sns.countplot(x='interaction', data=df)

plt.title("Interaction Distribution")

plt.savefig("reports/class_distribution.png")

plt.close()

plt.figure(figsize=(8,5))

sns.histplot(df["IC50"], bins=50, kde=True)

plt.title("IC50 Distribution")

plt.savefig("reports/ic50_distribution.png")

plt.close()

df["smiles_length"] = df["SMILES"].astype(str).apply(len)

plt.figure(figsize=(8,5))

sns.histplot(df["smiles_length"], bins=50)

plt.title("SMILES Length Distribution")

plt.savefig("reports/smiles_length_distribution.png")

plt.close()

df["protein_length"] = df["Target Sequence"].astype(str).apply(len)

plt.figure(figsize=(8,5))

sns.histplot(df["protein_length"], bins=50)

plt.title("Protein Length Distribution")

plt.savefig("reports/protein_length_distribution.png")

plt.close()

print("EDA Completed")