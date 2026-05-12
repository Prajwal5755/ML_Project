import pandas as pd
import numpy as np

from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator


# ---------------------------------------------------
# MORGAN FINGERPRINTS
# ---------------------------------------------------

def morgan_fingerprint(smiles, radius=2, n_bits=1024):

    try:

        mol = Chem.MolFromSmiles(smiles)

        if mol is None:
            return [0] * n_bits

        generator = GetMorganGenerator(
            radius=radius,
            fpSize=n_bits
        )

        fp = generator.GetFingerprint(mol)

        return list(fp)

    except:
        return [0] * n_bits


# ---------------------------------------------------
# MOLECULAR DESCRIPTORS
# ---------------------------------------------------

def molecular_descriptors(smiles):

    try:

        mol = Chem.MolFromSmiles(smiles)

        if mol is None:

            return {
                "MolWt": 0,
                "LogP": 0,
                "TPSA": 0,
                "HDonors": 0,
                "HAcceptors": 0,
                "RotatableBonds": 0,
                "RingCount": 0
            }

        return {

            "MolWt": Descriptors.MolWt(mol),

            "LogP": Descriptors.MolLogP(mol),

            "TPSA": Descriptors.TPSA(mol),

            "HDonors": Descriptors.NumHDonors(mol),

            "HAcceptors": Descriptors.NumHAcceptors(mol),

            "RotatableBonds": Descriptors.NumRotatableBonds(mol),

            "RingCount": Descriptors.RingCount(mol)
        }

    except:

        return {
            "MolWt": 0,
            "LogP": 0,
            "TPSA": 0,
            "HDonors": 0,
            "HAcceptors": 0,
            "RotatableBonds": 0,
            "RingCount": 0
        }


# ---------------------------------------------------
# FEATURE ENGINEERING
# ---------------------------------------------------

def feature_engineering(df):

    print("Cleaning IC50 values...")

    df["IC50"] = pd.to_numeric(
        df["IC50"],
        errors='coerce'
    )

    df = df.dropna(subset=["IC50"])

    # ---------------------------------------------------
    # STRONG POSITIVE / NEGATIVE SPLIT
    # ---------------------------------------------------

    positive_df = df[
        df["IC50"] < 100
    ].copy()

    negative_df = df[
        df["IC50"] > 10000
    ].copy()

    positive_df["interaction"] = 1

    negative_df["interaction"] = 0

    # ---------------------------------------------------
    # BALANCE DATASET
    # ---------------------------------------------------

    min_class = min(
        len(positive_df),
        len(negative_df)
    )

    positive_df = positive_df.sample(
        min_class,
        random_state=42
    )

    negative_df = negative_df.sample(
        min_class,
        random_state=42
    )

    df = pd.concat([
        positive_df,
        negative_df
    ])

    print(df["interaction"].value_counts())

    # ---------------------------------------------------
    # DESCRIPTORS + FINGERPRINTS
    # ---------------------------------------------------

    descriptor_rows = []

    fingerprint_rows = []

    for smiles in df["SMILES"]:

        descriptor_rows.append(
            molecular_descriptors(smiles)
        )

        fingerprint_rows.append(
            morgan_fingerprint(smiles)
        )

    descriptor_df = pd.DataFrame(
        descriptor_rows
    )

    fingerprint_df = pd.DataFrame(
        fingerprint_rows,
        columns=[
            f"FP_{i}" for i in range(1024)
        ]
    )

    # ---------------------------------------------------
    # PROTEIN FEATURES
    # ---------------------------------------------------

    df["protein_length"] = (

        df["Target Sequence"]

        .astype(str)

        .apply(len)
    )

    amino_acids = list(
        "ACDEFGHIKLMNPQRSTVWY"
    )

    for aa in amino_acids:

        df[f"AA_{aa}"] = (

            df["Target Sequence"]

            .astype(str)

            .apply(
                lambda seq: seq.count(aa)
            )
        )

    # ---------------------------------------------------
    # COMBINE FEATURES
    # ---------------------------------------------------

    final_df = pd.concat([

        df.reset_index(drop=True),

        descriptor_df,

        fingerprint_df

    ], axis=1)

    final_df.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    final_df.dropna(inplace=True)

    return final_df


# ---------------------------------------------------
# MAIN
# ---------------------------------------------------

print("Loading dataset...")

df = pd.read_csv(
    "data/bindingdb_small.csv"
)

print("Performing feature engineering...")

final_df = feature_engineering(df)

final_df.to_csv(
    "data/features.csv",
    index=False
)

print("\nFeature Engineering Completed")

print("\nFinal Shape:")
print(final_df.shape)