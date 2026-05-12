import pandas as pd

input_file = r"C:\Users\Asus\Downloads\BindingDB_All_202604_tsv\BindingDB_All.tsv"
output_file = r"C:\Users\Asus\Downloads\drug_repurposing_ml_project\data\bindingdb_small.csv"

chunksize = 100000
sample_fraction = 0.02   # 2%

small_data = []

columns_needed = [
    "Ligand SMILES",
    "BindingDB Target Chain Sequence 1",
    "IC50 (nM)"
]

for chunk in pd.read_csv(input_file, sep="\t", chunksize=chunksize):

    # Keep only important columns
    chunk = chunk[columns_needed]

    # Rename columns
    chunk.columns = [
        "SMILES",
        "Target Sequence",
        "IC50"
    ]

    # Remove missing values
    chunk = chunk.dropna()

    # Keep only numeric IC50
    chunk = chunk[pd.to_numeric(chunk["IC50"], errors='coerce').notnull()]

    # Convert IC50 to numeric
    chunk["IC50"] = pd.to_numeric(chunk["IC50"])

    # Sample data
    if len(chunk) > 0:
        chunk = chunk.sample(frac=sample_fraction, random_state=42)
        small_data.append(chunk)

    print("Processed chunk")

# Combine all chunks
final_df = pd.concat(small_data)

# Save reduced dataset
final_df.to_csv(output_file, index=False)

print("Done")
print(final_df.shape)