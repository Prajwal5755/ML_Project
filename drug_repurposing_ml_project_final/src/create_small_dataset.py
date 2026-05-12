
import pandas as pd

def create_small_dataset(input_file, output_file, sample_size=20000):
    df = pd.read_csv(input_file)

    important_cols = [
        'SMILES',
        'Target Sequence',
        'IC50'
    ]

    df = df[important_cols].dropna()

    df['interaction'] = (df['IC50'] < 1000).astype(int)

    positive = df[df['interaction'] == 1]
    negative = df[df['interaction'] == 0]

    min_class = min(len(positive), len(negative), sample_size // 2)

    balanced_df = pd.concat([
        positive.sample(min_class, random_state=42),
        negative.sample(min_class, random_state=42)
    ])

    balanced_df.to_csv(output_file, index=False)

    print("Small balanced dataset created.")

if __name__ == "__main__":
    create_small_dataset(
        "data/bindingdb_full.csv",
        "data/bindingdb_small.csv"
    )
