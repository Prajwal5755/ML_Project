import pandas as pd

input_file = r"C:\Users\Asus\Downloads\BindingDB_All_202604_tsv\BindingDB_All.tsv"

df = pd.read_csv(input_file, sep="\t", nrows=5)

print(df.columns.tolist())