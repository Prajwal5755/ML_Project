import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

results_df = pd.read_csv(
    "reports/model_results.csv"
)

print(results_df)

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC AUC"
]

for metric in metrics:

    plt.figure(figsize=(10,6))

    sns.barplot(
        x="Model",
        y=metric,
        data=results_df
    )

    plt.title(f"{metric} Comparison")

    plt.ylim(0,1)

    plt.savefig(
        f"reports/{metric.lower().replace(' ','_')}.png"
    )

    plt.close()

print("Comparison Graphs Generated")