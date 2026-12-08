from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

BASE = Path(__file__).resolve().parent
df = pd.read_csv(BASE / "data" / "credit_stress_dataset.csv")
print(df.head())
print(df.describe())
sns.histplot(df["credit_utilisation"], bins=25, kde=True)
plt.title("Credit Utilisation Distribution")
plt.tight_layout()
plt.savefig(BASE / "credit_utilisation_distribution.png")
plt.close()
sns.countplot(data=df, x="financial_stress")
plt.title("Financial Stress Categories")
plt.tight_layout()
plt.savefig(BASE / "financial_stress_distribution.png")
plt.close()
print("Charts saved.")
