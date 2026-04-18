import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from ucimlrepo import fetch_ucirepo
from pathlib import Path

def run_eda(df: pd.DataFrame, output_dir: Path = Path("artifacts/eda")):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Basic info
    print("Dataset Info:")
    df.info()
    print("\nMissing Values:")
    print(df.isnull().sum())
    print("\nSummary Statistics:")
    print(df.describe(include='all'))

    # Class distribution
    plt.figure(figsize=(6, 4))
    sns.countplot(x='class', data=df, palette='viridis')
    plt.title("Distribution of Edible vs. Poisonous Mushrooms")
    plt.savefig(output_path / "class_distribution.png")
    plt.close()

    # Categorical feature distributions
    categorical_features = df.select_dtypes(include=['object']).columns
    for col in categorical_features:
        plt.figure(figsize=(8, 4))
        sns.countplot(x=col, data=df, hue='class', palette='viridis')
        plt.title(f"{col} by Mushroom Class")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(output_path / f"{col}_distribution.png")
        plt.close()

    print(f"✅ EDA plots saved to {output_path}")