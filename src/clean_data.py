import pandas as pd
from ucimlrepo import fetch_ucirepo
from pathlib import Path
from sklearn.preprocessing import LabelEncoder

def load_and_clean_data() -> pd.DataFrame:
    # Load data from UCI repository
    mushroom = fetch_ucirepo(id=848)
    X = mushroom.data.features
    y = mushroom.data.targets

    # Combine features and target
    df = pd.concat([X, y], axis=1)

    # Data cleaning based on notebook logic
    df.columns = df.columns.str.strip()
    df = df.apply(lambda col: col.str.strip() if col.dtype == "object" else col)

    # Encode only categorical (object) columns
    for col in df.select_dtypes(include="object").columns:
        df[col] = LabelEncoder().fit_transform(df[col])

    print("Cleaned dataframe shape:", df.shape)
    print("First few rows:\n", df.head())

    return df

def save_cleaned_data(df: pd.DataFrame, path: str = "artifacts/cleaned_data.csv"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"✅ Cleaned data saved to {path}")
