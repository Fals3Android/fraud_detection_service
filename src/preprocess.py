"""Preprocessing helpers for the fraud dataset."""

import pathlib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler

DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data"
DATA_PATH = DATA_DIR / "creditcard.csv"


def load_raw() -> pd.DataFrame:
    """Return the raw CSV as a DataFrame."""
    return pd.read_csv(DATA_PATH)


def split_features_target(df: pd.DataFrame):
    X = df.drop(columns=["Class"])
    y = df["Class"]
    return X, y


def train_test(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
):
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )


def standardize(X_train, X_test):
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    return X_train, X_test


def balance_samples(X, y, strategy: str = "over", random_state: int = 42):
    """Return balanced X, y."""
    if strategy == "over":
        sampler = RandomOverSampler(random_state=random_state)
    else:
        sampler = RandomUnderSampler(random_state=random_state)
    return sampler.fit_resample(X, y)
