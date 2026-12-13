"""Dataset download, validation, feature engineering, and stratified splitting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import train_test_split

from src.config import (
    ARM_MAPPING,
    CHANNEL_CATEGORIES,
    DATA_URLS,
    EXPECTED_COLUMNS,
    EXPECTED_ROW_COUNT,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TEST_SIZE,
    ZIP_CATEGORIES,
)

NUMERIC_FEATURES = [
    "recency",
    "history",
    "log_history",
    "mens",
    "womens",
    "both_categories",
    "newbie",
    "history_per_recency",
]

FEATURE_COLUMNS = (
    NUMERIC_FEATURES
    + [f"zip_code_{cat}" for cat in ZIP_CATEGORIES]
    + [f"channel_{cat}" for cat in CHANNEL_CATEGORIES]
)


def download_hillstrom(dest_path: Path = RAW_DATA_PATH, timeout: int = 30) -> Path:
    """Download the Hillstrom dataset from the primary URL with fallback."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    errors: list[str] = []
    for url in DATA_URLS:
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            if len(response.content) < 1000:
                raise ValueError(f"Downloaded content too small ({len(response.content)} bytes)")
            dest.write_bytes(response.content)
            return dest
        except Exception as exc:  # pragma: no cover - network fallback path
            errors.append(f"{url}: {exc}")

    raise RuntimeError(
        "Failed to download Hillstrom dataset from all configured URLs:\n" + "\n".join(errors)
    )


def load_hillstrom(
    path: Path = RAW_DATA_PATH,
    download_if_missing: bool = True,
) -> pd.DataFrame:
    """Load and validate the Hillstrom dataset, adding clean treatment columns."""
    csv_path = Path(path)
    if not csv_path.exists():
        if not download_if_missing:
            raise FileNotFoundError(f"Dataset not found at {csv_path}")
        download_hillstrom(csv_path)

    df = pd.read_csv(csv_path)
    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns: {missing_cols}")
    if len(df) != EXPECTED_ROW_COUNT:
        raise ValueError(f"Expected {EXPECTED_ROW_COUNT} rows, found {len(df)}")

    df = df.copy()
    df["zip_code"] = df["zip_code"].replace({"Surburban": "Suburban"})
    df["treatment"] = (df["segment"] != "No E-Mail").astype(int)
    df["treatment_arm"] = df["segment"].map(ARM_MAPPING)
    if df["treatment_arm"].isna().any():
        unknown = df.loc[df["treatment_arm"].isna(), "segment"].unique().tolist()
        raise ValueError(f"Unexpected segment values: {unknown}")

    return df


def build_feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Build deterministic, leakage-free pre-treatment features."""
    recency = df["recency"].astype(float)
    history = df["history"].astype(float)
    mens = df["mens"].astype(float)
    womens = df["womens"].astype(float)
    newbie = df["newbie"].astype(float)

    zip_clean = df["zip_code"].replace({"Surburban": "Suburban"}).astype(str)
    channel_clean = df["channel"].astype(str)

    features: dict[str, pd.Series | np.ndarray] = {
        "recency": recency,
        "history": history,
        "log_history": np.log1p(np.maximum(history, 0.0)),
        "mens": mens,
        "womens": womens,
        "both_categories": mens * womens,
        "newbie": newbie,
        "history_per_recency": history / (recency + 1.0),
    }

    for cat in ZIP_CATEGORIES:
        features[f"zip_code_{cat}"] = (zip_clean == cat).astype(float)
    for cat in CHANNEL_CATEGORIES:
        features[f"channel_{cat}"] = (channel_clean == cat).astype(float)

    X = pd.DataFrame(features, index=df.index)[FEATURE_COLUMNS]
    return X, list(FEATURE_COLUMNS)


def make_train_test_split(
    df: pd.DataFrame,
    outcome_col: str = "visit",
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/test split preserving arm proportions and outcome rates."""
    strat_outcome = df["conversion"] if outcome_col == "spend" else df[outcome_col]
    strat_key = df["segment"].astype(str) + "_" + strat_outcome.astype(str)
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=strat_key,
    )
    return train_df.copy(), test_df.copy()
