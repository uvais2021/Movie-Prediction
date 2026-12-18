from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_PATH = Path(__file__).resolve().parent / "recent_movies_2024_2026.csv"

NUMERIC_FEATURES = [
    "release_year",
    "runtime_minutes",
    "log_vote_count",
    "log_budget",
    "log_box_office",
    "box_office_budget_ratio",
    "release_month_sin",
    "release_month_cos",
]
CATEGORICAL_FEATURES = [
    "genres",
    "production_type",
    "content_rating",
    "language",
    "country",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

STUDIO_NAMES = (
    "20th century",
    "amazon mgm",
    "amazon studios",
    "apple original",
    "columbia pictures",
    "disney",
    "lionsgate",
    "mgm",
    "netflix",
    "paramount",
    "sony pictures",
    "universal",
    "warner bros",
)


def _production_type(company):
    company = str(company).lower()
    return (
        "Studio"
        if any(studio_name in company for studio_name in STUDIO_NAMES)
        else "Independent"
    )


def _prepare_features(data):
    frame = data.copy()
    if "production_type" not in frame:
        frame["production_type"] = frame["production_company"].map(_production_type)

    frame["log_vote_count"] = np.log1p(
        pd.to_numeric(frame["vote_count"], errors="coerce").clip(lower=0)
    )
    frame["log_budget"] = np.log1p(
        pd.to_numeric(frame["budget_usd"], errors="coerce").clip(lower=0)
    )
    frame["log_box_office"] = np.log1p(
        pd.to_numeric(frame["box_office_usd"], errors="coerce").clip(lower=0)
    )
    frame["box_office_budget_ratio"] = (
        pd.to_numeric(frame["box_office_usd"], errors="coerce")
        / pd.to_numeric(frame["budget_usd"], errors="coerce").replace(0, np.nan)
    )
    month = pd.to_numeric(frame["release_month"], errors="coerce")
    named_month = pd.to_datetime(
        frame["release_month"], format="%B", errors="coerce"
    ).dt.month
    month = month.fillna(named_month)
    frame["release_month_sin"] = np.sin(2 * np.pi * month / 12)
    frame["release_month_cos"] = np.cos(2 * np.pi * month / 12)
    return frame[FEATURES]


def _make_pipeline(algorithm):
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", min_frequency=2)),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline([("preprocessor", preprocessor), ("model", algorithm)])


def train_model(data_path=DATA_PATH):
    data = pd.read_csv(data_path)
    data = data.dropna(subset=["rating_out_of_10"]).copy()

    numeric_columns = [
        "release_year",
        "release_day",
        "vote_count",
        "runtime_minutes",
        "box_office_usd",
        "budget_usd",
        "rating_out_of_10",
    ]
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    month_number = pd.to_numeric(data["release_month"], errors="coerce")
    month_name = pd.to_datetime(
        data["release_month"], format="%B", errors="coerce"
    ).dt.month
    data["release_month"] = month_number.fillna(month_name)
    data = data.dropna(subset=["rating_out_of_10"])

    features = _prepare_features(data)
    target = data["rating_out_of_10"]
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42
    )

    models = {
        "Ridge": Ridge(alpha=10),
        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            max_depth=12,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=300,
            max_depth=12,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=2,
            loss="huber",
            random_state=42,
        ),
    }

    results = []
    trained_models = {}
    for name, algorithm in models.items():
        pipeline = _make_pipeline(algorithm)
        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)
        results.append(
            {
                "Model": name,
                "MAE": mean_absolute_error(y_test, predictions),
                "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
                "R2": r2_score(y_test, predictions),
            }
        )
        trained_models[name] = pipeline

    results.sort(key=lambda result: result["MAE"])
    best_name = results[0]["Model"]

    genre_options = sorted(data["genres"].dropna().astype(str).unique().tolist())
    language_options = sorted(data["language"].dropna().astype(str).unique().tolist())
    year_values = data["release_year"].dropna()
    defaults = {
        "release_month": float(data["release_month"].median()),
        "vote_count": float(data["vote_count"].median()),
        "budget_usd": float(data["budget_usd"].median()),
        "box_office_usd": float(data["box_office_usd"].median()),
        "content_rating": str(data["content_rating"].mode().iloc[0]),
        "country": str(data["country"].mode().iloc[0]),
    }
    return {
        "model": trained_models[best_name],
        "model_name": best_name,
        "metrics": results[0],
        "results": results,
        "defaults": defaults,
        "options": {
            "genres": genre_options,
            "languages": language_options,
            "production_types": ["Independent", "Studio"],
            "year_range": [int(year_values.min()), int(year_values.max())],
        },
        "training_rows": len(data),
    }


def predict_rating(model, values, defaults):
    row = {
        "release_year": values["release_year"],
        "runtime_minutes": values["runtime_minutes"],
        "genres": values["genre"],
        "production_type": values["production_type"],
        "language": values["language"],
        "release_month": defaults["release_month"],
        "vote_count": defaults["vote_count"],
        "budget_usd": defaults["budget_usd"],
        "box_office_usd": defaults["box_office_usd"],
        "content_rating": defaults["content_rating"],
        "country": defaults["country"],
    }
    features = _prepare_features(pd.DataFrame([row]))
    return float(np.clip(model.predict(features)[0], 0, 10))
