"""Core data loading, preprocessing, XGBoost training, and inference helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
MODELS_DIR = REPO_ROOT / "models"
ASSETS_DIR = REPO_ROOT / "assets"
DEFAULT_MODEL_PATH = MODELS_DIR / "xgb_vct_winrate.json"
DEFAULT_METRICS_PATH = MODELS_DIR / "metrics.json"

REQUIRED_STAT_COLS = ["Player", "Teams", "Tournament", "Stage", "Match Type", "Rating"]
JOIN_KEYS = ["Tournament", "Stage", "Match Type"]


def load_and_prepare_season(
    data_dir: Path | str = DATA_DIR,
    years: Sequence[int] = (2024, 2025),
    min_matches: int | None = 5,
    player_min_matches: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load VCT CSV files for the given years and aggregate player/team stats.

    Matches the preprocessing logic of the academic notebook so training metrics
    and temporal validation results are 100% reproducible.

    Parameters
    ----------
    data_dir:
        Root directory containing ``vct_<year>/players_stats/players_stats.csv``
        and ``vct_<year>/matches/scores.csv``.
    years:
        Sequence of VCT season years to concatenate (e.g., ``(2024, 2025)``).
    min_matches:
        Minimum merged match records required per team. Pass ``None`` to keep
        all teams (used for VCT 2026 temporal validation to match the paper).
    player_min_matches:
        Minimum merged match records required per player.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        ``(merged_df, player_stats, team_stats)``.
    """
    base_dir = Path(data_dir)
    stat_frames: list[pd.DataFrame] = []
    score_frames: list[pd.DataFrame] = []

    for year in years:
        stats_path = base_dir / f"vct_{year}" / "players_stats" / "players_stats.csv"
        scores_path = base_dir / f"vct_{year}" / "matches" / "scores.csv"
        if not stats_path.exists():
            raise FileNotFoundError(f"Missing player stats file: {stats_path}")
        if not scores_path.exists():
            raise FileNotFoundError(f"Missing match scores file: {scores_path}")

        stat_frames.append(pd.read_csv(stats_path, encoding="utf-8"))
        score_frames.append(pd.read_csv(scores_path, encoding="utf-8"))

    players_raw = pd.concat(stat_frames, ignore_index=True)
    players_raw = players_raw[REQUIRED_STAT_COLS].dropna()

    scores = pd.concat(score_frames, ignore_index=True)
    scores["Winner Team"] = scores.apply(
        lambda row: row["Team A"]
        if row["Team A Score"] > row["Team B Score"]
        else row["Team B"],
        axis=1,
    )

    merged = players_raw.merge(
        scores[[*JOIN_KEYS, "Team A", "Team B", "Winner Team"]],
        on=JOIN_KEYS,
        how="left",
    )
    merged = merged[
        (merged["Teams"] == merged["Team A"]) | (merged["Teams"] == merged["Team B"])
    ].copy()
    merged["Wins"] = (merged["Teams"] == merged["Winner Team"]).astype(int)

    player_stats = (
        merged.groupby("Player")
        .agg(
            Matches=("Wins", "count"),
            Wins=("Wins", "sum"),
            **{"Avg Rating": ("Rating", "mean")},
        )
        .reset_index()
    )
    player_stats["Win Rate"] = (player_stats["Wins"] / player_stats["Matches"]) * 100
    if player_min_matches is not None:
        player_stats = player_stats[player_stats["Matches"] >= player_min_matches]
    player_stats = player_stats.sort_values(by="Avg Rating", ascending=False).reset_index(
        drop=True
    )

    team_stats = (
        merged.groupby("Teams")
        .agg(
            Matches=("Wins", "count"),
            Wins=("Wins", "sum"),
            **{"Team Rating": ("Rating", "mean")},
        )
        .reset_index()
    )
    team_stats["Win Rate"] = (team_stats["Wins"] / team_stats["Matches"]) * 100
    if min_matches is not None:
        team_stats = team_stats[team_stats["Matches"] >= min_matches]
    team_stats = team_stats.reset_index(drop=True)

    return merged, player_stats, team_stats


def train_xgboost_model(
    team_stats_train: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[XGBRegressor, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Train the XGBoost Regressor using the paper's exact hyperparameters."""
    X = team_stats_train[["Team Rating"]]
    y = team_stats_train["Win Rate"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = XGBRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=random_state,
    )
    model.fit(X_train, y_train)
    return model, X_train, X_test, y_train, y_test


def predict_win_rate(
    model: XGBRegressor,
    team_rating: float | Iterable[float] | np.ndarray | pd.Series,
) -> float | np.ndarray:
    """Predict team win rate (%) from one or more Team Rating 2.0 values."""
    is_scalar = np.ndim(team_rating) == 0
    values = [float(team_rating)] if is_scalar else [float(v) for v in team_rating]
    features = pd.DataFrame({"Team Rating": values})
    preds = model.predict(features)
    if is_scalar:
        return float(preds[0])
    return np.asarray(preds, dtype=float)


def load_model(model_path: Path | str = DEFAULT_MODEL_PATH) -> XGBRegressor:
    """Load a saved XGBRegressor model from JSON format."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Saved model not found at {path}. Run `python src/train.py` first."
        )
    model = XGBRegressor()
    model.load_model(str(path))
    return model
