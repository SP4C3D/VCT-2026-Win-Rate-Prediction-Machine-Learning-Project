"""CLI prediction tool for the VCT Win Rate XGBoost model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure repository root is importable when executed as `python src/predict.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pipeline import (  # noqa: E402
    DATA_DIR,
    DEFAULT_MODEL_PATH,
    load_and_prepare_season,
    load_model,
    predict_win_rate,
    train_xgboost_model,
)


def _get_model():
    if DEFAULT_MODEL_PATH.exists():
        return load_model(DEFAULT_MODEL_PATH)
    _, _, team_stats_train = load_and_prepare_season(
        DATA_DIR, years=(2024, 2025), min_matches=5
    )
    model, *_ = train_xgboost_model(team_stats_train)
    return model


def _print_rating_prediction(
    model, rating: float, team_stats_train: pd.DataFrame, header: str | None = None
) -> None:
    pred = float(predict_win_rate(model, rating))
    percentile = float((team_stats_train["Team Rating"] <= rating).mean() * 100)

    if header:
        print(f"\n{header}")
    print(f"  Team Rating 2.0 : {rating:.4f}")
    print(f"  Predicted Win % : {pred:.2f}%")
    print(f"  Historical Rank : {percentile:.1f}th percentile (VCT 2024–2025)")

    closest = team_stats_train.assign(
        diff=(team_stats_train["Team Rating"] - rating).abs()
    ).nsmallest(3, "diff")
    print("\n  Closest historical VCT 2024–2025 teams by Rating 2.0:")
    for _, row in closest.iterrows():
        print(
            f"    - {row['Teams']:<22s} "
            f"Rating: {row['Team Rating']:.4f} | "
            f"Actual Win Rate: {row['Win Rate']:.2f}% ({int(row['Matches'])} records)"
        )


def _lookup_team(
    model,
    query: str,
    team_stats_train: pd.DataFrame,
    team_stats_2026: pd.DataFrame,
) -> None:
    q = query.strip().lower()
    m_train = team_stats_train[
        team_stats_train["Teams"].str.lower().str.contains(q, na=False, regex=False)
    ]
    m_2026 = team_stats_2026[
        team_stats_2026["Teams"].str.lower().str.contains(q, na=False, regex=False)
    ]

    if m_train.empty and m_2026.empty:
        print(f"No VCT team found matching '{query}'.")
        return

    if not m_train.empty:
        print(f"\n=== VCT 2024–2025 Matches for '{query}' ===")
        for _, row in m_train.iterrows():
            pred = float(predict_win_rate(model, row["Team Rating"]))
            print(
                f"  {row['Teams']:<22s} | Rating: {row['Team Rating']:.4f} | "
                f"Actual: {row['Win Rate']:.2f}% | Predicted: {pred:.2f}% | "
                f"Records: {int(row['Matches'])}"
            )

    if not m_2026.empty:
        print(f"\n=== VCT 2026 (Unseen) Matches for '{query}' ===")
        for _, row in m_2026.iterrows():
            pred = float(predict_win_rate(model, row["Team Rating"]))
            err = abs(row["Win Rate"] - pred)
            print(
                f"  {row['Teams']:<22s} | Rating: {row['Team Rating']:.4f} | "
                f"Actual: {row['Win Rate']:.2f}% | Predicted: {pred:.2f}% | "
                f"Abs Error: {err:.2f}% | Records: {int(row['Matches'])}"
            )


def _interactive_prompt(
    model, team_stats_train: pd.DataFrame, team_stats_2026: pd.DataFrame
) -> None:
    print("VCT Win Rate Predictor (Interactive Mode)")
    print("Enter a Team Rating 2.0 (e.g. 1.15), a team name (e.g. Paper Rex), or 'q' to quit.")
    while True:
        try:
            raw = input("\nRating or team name > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not raw or raw.lower() in {"q", "quit", "exit"}:
            break
        try:
            rating = float(raw)
        except ValueError:
            _lookup_team(model, raw, team_stats_train, team_stats_2026)
        else:
            _print_rating_prediction(model, rating, team_stats_train)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="Predict Valorant VCT team win rate (%) from VLR.gg Rating 2.0."
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--rating",
        type=float,
        help="Average Team Rating 2.0 (e.g., --rating 1.15).",
    )
    group.add_argument(
        "--roster",
        type=float,
        nargs="+",
        metavar="R",
        help="List of player Rating 2.0 values to average (e.g., --roster 1.25 1.12 1.05 0.98 0.95).",
    )
    group.add_argument(
        "--team",
        type=str,
        help="Look up a VCT team by name (case-insensitive substring match).",
    )
    args = parser.parse_args()

    model = _get_model()
    _, _, team_stats_train = load_and_prepare_season(
        DATA_DIR, years=(2024, 2025), min_matches=5
    )
    _, _, team_stats_2026 = load_and_prepare_season(
        DATA_DIR, years=(2026,), min_matches=None
    )

    if args.rating is not None:
        _print_rating_prediction(
            model, args.rating, team_stats_train, header="=== Single Rating Prediction ==="
        )
    elif args.roster is not None:
        roster_avg = float(np.mean(args.roster))
        formatted = ", ".join(f"{r:.2f}" for r in args.roster)
        _print_rating_prediction(
            model,
            roster_avg,
            team_stats_train,
            header=f"=== Roster Prediction ({len(args.roster)} players: [{formatted}]) ===",
        )
    elif args.team is not None:
        _lookup_team(model, args.team, team_stats_train, team_stats_2026)
    else:
        _interactive_prompt(model, team_stats_train, team_stats_2026)


if __name__ == "__main__":
    main()
