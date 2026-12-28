"""Train the VCT Win Rate XGBoost model, save metrics, and export README charts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Ensure repository root is importable when executed as `python src/train.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pipeline import (  # noqa: E402
    ASSETS_DIR,
    DATA_DIR,
    DEFAULT_METRICS_PATH,
    DEFAULT_MODEL_PATH,
    MODELS_DIR,
    load_and_prepare_season,
    predict_win_rate,
    train_xgboost_model,
)

# Clean academic visual style
plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "#FAFBFD",
        "axes.edgecolor": "#CBD5E1",
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.7,
        "font.size": 10.5,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
    }
)

PRIMARY_BLUE = "#1D4ED8"
ACCENT_RED = "#DC2626"
ACCENT_TEAL = "#0F766E"
SLATE_DARK = "#1E293B"


def generate_charts(
    team_stats_train: pd.DataFrame,
    team_stats_2026: pd.DataFrame,
    model,
    metrics: dict,
    assets_dir: Path = ASSETS_DIR,
) -> list[Path]:
    """Generate and save all 5 publication-quality English PNG charts."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Team Rating vs Win Rate (Scatter + XGBoost Curve)
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    ax.scatter(
        team_stats_train["Team Rating"],
        team_stats_train["Win Rate"],
        color=PRIMARY_BLUE,
        alpha=0.72,
        s=58,
        edgecolor="white",
        linewidth=0.7,
        label="VCT 2024–2025 Teams",
        zorder=3,
    )
    x_grid = np.linspace(
        team_stats_train["Team Rating"].min(),
        team_stats_train["Team Rating"].max(),
        250,
    )
    y_grid = predict_win_rate(model, x_grid)
    ax.plot(
        x_grid,
        y_grid,
        color=ACCENT_RED,
        linewidth=2.4,
        label="XGBoost Regressor Curve",
        zorder=4,
    )
    ax.set_xlabel("Average Team Rating 2.0 (VLR.gg)")
    ax.set_ylabel("Win Rate (%)")
    ax.set_title("Team Rating 2.0 vs. Win Rate (VCT 2024–2025)")
    ax.set_ylim(-4, 104)
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1")
    fig.tight_layout()
    p1 = assets_dir / "rating_vs_winrate.png"
    fig.savefig(p1, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # 2. Correlation Heatmap
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    corr = team_stats_train[["Team Rating", "Win Rate"]].corr()
    sns.heatmap(
        corr,
        annot=True,
        fmt=".3f",
        cmap="Blues",
        vmin=-1,
        vmax=1,
        square=True,
        cbar_kws={"shrink": 0.85},
        annot_kws={"size": 14, "weight": "bold"},
        linewidths=1.0,
        linecolor="white",
        ax=ax,
    )
    ax.set_title("Correlation: Team Rating 2.0 vs. Win Rate", pad=12)
    ax.grid(False)
    ax.tick_params(axis="x", rotation=0)
    ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()
    p2 = assets_dir / "correlation_heatmap.png"
    fig.savefig(p2, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # 3. Distribution of Team Ratings
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    ratings = team_stats_train["Team Rating"]
    ax.hist(
        ratings,
        bins=20,
        color=ACCENT_TEAL,
        alpha=0.82,
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
    )
    mean_r = float(ratings.mean())
    median_r = float(ratings.median())
    ax.axvline(
        mean_r,
        color=ACCENT_RED,
        linestyle="--",
        linewidth=2.0,
        label=f"Mean: {mean_r:.3f}",
        zorder=4,
    )
    ax.axvline(
        median_r,
        color=SLATE_DARK,
        linestyle=":",
        linewidth=1.8,
        label=f"Median: {median_r:.3f}",
        zorder=4,
    )
    ax.set_xlabel("Average Team Rating 2.0 (VLR.gg)")
    ax.set_ylabel("Number of Teams")
    ax.set_title("Distribution of Team Rating 2.0 (VCT 2024–2025)")
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1")
    fig.tight_layout()
    p3 = assets_dir / "team_rating_distribution.png"
    fig.savefig(p3, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3)

    # 4. Average Win Rate by Team (Horizontal Bar Chart — tall for full legibility)
    sorted_teams = team_stats_train.sort_values("Win Rate", ascending=True)
    n_teams = len(sorted_teams)
    fig_height = max(8.5, n_teams * 0.27)
    fig, ax = plt.subplots(figsize=(10.0, fig_height))
    norm_vals = sorted_teams["Win Rate"] / 100.0
    colors = plt.cm.Blues(0.32 + 0.62 * norm_vals)
    bars = ax.barh(
        sorted_teams["Teams"],
        sorted_teams["Win Rate"],
        color=colors,
        edgecolor="white",
        linewidth=0.4,
        height=0.78,
        zorder=3,
    )
    ax.set_xlim(0, 108)
    for bar, val in zip(bars, sorted_teams["Win Rate"]):
        ax.text(
            min(val + 1.0, 101.5),
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            ha="left",
            fontsize=8.0,
            color="#334155",
        )
    ax.set_xlabel("Win Rate (%)")
    ax.set_title(f"Average Win Rate by Team (VCT 2024–2025, n = {n_teams} Teams)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=8.8)
    fig.tight_layout()
    p4 = assets_dir / "team_winrate_ranking.png"
    fig.savefig(p4, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved.append(p4)

    # 5. Temporal Validation: Actual vs. Predicted Win Rate (Unseen VCT 2026)
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    actual = team_stats_2026["Actual Win Rate"]
    predicted = team_stats_2026["Predicted Win Rate"]

    ax.plot(
        [0, 100],
        [0, 100],
        color=ACCENT_RED,
        linestyle="--",
        linewidth=1.8,
        label="Ideal Prediction (y = x)",
        zorder=2,
    )
    scatter = ax.scatter(
        actual,
        predicted,
        c=team_stats_2026["Team Rating"],
        cmap="viridis",
        s=68,
        alpha=0.88,
        edgecolor="white",
        linewidth=0.7,
        label="VCT 2026 Teams",
        zorder=3,
    )
    cbar = fig.colorbar(scatter, ax=ax, pad=0.02)
    cbar.set_label("Team Rating 2.0", fontsize=10)

    # Clean, non-overlapping callouts for notable VCT 2026 teams
    callout_offsets = {
        "100 Thieves": (-68, 22),
        "Paper Rex": (12, 14),
        "G2 Esports": (-48, -32),
        "Nongshim RedForce": (-92, 24),
        "FunPlus Phoenix": (10, 12),
        "LEVIATÁN": (12, -10),
        "TYLOO": (-52, 12),
    }
    team_lookup = team_stats_2026.set_index("Teams")
    for team_name, (dx, dy) in callout_offsets.items():
        if team_name in team_lookup.index:
            row = team_lookup.loc[team_name]
            ax.annotate(
                team_name,
                xy=(row["Actual Win Rate"], row["Predicted Win Rate"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8.3,
                color=SLATE_DARK,
                arrowprops={
                    "arrowstyle": "-",
                    "color": "#64748B",
                    "linewidth": 0.75,
                    "shrinkA": 2,
                    "shrinkB": 4,
                },
                bbox={
                    "boxstyle": "round,pad=0.2",
                    "facecolor": "white",
                    "edgecolor": "#CBD5E1",
                    "alpha": 0.88,
                },
                zorder=5,
            )

    r2_2026 = metrics["temporal_validation_2026"]["r2"]
    mae_2026 = metrics["temporal_validation_2026"]["mae"]
    rmse_2026 = metrics["temporal_validation_2026"]["rmse"]
    metric_text = (
        f"Unseen VCT 2026 (n = {len(team_stats_2026)})\n"
        f"R² Score: {r2_2026:.4f}\n"
        f"MAE: {mae_2026:.2f}%\n"
        f"RMSE: {rmse_2026:.2f}%"
    )
    ax.text(
        0.03,
        0.96,
        metric_text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9.5,
        bbox={
            "boxstyle": "round,pad=0.45",
            "facecolor": "white",
            "edgecolor": "#CBD5E1",
            "alpha": 0.94,
        },
        zorder=6,
    )

    ax.set_xlim(-4, 105)
    ax.set_ylim(-2, 82)
    ax.set_xlabel("Actual Win Rate (%)")
    ax.set_ylabel("Predicted Win Rate (%)")
    ax.set_title("Temporal Validation: Actual vs. Predicted Win Rate (VCT 2026)")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1")
    fig.tight_layout()
    p5 = assets_dir / "actual_vs_predicted_2026.png"
    fig.savefig(p5, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved.append(p5)

    return saved


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("Loading VCT 2024–2025 training data...")
    merged_train, player_stats_train, team_stats_train = load_and_prepare_season(
        DATA_DIR, years=(2024, 2025), min_matches=5, player_min_matches=5
    )

    print("Loading unseen VCT 2026 temporal validation data...")
    merged_2026, player_stats_2026, team_stats_2026 = load_and_prepare_season(
        DATA_DIR, years=(2026,), min_matches=None, player_min_matches=None
    )

    print("Training XGBoost Regressor...")
    model, X_train, X_test, y_train, y_test = train_xgboost_model(team_stats_train)
    y_pred_test = model.predict(X_test)

    # Predictions on unseen VCT 2026 data
    team_stats_2026 = team_stats_2026.copy()
    team_stats_2026["Actual Win Rate"] = team_stats_2026["Win Rate"]
    team_stats_2026["Predicted Win Rate"] = predict_win_rate(
        model, team_stats_2026["Team Rating"]
    )
    team_stats_2026["Absolute Error"] = (
        team_stats_2026["Actual Win Rate"] - team_stats_2026["Predicted Win Rate"]
    ).abs()

    corr_r = float(team_stats_train["Team Rating"].corr(team_stats_train["Win Rate"]))
    mse_test = float(mean_squared_error(y_test, y_pred_test))
    rmse_test = float(np.sqrt(mse_test))
    mae_test = float(mean_absolute_error(y_test, y_pred_test))
    r2_test = float(r2_score(y_test, y_pred_test))

    mse_2026 = float(
        mean_squared_error(
            team_stats_2026["Actual Win Rate"], team_stats_2026["Predicted Win Rate"]
        )
    )
    rmse_2026 = float(np.sqrt(mse_2026))
    mae_2026 = float(
        mean_absolute_error(
            team_stats_2026["Actual Win Rate"], team_stats_2026["Predicted Win Rate"]
        )
    )
    r2_2026 = float(
        r2_score(
            team_stats_2026["Actual Win Rate"], team_stats_2026["Predicted Win Rate"]
        )
    )

    sample_rating = 1.15
    sample_pred = float(predict_win_rate(model, sample_rating))

    metrics = {
        "model": {
            "algorithm": "XGBRegressor",
            "n_estimators": 100,
            "learning_rate": 0.1,
            "max_depth": 3,
            "random_state": 42,
            "test_size": 0.2,
        },
        "dataset": {
            "train_2024_2025_records": int(len(merged_train)),
            "train_2024_2025_players": int(len(player_stats_train)),
            "train_2024_2025_teams": int(len(team_stats_train)),
            "train_split_teams": int(len(X_train)),
            "holdout_split_teams": int(len(X_test)),
            "validation_2026_records": int(len(merged_2026)),
            "validation_2026_players": int(len(player_stats_2026)),
            "validation_2026_teams": int(len(team_stats_2026)),
            "team_rating_mean_2024_2025": round(
                float(team_stats_train["Team Rating"].mean()), 4
            ),
            "team_rating_std_2024_2025": round(
                float(team_stats_train["Team Rating"].std()), 4
            ),
            "team_rating_min_2024_2025": round(
                float(team_stats_train["Team Rating"].min()), 4
            ),
            "team_rating_max_2024_2025": round(
                float(team_stats_train["Team Rating"].max()), 4
            ),
        },
        "correlation_2024_2025": {
            "pearson_r": round(corr_r, 4),
        },
        "holdout_2024_2025": {
            "r2": round(r2_test, 4),
            "mse": round(mse_test, 2),
            "rmse": round(rmse_test, 2),
            "mae": round(mae_test, 2),
        },
        "temporal_validation_2026": {
            "r2": round(r2_2026, 4),
            "mse": round(mse_2026, 2),
            "rmse": round(rmse_2026, 2),
            "mae": round(mae_2026, 2),
        },
        "sample_prediction": {
            "team_rating": sample_rating,
            "predicted_win_rate": round(sample_pred, 2),
        },
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model.save_model(str(DEFAULT_MODEL_PATH))
    DEFAULT_METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("Exporting charts to assets/...")
    saved_charts = generate_charts(team_stats_train, team_stats_2026, model, metrics)

    print("\n=== Training & Validation Summary ===")
    print(
        f"VCT 2024–2025 Teams: {len(team_stats_train)} "
        f"(train={len(X_train)}, test={len(X_test)}) | "
        f"Records: {len(merged_train):,} | Players: {len(player_stats_train)}"
    )
    print(f"Pearson Correlation (Team Rating vs Win Rate): r = {corr_r:.4f}")
    print(
        f"Holdout 2024–2025: R² = {r2_test:.4f} | MSE = {mse_test:.2f} | "
        f"RMSE = {rmse_test:.2f}% | MAE = {mae_test:.2f}%"
    )
    print(
        f"Sample Prediction (Rating {sample_rating:.2f}): {sample_pred:.2f}% Win Rate"
    )
    print(
        f"Temporal Validation 2026 (n={len(team_stats_2026)} teams): "
        f"R² = {r2_2026:.4f} | MAE = {mae_2026:.2f}% | RMSE = {rmse_2026:.2f}%"
    )
    print(f"\nSaved model:   {DEFAULT_MODEL_PATH}")
    print(f"Saved metrics: {DEFAULT_METRICS_PATH}")
    print("Saved charts:")
    for path in saved_charts:
        print(f"  - {path}")


if __name__ == "__main__":
    main()
