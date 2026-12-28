"""Interactive Streamlit web demo for VCT Win Rate Prediction (Rating 2.0 -> Win Rate %)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Ensure repo root is importable on Streamlit Cloud and locally
REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pipeline import (  # noqa: E402
    DATA_DIR,
    DEFAULT_METRICS_PATH,
    DEFAULT_MODEL_PATH,
    load_and_prepare_season,
    load_model,
    predict_win_rate,
    train_xgboost_model,
)

st.set_page_config(
    page_title="VCT Win Rate Predictor",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_data(show_spinner=False)
def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    _, player_stats_train, team_stats_train = load_and_prepare_season(
        DATA_DIR, years=(2024, 2025), min_matches=5, player_min_matches=5
    )
    _, _, team_stats_2026 = load_and_prepare_season(
        DATA_DIR, years=(2026,), min_matches=None, player_min_matches=None
    )
    return player_stats_train, team_stats_train, team_stats_2026


@st.cache_resource(show_spinner=False)
def get_model_and_metrics(
    team_stats_train: pd.DataFrame, team_stats_2026: pd.DataFrame
) -> tuple[object, dict]:
    if DEFAULT_MODEL_PATH.exists():
        model = load_model(DEFAULT_MODEL_PATH)
        _, _, X_test, _, y_test = train_xgboost_model(team_stats_train)
    else:
        model, _, X_test, _, y_test = train_xgboost_model(team_stats_train)

    if DEFAULT_METRICS_PATH.exists():
        metrics = json.loads(DEFAULT_METRICS_PATH.read_text(encoding="utf-8"))
        return model, metrics

    y_pred_test = model.predict(X_test)
    pred_2026 = predict_win_rate(model, team_stats_2026["Team Rating"])
    corr_r = float(team_stats_train["Team Rating"].corr(team_stats_train["Win Rate"]))
    mse_test = float(mean_squared_error(y_test, y_pred_test))
    mae_2026 = float(mean_absolute_error(team_stats_2026["Win Rate"], pred_2026))
    mse_2026 = float(mean_squared_error(team_stats_2026["Win Rate"], pred_2026))
    metrics = {
        "correlation_2024_2025": {"pearson_r": round(corr_r, 4)},
        "holdout_2024_2025": {
            "r2": round(float(r2_score(y_test, y_pred_test)), 4),
            "mse": round(mse_test, 2),
            "rmse": round(float(np.sqrt(mse_test)), 2),
        },
        "temporal_validation_2026": {
            "r2": round(float(r2_score(team_stats_2026["Win Rate"], pred_2026)), 4),
            "mae": round(mae_2026, 2),
            "rmse": round(float(np.sqrt(mse_2026)), 2),
        },
    }
    return model, metrics


def main() -> None:
    player_stats_train, team_stats_train, team_stats_2026 = load_datasets()
    model, metrics = get_model_and_metrics(team_stats_train, team_stats_2026)

    # Prepare 2026 validation dataframe with predictions
    val_df = team_stats_2026.copy()
    val_df["Actual Win Rate"] = val_df["Win Rate"]
    val_df["Predicted Win Rate"] = predict_win_rate(model, val_df["Team Rating"])
    val_df["Absolute Error"] = (
        val_df["Actual Win Rate"] - val_df["Predicted Win Rate"]
    ).abs()

    # Header
    st.title("🎯 VCT Win Rate Prediction Demo")
    st.caption(
        "Predicting Valorant Champions Tour (VCT) team win rate percentages from "
        "aggregated VLR.gg **Rating 2.0** using **XGBoost Regressor** — trained on "
        "VCT 2024–2025 and temporally validated on unseen VCT 2026 data."
    )

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric(
        "Rating vs. Win Rate (r)",
        f"{metrics['correlation_2024_2025']['pearson_r']:.2f}",
        help="Pearson correlation on VCT 2024–2025 training teams",
    )
    kpi2.metric(
        "2024–2025 Holdout R²",
        f"{metrics['holdout_2024_2025']['r2']:.4f}",
        help=f"RMSE: {metrics['holdout_2024_2025']['rmse']:.2f}% on 20% random split",
    )
    kpi3.metric(
        "2026 Temporal R²",
        f"{metrics['temporal_validation_2026']['r2']:.4f}",
        help="Strict out-of-time validation on unseen VCT 2026 teams",
    )
    kpi4.metric(
        "2026 Temporal MAE",
        f"{metrics['temporal_validation_2026']['mae']:.2f}%",
        help="Mean Absolute Error across unseen VCT 2026 teams",
    )

    st.divider()

    tab_sim, tab_roster, tab_val = st.tabs(
        [
            "Team Rating Simulator",
            "5-Player Roster Builder",
            "VCT 2026 Temporal Validation",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: Team Rating Simulator
    # ------------------------------------------------------------------
    with tab_sim:
        col_ctrl, col_chart = st.columns([1, 2], gap="large")

        with col_ctrl:
            st.subheader("Simulate a Team")
            team_options = ["Custom Rating"] + sorted(
                team_stats_train["Teams"].tolist()
            )
            preset = st.selectbox(
                "Preset from VCT 2024–2025 team (optional)",
                options=team_options,
                index=0,
            )

            default_rating = 1.15
            if preset != "Custom Rating":
                default_rating = float(
                    team_stats_train.loc[
                        team_stats_train["Teams"] == preset, "Team Rating"
                    ].iloc[0]
                )
                default_rating = float(np.clip(round(default_rating, 3), 0.75, 1.25))

            sim_rating = st.slider(
                "Average Team Rating 2.0",
                min_value=0.75,
                max_value=1.25,
                value=default_rating,
                step=0.01,
                key=f"slider_{preset}",
            )

            sim_pred = float(predict_win_rate(model, sim_rating))
            percentile = float(
                (team_stats_train["Team Rating"] <= sim_rating).mean() * 100
            )

            st.metric("Predicted Win Rate", f"{sim_pred:.2f}%")
            st.info(
                f"A Team Rating 2.0 of **{sim_rating:.2f}** ranks in the "
                f"**{percentile:.1f}th percentile** of VCT 2024–2025 teams."
            )

            if preset != "Custom Rating":
                actual_wr = float(
                    team_stats_train.loc[
                        team_stats_train["Teams"] == preset, "Win Rate"
                    ].iloc[0]
                )
                st.caption(
                    f"Actual 2024–2025 win rate for **{preset}**: **{actual_wr:.2f}%**"
                )

            closest = team_stats_train.assign(
                diff=(team_stats_train["Team Rating"] - sim_rating).abs()
            ).nsmallest(3, "diff")[["Teams", "Team Rating", "Win Rate"]]
            st.markdown("**Closest Historical Teams**")
            st.dataframe(
                closest.rename(columns={"Teams": "Team"}).style.format(
                    {"Team Rating": "{:.3f}", "Win Rate": "{:.1f}%"}
                ),
                hide_index=True,
                width="stretch",
            )

        with col_chart:
            x_min = min(0.75, float(team_stats_train["Team Rating"].min()))
            x_max = max(1.25, float(team_stats_train["Team Rating"].max()))
            x_grid = np.linspace(x_min, x_max, 250)
            y_grid = predict_win_rate(model, x_grid)

            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=team_stats_train["Team Rating"],
                    y=team_stats_train["Win Rate"],
                    mode="markers",
                    name="VCT 2024–2025 Teams",
                    marker={"size": 9, "color": "#2563EB", "opacity": 0.72},
                    customdata=team_stats_train[["Teams", "Matches"]],
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        "Rating 2.0: %{x:.3f}<br>"
                        "Actual Win Rate: %{y:.2f}%<br>"
                        "Records: %{customdata[1]}<extra></extra>"
                    ),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=x_grid,
                    y=y_grid,
                    mode="lines",
                    name="XGBoost Prediction Curve",
                    line={"color": "#DC2626", "width": 2.6},
                    hovertemplate="Rating %{x:.3f} → %{y:.2f}%<extra>XGBoost</extra>",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[sim_rating],
                    y=[sim_pred],
                    mode="markers",
                    name="Your Simulated Team",
                    marker={
                        "size": 16,
                        "color": "#F59E0B",
                        "symbol": "star",
                        "line": {"color": "#1E293B", "width": 1.5},
                    },
                    hovertemplate=(
                        "<b>Your Simulated Team</b><br>"
                        "Rating 2.0: %{x:.3f}<br>"
                        "Predicted Win Rate: %{y:.2f}%<extra></extra>"
                    ),
                )
            )
            fig.update_layout(
                title="Team Rating 2.0 vs. Win Rate (VCT 2024–2025)",
                xaxis_title="Average Team Rating 2.0 (VLR.gg)",
                yaxis_title="Win Rate (%)",
                yaxis_range=[-4, 105],
                height=460,
                legend={
                    "orientation": "h",
                    "yanchor": "bottom",
                    "y": 1.02,
                    "xanchor": "right",
                    "x": 1.0,
                },
                margin={"l": 40, "r": 20, "t": 70, "b": 40},
            )
            st.plotly_chart(fig, width="stretch")

    # ------------------------------------------------------------------
    # TAB 2: 5-Player Roster Builder
    # ------------------------------------------------------------------
    with tab_roster:
        st.subheader("Build a Hypothetical 5-Player Roster")
        mode = st.radio(
            "Input mode",
            options=["Select 5 real VCT players", "Enter 5 custom Rating 2.0 values"],
            horizontal=True,
        )

        roster_rows: list[dict] = []
        if mode == "Select 5 real VCT players":
            player_names = player_stats_train["Player"].tolist()
            player_lookup = player_stats_train.set_index("Player")
            default_picks = ["aspas", "Leo", "keiko", "Cryocells", "Boo"]
            cols = st.columns(5)
            for idx, col in enumerate(cols):
                default_name = default_picks[idx] if idx < len(default_picks) else player_names[idx]
                default_idx = (
                    player_names.index(default_name)
                    if default_name in player_names
                    else idx % len(player_names)
                )
                with col:
                    picked = st.selectbox(
                        f"Player {idx + 1}",
                        options=player_names,
                        index=default_idx,
                        key=f"player_pick_{idx}",
                    )
                    rating = float(player_lookup.loc[picked, "Avg Rating"])
                    matches = int(player_lookup.loc[picked, "Matches"])
                    st.caption(f"Avg Rating: **{rating:.3f}** ({matches} recs)")
                    roster_rows.append(
                        {"Slot": f"Player {idx + 1}", "Player": picked, "Rating 2.0": rating}
                    )
        else:
            default_vals = [1.20, 1.10, 1.05, 0.98, 0.92]
            cols = st.columns(5)
            for idx, col in enumerate(cols):
                with col:
                    val = st.number_input(
                        f"Player {idx + 1} Rating",
                        min_value=0.40,
                        max_value=1.80,
                        value=default_vals[idx],
                        step=0.01,
                        key=f"custom_rating_{idx}",
                    )
                    roster_rows.append(
                        {
                            "Slot": f"Player {idx + 1}",
                            "Player": f"Custom Player {idx + 1}",
                            "Rating 2.0": float(val),
                        }
                    )

        roster_df = pd.DataFrame(roster_rows)
        avg_roster_rating = float(roster_df["Rating 2.0"].mean())
        roster_pred = float(predict_win_rate(model, avg_roster_rating))
        roster_pct = float(
            (team_stats_train["Team Rating"] <= avg_roster_rating).mean() * 100
        )

        st.divider()
        r1, r2, r3 = st.columns(3)
        r1.metric("Roster Average Rating 2.0", f"{avg_roster_rating:.3f}")
        r2.metric("Predicted VCT Win Rate", f"{roster_pred:.2f}%")
        r3.metric("Percentile (VCT 2024–2025)", f"{roster_pct:.1f}th")

        st.dataframe(
            roster_df.style.format({"Rating 2.0": "{:.3f}"}),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Note: This model uses individual Rating 2.0 averages only. Real-world team "
            "performance also depends on role synergy, IGL calling, communication, and meta adaptation."
        )

    # ------------------------------------------------------------------
    # TAB 3: VCT 2026 Temporal Validation Explorer
    # ------------------------------------------------------------------
    with tab_val:
        st.subheader(
            f"Unseen VCT 2026 Temporal Validation (n = {len(val_df)} Teams)"
        )
        st.markdown(
            "The model was trained strictly on **VCT 2024–2025** data and evaluated "
            "out-of-time on **VCT 2026** teams to test robustness against roster changes "
            "and gameplay meta shifts."
        )

        fig_val = go.Figure()
        fig_val.add_trace(
            go.Scatter(
                x=[0, 100],
                y=[0, 100],
                mode="lines",
                name="Ideal Prediction (y = x)",
                line={"color": "#DC2626", "dash": "dash", "width": 2},
                hoverinfo="skip",
            )
        )
        fig_val.add_trace(
            go.Scatter(
                x=val_df["Actual Win Rate"],
                y=val_df["Predicted Win Rate"],
                mode="markers",
                name="VCT 2026 Teams",
                marker={
                    "size": 11,
                    "color": val_df["Team Rating"],
                    "colorscale": "Viridis",
                    "showscale": True,
                    "colorbar": {"title": "Rating 2.0"},
                    "line": {"color": "white", "width": 0.7},
                },
                customdata=val_df[
                    ["Teams", "Team Rating", "Absolute Error", "Matches"]
                ],
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Actual Win Rate: %{x:.2f}%<br>"
                    "Predicted Win Rate: %{y:.2f}%<br>"
                    "Team Rating 2.0: %{customdata[1]:.3f}<br>"
                    "Absolute Error: %{customdata[2]:.2f}%<br>"
                    "Records: %{customdata[3]}<extra></extra>"
                ),
            )
        )
        fig_val.update_layout(
            title="Actual vs. Predicted Win Rate — Unseen VCT 2026 Season",
            xaxis_title="Actual Win Rate (%)",
            yaxis_title="Predicted Win Rate (%)",
            xaxis_range=[-4, 105],
            yaxis_range=[-2, 82],
            height=480,
            margin={"l": 40, "r": 20, "t": 60, "b": 40},
        )
        st.plotly_chart(fig_val, width="stretch")

        search = st.text_input(
            "Filter teams by name", placeholder="e.g., Paper Rex, 100 Thieves, G2"
        )
        table_df = val_df[
            [
                "Teams",
                "Matches",
                "Team Rating",
                "Actual Win Rate",
                "Predicted Win Rate",
                "Absolute Error",
            ]
        ].rename(columns={"Teams": "Team"})
        if search.strip():
            table_df = table_df[
                table_df["Team"].str.lower().str.contains(
                    search.strip().lower(), na=False, regex=False
                )
            ]
        table_df = table_df.sort_values("Absolute Error", ascending=True)

        st.dataframe(
            table_df.style.format(
                {
                    "Team Rating": "{:.3f}",
                    "Actual Win Rate": "{:.2f}%",
                    "Predicted Win Rate": "{:.2f}%",
                    "Absolute Error": "{:.2f}%",
                }
            ),
            hide_index=True,
            width="stretch",
        )

    st.divider()
    st.caption(
        "Research by Felicia Aulia Suherman, Sebastian Benaya, Abthal Akbar, "
        "Josiah Maximus Suryadi, and Dominikus Dylon — Department of Informatics, "
        "Universitas Multimedia Nusantara. Data sourced from VLR.gg / Kaggle VCT Archives."
    )


if __name__ == "__main__":
    main()
