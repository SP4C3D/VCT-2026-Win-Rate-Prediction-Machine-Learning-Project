# Dataset Overview

This directory contains only the **6 CSV files** required by the modeling pipeline (~5.5 MB total), extracted from public Valorant Champions Tour (VCT) tournament archives derived from [VLR.gg](https://www.vlr.gg/) and originally structured after Ryan Luong's [*Valorant Champion Tour Data* on Kaggle](https://www.kaggle.com/datasets/ryanluong1/valorant-champion-tour-2021-2023-data).

Keeping only the 6 actively used CSV files avoids bloating the repository with unused raw match telemetry (which exceeds 115 MB across 73 files).

## Files Included

| Path | Season | Role |
|---|---|---|
| `vct_2024/players_stats/players_stats.csv` | VCT 2024 | Training data (player Rating 2.0) |
| `vct_2024/matches/scores.csv` | VCT 2024 | Training data (match outcomes) |
| `vct_2025/players_stats/players_stats.csv` | VCT 2025 | Training data (player Rating 2.0) |
| `vct_2025/matches/scores.csv` | VCT 2025 | Training data (match outcomes) |
| `vct_2026/players_stats/players_stats.csv` | VCT 2026 | Unseen temporal validation (player Rating 2.0) |
| `vct_2026/matches/scores.csv` | VCT 2026 | Unseen temporal validation (match outcomes) |

## Key Columns Used

### `players_stats.csv`
- `Tournament`, `Stage`, `Match Type`: Join keys connecting player stats to match outcomes.
- `Player`: Player handle.
- `Teams`: Team name for the player during the match.
- `Rating`: VLR.gg **Rating 2.0** composite performance score.

### `scores.csv`
- `Tournament`, `Stage`, `Match Type`: Join keys matching `players_stats.csv`.
- `Team A`, `Team B`: Competing teams.
- `Team A Score`, `Team B Score`: Final map scores used to reconstruct `Winner Team`.

## Attribution

All tournament statistics originate from VLR.gg and the Kaggle VCT dataset community. Please review the source dataset license on Kaggle before redistributing derived datasets commercially.
