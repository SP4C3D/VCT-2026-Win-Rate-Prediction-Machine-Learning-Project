# VCT 2026 Win Rate Prediction Machine Learning Project

*Valorant E-Sports Team Win Percentage Prediction Model Based on VLR.gg's Rating 2.0*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SP4C3D/VCT-2026-Win-Rate-Prediction-Machine-Learning-Project/blob/main/notebooks/vct_winrate_prediction.ipynb)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/Model-XGBoost%20Regressor-EB5424)
![Streamlit](https://img.shields.io/badge/Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

An academic machine learning study investigating whether a Valorant team's aggregated **VLR.gg Rating 2.0** can reliably predict its match win rate percentage across competitive seasons. Trained strictly on **VCT 2024–2025** data using an **XGBoost Regressor**, the model is evaluated with **out-of-time temporal validation** on completely unseen **VCT 2026** tournament data.

📄 **Full Paper:** [Valorant_Esports_Team_Win_Percentage_Prediction_Rating_2_0.pdf](paper/Valorant_Esports_Team_Win_Percentage_Prediction_Rating_2_0.pdf)

---

## Key Results

### Model Performance Summary

| Evaluation Stage | Dataset | Teams (`n`) | Pearson `r` | R² Score | MAE | MSE | RMSE |
|---|---|---:|---:|---:|---:|---:|---:|
| **Descriptive Correlation** | VCT 2024–2025 (`Matches >= 5`) | 51 | **0.8861** | - | - | - | - |
| **Random Holdout Split (20%)** | VCT 2024–2025 (40 train / 11 test) | 11 | - | **0.6850** | 8.11% | 106.49 | 10.32% |
| **Temporal Validation (Unseen)** | VCT 2026 (all competing teams) | 48 | - | **0.4859** | **13.69%** | 288.65 | 16.99% |

> **Example prediction:** A team with an average **Rating 2.0 of `1.15`** is predicted to achieve a **61.04%** win rate.

### Selected VCT 2026 Temporal Validation Predictions

Predictions generated strictly by the VCT 2024–2025 model on unseen VCT 2026 teams:

| Team | Records | Team Rating 2.0 | Actual Win Rate | Predicted Win Rate | Abs. Error |
|---|---:|---:|---:|---:|---:|
| Xi Lai Gaming | 70 | 1.002 | 45.71% | 45.57% | 0.14% |
| FULL SENSE | 51 | 0.955 | 41.18% | 40.64% | 0.54% |
| ENVY | 63 | 0.944 | 41.27% | 41.89% | 0.62% |
| 100 Thieves | 102 | 1.044 | 66.67% | 66.02% | 0.65% |
| DRX | 81 | 0.981 | 43.21% | 44.84% | 1.63% |
| T1 | 130 | 1.027 | 66.92% | 62.14% | 4.78% |
| G2 Esports | 162 | 1.053 | 66.05% | 61.04% | 5.01% |
| Paper Rex | 226 | 1.018 | 72.57% | 61.57% | 11.00% |
| Team Liquid | 157 | 0.996 | 67.52% | 50.61% | 16.91% |
| Nongshim RedForce | 84 | 1.079 | 100.00% | 61.04% | 38.96% |
| FunPlus Phoenix | 27 | 0.984 | 0.00% | 50.69% | 50.69% |

*The full 48-team table is available interactively inside the Streamlit app (`app.py`) and in Section 5 of the Jupyter notebook.*

---

## Visual Highlights

### Temporal Validation: Actual vs. Predicted Win Rate (Unseen VCT 2026)

![Temporal Validation: Actual vs. Predicted Win Rate on VCT 2026](assets/actual_vs_predicted_2026.png)

### Team Rating 2.0 vs. Win Rate Curve (VCT 2024–2025)

![Team Rating 2.0 vs. Win Rate XGBoost Curve](assets/rating_vs_winrate.png)

| Correlation Matrix | Team Rating Distribution |
|---|---|
| ![Correlation Heatmap](assets/correlation_heatmap.png) | ![Distribution of Team Rating 2.0](assets/team_rating_distribution.png) |

<details>
<summary><strong>View Full VCT 2024–2025 Team Win Rate Ranking (51 Teams)</strong></summary>

![Average Win Rate by Team](assets/team_winrate_ranking.png)

</details>

---

## Methodology

### 1. Feature: VLR.gg Rating 2.0
Rating 2.0 is a composite metric capturing round-by-round tactical and mechanical impact beyond simple K/D ratios. As documented in the paper, it is approximated by:

$$\text{VLR Rating} \approx 0.898\,\text{KPR} + 0.228\,\text{APR} - 0.434\,\text{DPR} + 0.0025\,\text{ADRa} + 0.434\,\text{SR} + 0.313\,\text{KAST} + 0.175$$

### 2. Data Preprocessing & Aggregation
Only the 6 CSV files actively used by the pipeline (~5.5 MB total) are stored in `data/` - see [data/README.md](data/README.md):
- **Training pool (VCT 2024–2025):** 22,539 merged player-match records across 370 qualified players and 51 qualified teams (`Matches >= 5`).
- **Temporal validation pool (VCT 2026):** 3,770 merged player-match records across 48 teams (no `Matches >= 5` threshold applied on validation, matching the paper).
- Match winners are reconstructed directly from `Team A Score` vs. `Team B Score` in `scores.csv`, then joined to `players_stats.csv` on `Tournament`, `Stage`, and `Match Type`.

### 3. Model Architecture
We use `XGBRegressor` from `xgboost` to capture the nonlinear relationship between Team Rating 2.0 and team win rate:
- `n_estimators = 100`
- `learning_rate = 0.1`
- `max_depth = 3`
- `random_state = 42`
- `test_size = 0.2` (for the internal 2024–2025 holdout check)

### 4. Why Temporal Validation Matters
Standard random `train_test_split` leaks cross-season meta context into the test set. By training strictly on **2024–2025** and testing chronologically on **2026**, this project evaluates how well individual-rating aggregation holds up under roster shuffles, agent balance patches, and tactical meta shifts.

---

## Try It Yourself

You can explore this project in **3 ways** - zero setup in the browser, an interactive web app, or locally in your IDE.

### Option 1: Google Colab (Zero Setup, 1-Click)

Click the badge below to open the notebook directly in Google Colab:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SP4C3D/VCT-2026-Win-Rate-Prediction-Machine-Learning-Project/blob/main/notebooks/vct_winrate_prediction.ipynb)

The notebook automatically detects whether it is running in Colab or a local IDE, fetches the repository data when needed (no manual `.zip` uploads), reproduces every chart and metric, and includes an interactive Rating 2.0 slider and roster helper at the end.

### Option 2: Interactive Web Demo (Streamlit)

Explore the model with an interactive UI featuring:
- **Team Rating Simulator:** Adjust a Rating 2.0 slider (or load any real VCT team preset) and see the predicted win rate on an interactive Plotly curve.
- **5-Player Roster Builder:** Combine 5 real VCT players or custom Rating 2.0 values to simulate a roster's expected win rate.
- **VCT 2026 Temporal Validation Explorer:** Inspect hover tooltips and filter all 48 unseen VCT 2026 teams.

Run it locally:

```bash
git clone https://github.com/SP4C3D/VCT-2026-Win-Rate-Prediction-Machine-Learning-Project.git
cd VCT-2026-Win-Rate-Prediction-Machine-Learning-Project
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

> **Tip - Share a free live URL:** Deploy this repo directly on [Streamlit Community Cloud](https://share.streamlit.io/) by selecting the repository, branch `main`, and main file path `app.py`.

### Option 3: Local IDE / CLI (VS Code, PyCharm, Terminal)

```bash
# 1. Clone the repository and install dependencies
git clone https://github.com/SP4C3D/VCT-2026-Win-Rate-Prediction-Machine-Learning-Project.git
cd VCT-2026-Win-Rate-Prediction-Machine-Learning-Project
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 2. Retrain model, save metrics.json, and regenerate all charts in assets/
python src/train.py

# 3. Run quick CLI predictions
python src/predict.py --rating 1.15
python src/predict.py --roster 1.25 1.12 1.05 0.98 0.95
python src/predict.py --team "100 Thieves"

# Or launch interactive terminal mode
python src/predict.py
```

You can also open [`notebooks/vct_winrate_prediction.ipynb`](notebooks/vct_winrate_prediction.ipynb) directly in **VS Code**, **PyCharm**, or **JupyterLab** - it automatically detects the local `data/` directory.

---

## Repository Structure

```text
VCT-2026-Win-Rate-Prediction-Machine-Learning-Project/
├── README.md                          # Project overview, results, and usage guide
├── LICENSE                            # MIT License
├── requirements.txt                   # Python dependencies
├── .gitignore                         # Ignores .venv/, caches, and raw .zip archives
├── app.py                             # Interactive Streamlit web demo
├── data/                              # Only the 6 CSV files used (~5.5 MB total)
│   ├── README.md
│   ├── vct_2024/
│   ├── vct_2025/
│   └── vct_2026/
├── src/
│   ├── __init__.py
│   ├── pipeline.py                    # Shared data prep, training, and inference utilities
│   ├── train.py                       # Reproduces training, metrics.json, and PNG charts
│   └── predict.py                     # CLI tool (--rating, --roster, --team, interactive)
├── models/
│   ├── xgb_vct_winrate.json           # Trained XGBoost Regressor model artifact
│   └── metrics.json                   # Verified evaluation metrics
├── assets/                            # Exported PNG charts embedded in this README
│   ├── actual_vs_predicted_2026.png
│   ├── rating_vs_winrate.png
│   ├── correlation_heatmap.png
│   ├── team_rating_distribution.png
│   └── team_winrate_ranking.png
├── notebooks/
│   └── vct_winrate_prediction.ipynb   # Executed dual-mode notebook (Colab + local IDE)
└── paper/
    └── Valorant_Esports_Team_Win_Percentage_Prediction_Rating_2_0.pdf
```

---

## Authors & Acknowledgment

**Authors** - Department of Informatics, Universitas Multimedia Nusantara (Tangerang, Banten, Indonesia):
- Felicia Aulia Suherman
- Sebastian Benaya
- Abthal Akbar
- Josiah Maximus Suryadi
- Dominikus Dylon

**Acknowledgments:**
- **Lecturer:** Pak Aditiyawan, S.Kom., M.Si. (Universitas Multimedia Nusantara) for guidance and academic feedback.
- **Data Sources:** [VLR.gg](https://www.vlr.gg/) for Rating 2.0 statistics and [Ryan Luong's Kaggle VCT Dataset](https://www.kaggle.com/datasets/ryanluong1/valorant-champion-tour-2021-2023-data) for the underlying tournament data schema.
- **Open-Source Ecosystem:** `xgboost`, `scikit-learn`, `pandas`, `matplotlib`, `seaborn`, `plotly`, and `streamlit`.

## Citation

If you reference this project or paper in academic work, please cite:

```bibtex
@misc{suherman2026vctrating2,
  title  = {Valorant E-Sports Team Win Percentage Prediction Model Based on VLR.gg's Rating 2.0},
  author = {Suherman, Felicia Aulia and Benaya, Sebastian and Akbar, Abthal and Suryadi, Josiah Maximus and Dylon, Dominikus},
  year   = {2026},
  school = {Department of Informatics, Universitas Multimedia Nusantara},
  url    = {https://github.com/SP4C3D/VCT-2026-Win-Rate-Prediction-Machine-Learning-Project}
}
```

## License

This project is released under the [MIT License](LICENSE)..
