from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression


APPS = ["Coffee", "Movies", "Kanban"]
DIMS = ["Mental", "Physical", "Temporal", "Performance", "Effort", "Frustration"]


def load_and_prepare_nasa(csv_path: Path) -> pd.DataFrame:
    """Load LimeSurvey CSV and return NASA overall mean per app."""
    df = pd.read_csv(csv_path)

    # 1) Find numeric columns (IDs + NASA + price + tasks)
    numeric_cols = df.select_dtypes(include="number").columns.tolist()

    # Based on your known layout from earlier analysis:
    coffee_price_col = numeric_cols[3]
    coffee_nasa_cols = numeric_cols[4:10]   # 6 dims
    movies_nasa_cols = numeric_cols[10:16]  # 6 dims
    kanban_tasks_col = numeric_cols[16]
    kanban_nasa_cols = numeric_cols[17:23]  # 6 dims

    # 2) Rename long NASA columns to short names
    rename_map = {
        coffee_price_col: "Coffee_TotalPrice",
        kanban_tasks_col: "Kanban_TestedTasksCount",
    }
    rename_map.update({
        old: f"Coffee_{dim}"
        for old, dim in zip(coffee_nasa_cols, DIMS)
    })
    rename_map.update({
        old: f"Movies_{dim}"
        for old, dim in zip(movies_nasa_cols, DIMS)
    })
    rename_map.update({
        old: f"Kanban_{dim}"
        for old, dim in zip(kanban_nasa_cols, DIMS)
    })

    df = df.rename(columns=rename_map)

    # 3) Compute per each participant overall NASA for each app
    for app in APPS:
        nasa_cols = [f"{app}_{d}" for d in DIMS]
        df[f"{app}_NASA_mean"] = df[nasa_cols].mean(axis=1)

    # 4) Aggregate to per each app mean NASA score
    rows = []
    for app in APPS:
        overall_mean = df[f"{app}_NASA_mean"].mean()
        rows.append({"app_name": app, "NASA_overall": overall_mean})

    nasa_agg = pd.DataFrame(rows)

    # 5) Map to app_id used in technical metrics (adjust if needed)
    app_id_map = {
        "Coffee": "coffee_app",
        "Movies": "movies_app",
        "Kanban": "kanban_app",
    }
    nasa_agg["app_id"] = nasa_agg["app_name"].map(app_id_map)

    return nasa_agg


def load_complexity_indices(csv_path: Path) -> pd.DataFrame:
    """Load technical metrics per app (SUCI, IFCI, TRCI, ADI, WCS)."""
    comp = pd.read_csv(csv_path)

    
    cols = ["app_id", "suci", "ifci", "trci", "adi", "wcs"]
    missing = [c for c in cols if c not in comp.columns]
    if missing:
        raise ValueError(f"Missing columns in complexity_indices.csv: {missing}")

    return comp[cols]


def fit_regression(df_model: pd.DataFrame) -> LinearRegression:
    """Fit linear regression NASA_overall ~ SUCI + IFCI + TRCI + ADI."""
    X = df_model[["suci", "ifci", "trci", "adi"]]
    y = df_model["NASA_overall"]

    model = LinearRegression()
    model.fit(X, y)

    df_model["NASA_pred"] = model.predict(X)

    print("=== Regression model ===")
    print("Intercept:", model.intercept_)
    print("Coefficients (suci, ifci, trci, adi):", model.coef_)

    # R^2 on this tiny sample (just descriptive)
    r2 = model.score(X, y)
    print("R^2:", r2)

    return model


def plot_actual_vs_predicted(df_model: pd.DataFrame, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.figure()
    plt.scatter(df_model["NASA_overall"], df_model["NASA_pred"])

    # 45 degree reference line
    min_val = min(df_model["NASA_overall"].min(), df_model["NASA_pred"].min())
    max_val = max(df_model["NASA_overall"].max(), df_model["NASA_pred"].max())
    plt.plot([min_val, max_val], [min_val, max_val])

    for _, row in df_model.iterrows():
        plt.annotate(row["app_name"], (row["NASA_overall"], row["NASA_pred"]))

    plt.xlabel("Actual NASA overall (mean)")
    plt.ylabel("Predicted NASA overall")
    plt.title("Regression calibration – actual vs. predicted NASA")
    plt.tight_layout()
    plt.savefig(out_dir / "reg_actual_vs_pred.png")
    plt.close()


def plot_nasa_vs_wcs(df_model: pd.DataFrame, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.figure()
    plt.scatter(df_model["wcs"], df_model["NASA_overall"])

    for _, row in df_model.iterrows():
        plt.annotate(row["app_name"], (row["wcs"], row["NASA_overall"]))

    plt.xlabel("WCS (raw technical composite)")
    plt.ylabel("NASA overall (mean)")
    plt.title("NASA perceived workload vs. WCS technical score")
    plt.tight_layout()
    plt.savefig(out_dir / "reg_nasa_vs_wcs.png")
    plt.close()


def main():
    base_dir = Path(__file__).parent
    survey_csv = base_dir / "results-survey841958.csv"
    comp_csv = base_dir / "complexity_indices.csv"

    # 1) Load and prepare target (NASA from user study)
    nasa_agg = load_and_prepare_nasa(survey_csv)
    print("NASA per app:")
    print(nasa_agg)

    # 2) Load and prepare predictors (technical metrics)
    comp_df = load_complexity_indices(comp_csv)
    print("\nTechnical metrics:")
    print(comp_df)

    # 3) Merge on app_id
    df_model = nasa_agg.merge(comp_df, on="app_id", how="inner")
    print("\nMerged modelling dataset:")
    print(df_model)

    # 4) Fit regression model
    model = fit_regression(df_model)

    # 5) Visualisations
    fig_dir = base_dir / "figures_regression"
    plot_actual_vs_predicted(df_model, fig_dir)
    plot_nasa_vs_wcs(df_model, fig_dir)

    print("\nFigures written to:", fig_dir)


if __name__ == "__main__":
    main()
