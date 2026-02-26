from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


APPS = ["Coffee", "Movies", "Kanban"]
DIMS = ["Mental", "Physical", "Temporal",
        "Performance", "Effort", "Frustration"]


def load_and_rename(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    # All numeric columns (IDs, NASA scores, price, task count, etc.)
    numeric_cols = df.select_dtypes(include="number").columns.tolist()

    # Based on  LimeSurvey export layout:
    coffee_price_col = numeric_cols[3]
    coffee_nasa_cols = numeric_cols[4:10]      
    movies_nasa_cols = numeric_cols[10:16]     
    kanban_tasks_col = numeric_cols[16]
    kanban_nasa_cols = numeric_cols[17:23]   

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
    return df


def compute_summaries(df: pd.DataFrame):
    summary_tables = {}

    for app in APPS:
        cols = [f"{app}_{d}" for d in DIMS]
        if app == "Coffee":
            cols = ["Coffee_TotalPrice"] + cols
        if app == "Kanban":
            cols = ["Kanban_TestedTasksCount"] + cols

        sub = df[cols]
        summary = pd.DataFrame({
            "Mean": sub.mean(),
            "Median": sub.median(),
            "Std": sub.std(),
            "Min": sub.min(),
            "Max": sub.max(),
        }).round(2)
        summary_tables[app] = summary

    # Overall NASA mean and sum for each web application 
    for app in APPS:
        nasa_cols = [f"{app}_{d}" for d in DIMS]
        df[f"{app}_NASA_mean"] = df[nasa_cols].mean(axis=1)
        df[f"{app}_NASA_sum"] = df[nasa_cols].sum(axis=1)

    overall_summary = df[
        [f"{a}_NASA_mean" for a in APPS] +
        [f"{a}_NASA_sum" for a in APPS]
    ].describe().round(2)

    # Cross app mean per dimension
    mean_cross = pd.DataFrame(
        {
            app: [df[f"{app}_{d}"].mean() for d in DIMS]
            for app in APPS
        },
        index=DIMS,
    ).round(2)

    return summary_tables, overall_summary, mean_cross


def save_tables(summary_tables, overall_summary, mean_cross, out_dir: Path):
    out_dir.mkdir(exist_ok=True)

    summary_tables["Coffee"].to_csv(out_dir / "coffee_summary.csv")
    summary_tables["Movies"].to_csv(out_dir / "movies_summary.csv")
    summary_tables["Kanban"].to_csv(out_dir / "kanban_summary.csv")

    overall_summary.to_csv(out_dir / "overall_nasa_summary.csv")
    mean_cross.to_csv(out_dir / "nasa_cross_apps.csv")


def save_charts(df: pd.DataFrame, fig_dir: Path):
    fig_dir.mkdir(exist_ok=True)

    # Overall NASA means per app
    overall_means = [df[f"{app}_NASA_mean"].mean() for app in APPS]

    plt.figure()
    plt.bar(APPS, overall_means)
    plt.ylabel("NASA-TLX overall mean (0–100)")
    plt.title("Overall perceived workload per application")
    plt.tight_layout()
    plt.savefig(fig_dir / "overall_nasa_mean.png")
    plt.close()

    # Per app NASA dimensions
    for app in APPS:
        means = [df[f"{app}_{d}"].mean() for d in DIMS]

        plt.figure()
        plt.bar(DIMS, means)
        plt.ylabel("Mean score (0–100)")
        plt.title(f"{app} app – NASA-TLX dimensions")
        plt.xticks(rotation=30)
        plt.tight_layout()
        plt.savefig(fig_dir / f"{app.lower()}_nasa_dimensions.png")
        plt.close()


def main():
    base_dir = Path(__file__).parent
    csv_path = base_dir / "results-survey841958.csv"
    out_dir = base_dir / "output"
    fig_dir = base_dir / "figures"

    df = load_and_rename(csv_path)
    summary_tables, overall_summary, mean_cross = compute_summaries(df)
    save_tables(summary_tables, overall_summary, mean_cross, out_dir)
    save_charts(df, fig_dir)

    print("Done.")
    print("Tables saved in:", out_dir)
    print("Figures saved in:", fig_dir)


if __name__ == "__main__":
    main()
