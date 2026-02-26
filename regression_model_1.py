from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

APPS = ["Coffee", "Movies", "Kanban"]
DIMS = ["Mental", "Physical", "Temporal", "Performance", "Effort", "Frustration"]


def load_nasa_overall(csv_path: Path) -> pd.DataFrame:
    
    df = pd.read_csv(csv_path)

    # 1) Identify numeric columns (IDs + NASA + price + task counts)
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    # print(numeric_cols) 

   
    coffee_price_col = numeric_cols[3]
    coffee_nasa_cols = numeric_cols[4:10]   # 6 dims
    movies_nasa_cols = numeric_cols[10:16]  # 6 dims
    kanban_tasks_col = numeric_cols[16]
    kanban_nasa_cols = numeric_cols[17:23]  # 6 dims

    # 2) Rename to short names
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

    # 3) Per-participant NASA mean for each app
    for app in APPS:
        nasa_cols = [f"{app}_{d}" for d in DIMS]
        df[f"{app}_NASA_mean"] = df[nasa_cols].mean(axis=1)

    # 4) Aggregate to one row per app (mean across participants)
    rows = []
    for app in APPS:
        overall_mean = df[f"{app}_NASA_mean"].mean()
        rows.append({"app_name": app, "NASA_overall": overall_mean})

    nasa_agg = pd.DataFrame(rows)

    # 5) Map to the app_id used in complexity_indices.csv
    app_id_map = {
        "Coffee": "coffee_app",
        "Movies": "movies_app",
        "Kanban": "kanban_app",
    }
    nasa_agg["app_id"] = nasa_agg["app_name"].map(app_id_map)

    return nasa_agg
