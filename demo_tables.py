# demo_tables.py  (or paste into your main.py)
from pathlib import Path
import pandas as pd

# Map logical names -> exact column names from the LimeSurvey export
DEMOGRAPHIC_COLS = {
    "age": "How old are you?\xa0",
    "gender": "What is your gender?\xa0",
    "country": "In which country are you currently living?\xa0",
    "education": "What is your highest level of education?\xa0",
    "english_level": "Assess your English knowledge:",
    "field_of_study": "What is your field of study or profession?",
    "computer_skills": "How would you rate your computer skills?\xa0",
    "visit_frequency": "How often do you visit websites?\xa0 ",
}


def make_demographic_tables(df: pd.DataFrame, out_dir: Path):
    """
    For each demographic question:
      - compute value counts + percentage
      - save as CSV and LaTeX
    Returns a dict name -> DataFrame.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    total = len(df)
    tables = {}

    for key, col in DEMOGRAPHIC_COLS.items():
        if col not in df.columns:
            print(f"[WARN] Column not found in CSV: {col!r}")
            continue

        counts = df[col].value_counts(dropna=False).rename("Count")
        perc = (counts / total * 100).round(1).rename("Percent")

        table = pd.concat([counts, perc], axis=1)

        # Replace NaN index with label for LaTeX export
        table_for_tex = table.copy()
        table_for_tex.index = table_for_tex.index.fillna("No answer")

        # Save
        table.to_csv(out_dir / f"demo_{key}.csv")
        table_for_tex.to_latex(out_dir / f"demo_{key}.tex")

        tables[key] = table

    return tables


def main():
    base_dir = Path(__file__).parent
    csv_path = base_dir / "results-survey841958.csv"

    df = pd.read_csv(csv_path)

    demo_out_dir = base_dir / "output" / "demographics"
    demo_tables = make_demographic_tables(df, demo_out_dir)

    # Optional: print one example to console
    print("\nAge distribution:")
    print(demo_tables.get("age"))


if __name__ == "__main__":
    main()
