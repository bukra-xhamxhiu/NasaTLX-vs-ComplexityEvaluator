"""
Statistical significance tests for NASA-TLX user study.

Tests performed:
1. Normality check (Shapiro-Wilk) for each app
2. Repeated-measures: Friedman test (non parametric) across 3 apps
3. Pairwise: Wilcoxon signed rank tests with Bonferroni correction
4. Effect sizes: Cohen's d for each pair
5. Per-dimension pairwise tests
6. Correlation: Spearman between complexity (WCS) and NASA means
"""

from pathlib import Path
import pandas as pd
import numpy as np
from scipy import stats


APPS = ["Coffee", "Movies", "Kanban"]
DIMS = ["Mental", "Physical", "Temporal", "Performance", "Effort", "Frustration"]


def load_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    numeric_cols = df.select_dtypes(include="number").columns.tolist()

    coffee_nasa_cols = numeric_cols[4:10]
    movies_nasa_cols = numeric_cols[10:16]
    kanban_nasa_cols = numeric_cols[17:23]

    rename_map = {}
    rename_map.update({old: f"Coffee_{dim}" for old, dim in zip(coffee_nasa_cols, DIMS)})
    rename_map.update({old: f"Movies_{dim}" for old, dim in zip(movies_nasa_cols, DIMS)})
    rename_map.update({old: f"Kanban_{dim}" for old, dim in zip(kanban_nasa_cols, DIMS)})
    df = df.rename(columns=rename_map)

    for app in APPS:
        nasa_cols = [f"{app}_{d}" for d in DIMS]
        df[f"{app}_NASA_mean"] = df[nasa_cols].mean(axis=1)

    return df


def cohens_d(x, y):
    nx, ny = len(x), len(y)
    diff = np.mean(x) - np.mean(y)
    pooled_std = np.sqrt(((nx - 1) * np.std(x, ddof=1)**2 + (ny - 1) * np.std(y, ddof=1)**2) / (nx + ny - 2))
    if pooled_std == 0:
        return 0.0
    return diff / pooled_std


def interpret_d(d):
    d = abs(d)
    if d < 0.2:
        return "negligible"
    elif d < 0.5:
        return "small"
    elif d < 0.8:
        return "medium"
    else:
        return "large"


def sig_stars(p):
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    else:
        return "ns"


def main():
    base_dir = Path(__file__).parent
    csv_path = base_dir / "results-survey841958.csv"
    out_dir = base_dir / "output"
    out_dir.mkdir(exist_ok=True)

    df = load_data(csv_path)
    results = []

    coffee = df["Coffee_NASA_mean"].dropna()
    movies = df["Movies_NASA_mean"].dropna()
    kanban = df["Kanban_NASA_mean"].dropna()

    n = len(coffee)

    # ── 1. Descriptive stats ──
    print("=" * 70)
    print("1. DESCRIPTIVE STATISTICS (NASA-TLX overall mean, 0-100)")
    print("=" * 70)
    for name, data in [("Coffee", coffee), ("Movies", movies), ("Kanban", kanban)]:
        print(f"  {name:8s}: M={data.mean():.2f}, SD={data.std():.2f}, "
              f"Mdn={data.median():.2f}, n={len(data)}")

    # ── 2. Normality tests (Shapiro-Wilk) ──
    print("\n" + "=" * 70)
    print("2. NORMALITY TESTS (Shapiro-Wilk)")
    print("=" * 70)
    normality_ok = True
    for name, data in [("Coffee", coffee), ("Movies", movies), ("Kanban", kanban)]:
        stat_sw, p_sw = stats.shapiro(data)
        is_normal = "YES" if p_sw > 0.05 else "NO"
        if p_sw <= 0.05:
            normality_ok = False
        print(f"  {name:8s}: W={stat_sw:.4f}, p={p_sw:.4f}  -> Normal? {is_normal}")

    if not normality_ok:
        print("\n  >> At least one distribution is non-normal.")
        print("     Using non-parametric tests (Friedman + Wilcoxon).")
    else:
        print("\n  >> All distributions are normal.")
        print("     Non-parametric tests are still reported for robustness.")

    # ── 3. Omnibus test: Friedman ──
    print("\n" + "=" * 70)
    print("3. OMNIBUS TEST: Friedman (repeated measures, non-parametric)")
    print("=" * 70)
    # Align indices
    aligned = pd.DataFrame({"Coffee": coffee, "Movies": movies, "Kanban": kanban}).dropna()
    stat_f, p_f = stats.friedmanchisquare(
        aligned["Coffee"], aligned["Movies"], aligned["Kanban"]
    )
    n_aligned = len(aligned)
    # Kendall's W as effect size for Friedman
    k = 3  # number of groups
    kendall_w = stat_f / (n_aligned * (k - 1))
    print(f"  chi2({k-1}) = {stat_f:.4f}, p = {p_f:.2e}, n = {n_aligned}")
    print(f"  Kendall's W = {kendall_w:.4f}")
    print(f"  Significance: {sig_stars(p_f)}")

    results.append({
        "Test": "Friedman (omnibus)",
        "Comparison": "Coffee vs Movies vs Kanban",
        "Statistic": f"chi2={stat_f:.4f}",
        "p-value": f"{p_f:.2e}",
        "p (Bonferroni)": "-",
        "Effect Size": f"W={kendall_w:.4f}",
        "Interpretation": sig_stars(p_f),
    })

    # ── 4. Pairwise: Wilcoxon signe rank with Bonferroni 
    print("\n" + "=" * 70)
    print("4. PAIRWISE TESTS: Wilcoxon signed-rank (Bonferroni corrected)")
    print("=" * 70)
    pairs = [("Coffee", "Movies"), ("Coffee", "Kanban"), ("Movies", "Kanban")]
    n_comparisons = len(pairs)

    for a_name, b_name in pairs:
        a = aligned[a_name]
        b = aligned[b_name]
        stat_w, p_w = stats.wilcoxon(a, b)
        p_bonf = min(p_w * n_comparisons, 1.0)
        d = cohens_d(a.values, b.values)
        interp = interpret_d(d)

        print(f"\n  {a_name} vs {b_name}:")
        print(f"    M_diff = {a.mean() - b.mean():.2f}")
        print(f"    Wilcoxon W = {stat_w:.1f}, p = {p_w:.2e}, p_bonf = {p_bonf:.2e}")
        print(f"    Cohen's d = {d:.3f} ({interp})")
        print(f"    Significance (Bonferroni): {sig_stars(p_bonf)}")

        results.append({
            "Test": "Wilcoxon signed-rank",
            "Comparison": f"{a_name} vs {b_name}",
            "Statistic": f"W={stat_w:.1f}",
            "p-value": f"{p_w:.2e}",
            "p (Bonferroni)": f"{p_bonf:.2e}",
            "Effect Size": f"d={d:.3f} ({interp})",
            "Interpretation": sig_stars(p_bonf),
        })

    # ── 5. Per dimension pairwise tests 
    print("\n" + "=" * 70)
    print("5. PER-DIMENSION PAIRWISE TESTS (Wilcoxon, Bonferroni)")
    print("=" * 70)
    dim_results = []

    for dim in DIMS:
        print(f"\n  --- {dim} ---")
        for a_name, b_name in pairs:
            a = df[f"{a_name}_{dim}"].dropna()
            b = df[f"{b_name}_{dim}"].dropna()
            min_len = min(len(a), len(b))
            a = a.iloc[:min_len]
            b = b.iloc[:min_len]

            stat_w, p_w = stats.wilcoxon(a, b)
            p_bonf = min(p_w * n_comparisons, 1.0)
            d = cohens_d(a.values, b.values)

            print(f"    {a_name} vs {b_name}: W={stat_w:.1f}, "
                  f"p_bonf={p_bonf:.2e}, d={d:.3f} ({interpret_d(d)}) {sig_stars(p_bonf)}")

            dim_results.append({
                "Dimension": dim,
                "Comparison": f"{a_name} vs {b_name}",
                "Statistic": f"W={stat_w:.1f}",
                "p-value": f"{p_w:.2e}",
                "p (Bonferroni)": f"{p_bonf:.2e}",
                "Cohen's d": f"{d:.3f}",
                "Effect": interpret_d(d),
                "Sig": sig_stars(p_bonf),
            })

    # ── 6. Correlation: WCS vs NASA  
    print("\n" + "=" * 70)
    print("6. CORRELATION: WCS (technical complexity) vs NASA (perceived workload)")
    print("=" * 70)

    comp_path = base_dir / "complexity_indices.csv"
    comp = pd.read_csv(comp_path)

    wcs_values = []
    nasa_values = []
    app_id_map = {"Coffee": "coffee_app", "Movies": "movies_app", "Kanban": "kanban_app"}
    for app in APPS:
        wcs_val = comp.loc[comp["app_id"] == app_id_map[app], "wcs"].values[0]
        nasa_val = df[f"{app}_NASA_mean"].mean()
        wcs_values.append(wcs_val)
        nasa_values.append(nasa_val)
        print(f"  {app:8s}: WCS={wcs_val:.3f}, NASA_mean={nasa_val:.2f}")

    r_spearman, p_spearman = stats.spearmanr(wcs_values, nasa_values)
    r_pearson, p_pearson = stats.pearsonr(wcs_values, nasa_values)
    print(f"\n  Spearman rho = {r_spearman:.4f}, p = {p_spearman:.4f}")
    print(f"  Pearson  r   = {r_pearson:.4f}, p = {p_pearson:.4f}")
    print(f"  NOTE: n=3, so correlation p-values have very low power.")

    results.append({
        "Test": "Spearman correlation",
        "Comparison": "WCS vs NASA_overall",
        "Statistic": f"rho={r_spearman:.4f}",
        "p-value": f"{p_spearman:.4f}",
        "p (Bonferroni)": "-",
        "Effect Size": f"rho={r_spearman:.4f}",
        "Interpretation": sig_stars(p_spearman),
    })

    # ── Save results ──
    df_results = pd.DataFrame(results)
    df_results.to_csv(out_dir / "significance_overall.csv", index=False)

    df_dim_results = pd.DataFrame(dim_results)
    df_dim_results.to_csv(out_dir / "significance_per_dimension.csv", index=False)

    print("\n" + "=" * 70)
    print("FILES SAVED")
    print("=" * 70)
    print(f"  {out_dir / 'significance_overall.csv'}")
    print(f"  {out_dir / 'significance_per_dimension.csv'}")
    print("\nDone.")


if __name__ == "__main__":
    main()
