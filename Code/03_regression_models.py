"""
Step 4: Direction 1 analyses.

Analysis 1: regression progression PM2.5 ~ AOD -> + RH -> + Temperature,
following Gupta et al. 2020 / Gogikar et al. 2020.

Analysis 2: season-stratified version of the final regression (dry Nov-Apr
vs wet May-Oct, per Rana et al. 2016's operational split), following the
season-stratified-regression approach in Zheng et al. 2017 -- tests whether
the AOD-PM2.5(+met) relationship itself differs by season.

OLS is done with numpy (normal equations) and p-values via scipy.stats.t.

Run: python 03_regression_models.py
"""
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import FuncFormatter
from pathlib import Path
from qaqc_utils import dry_wet_season

OUT_DIR = Path(__file__).resolve().parent / "outputs"
DATA_PATH = OUT_DIR / "analysis_dataset_complete_cases.csv"

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "figure.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.25,
})


def ols(df, y_col, x_cols):
    d = df.dropna(subset=[y_col] + x_cols)
    n = len(d)
    X = np.column_stack([np.ones(n)] + [d[c].values for c in x_cols])
    y = d[y_col].values
    k = X.shape[1]

    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    y_hat = X @ beta
    resid = y - y_hat

    rss = np.sum(resid**2)
    tss = np.sum((y - y.mean())**2)
    r2 = 1 - rss / tss

    dof = n - k
    sigma2 = rss / dof
    xtx_inv = np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(sigma2 * xtx_inv))
    t_stat = beta / se
    p_val = 2 * (1 - stats.t.cdf(np.abs(t_stat), dof))

    names = ["intercept"] + x_cols
    coef_table = pd.DataFrame({
        "term": names, "coef": beta, "se": se, "t": t_stat, "p": p_val,
    })
    return dict(n=n, r2=r2, adj_r2=1 - (1 - r2) * (n - 1) / dof,
                coef_table=coef_table, y=y, y_hat=y_hat, rmse=np.sqrt(rss / n))


def annotated_scatter(ax, res, title):
    """Density-colored predicted-vs-observed scatter with 1:1 line, fitted
    trend line, and an on-plot stats box -- the "universal validation figure"
    style used across nearly every Direction 1 paper (Huang, Hu, Mhawish,
    Gupta, Gogikar, etc.).

    Each axis is scaled to its own variable's range rather than forcing a
    common observed/predicted scale: because these models compress the
    predicted range relative to the observed range, a forced common scale
    squashes the whole point cloud into a thin strip and wastes the panel.
    """
    y, y_hat = res["y"], res["y_hat"]
    hb = ax.hexbin(y, y_hat, gridsize=35, cmap="viridis", mincnt=1)

    x_pad = (y.max() - y.min()) * 0.03
    y_pad = (y_hat.max() - y_hat.min()) * 0.06
    xlim = [max(0, y.min() - x_pad), y.max() + x_pad]
    ylim = [max(0, y_hat.min() - y_pad), y_hat.max() + y_pad]

    line_span = np.array([min(xlim[0], ylim[0]), max(xlim[1], ylim[1])])
    ax.plot(line_span, line_span, "--", color="dimgray", linewidth=1.3, label="1:1 line")

    slope, intercept = np.polyfit(y, y_hat, 1)
    ax.plot(line_span, slope * line_span + intercept, "-", color="firebrick",
            linewidth=1.6, label="Fitted trend")

    ax.set_xlim(xlim); ax.set_ylim(ylim)
    ax.set_xlabel("Observed PM2.5 (µg/m³)")
    ax.set_ylabel("Predicted PM2.5 (µg/m³)")
    ax.set_title(title, fontweight="bold", pad=8)

    stats_text = (f"y = {slope:.2f}x + {intercept:.1f}\n"
                  f"R² = {res['r2']:.3f}\n"
                  f"RMSE = {res['rmse']:.1f} µg/m³\n"
                  f"n = {res['n']:,}")
    ax.text(0.04, 0.96, stats_text, transform=ax.transAxes, va="top", ha="left",
            fontsize=9.5, bbox=dict(boxstyle="round", facecolor="white", alpha=0.9, edgecolor="gray"))
    ax.legend(loc="lower right", fontsize=9, framealpha=0.9)
    return hb


def add_count_colorbar(fig, axes, hbs, label="Number of station-days"):
    """One colour scale shared by both panels, labelled in actual counts.

    The colour mapping stays log-spaced because hexagon counts span roughly
    1 to several hundred -- on a linear ramp almost every hexagon collapses
    into the darkest colour and the density structure disappears. Only the
    tick labels change: plain observation counts instead of log10 values.

    Both panels are put on the same norm before the colourbar is drawn, so
    the single shared bar actually describes both of them.
    """
    vmax = max(float(hb.get_array().max()) for hb in hbs)
    norm = LogNorm(vmin=1, vmax=vmax)
    for hb in hbs:
        hb.set_norm(norm)

    cbar = fig.colorbar(hbs[-1], ax=axes, shrink=0.85, pad=0.02)
    ticks = [t for t in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000) if t <= vmax]
    cbar.set_ticks(ticks)
    cbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    cbar.ax.minorticks_off()
    cbar.set_label(label)
    return cbar


def analysis1_regression_progression(df):
    steps = [
        ("Model 1: PM2.5 ~ AOD", ["aod"]),
        ("Model 2a: + RH", ["aod", "rh_mean"]),
        ("Model 2b: + RH + Temperature (final)", ["aod", "rh_mean", "temp_mean"]),
    ]
    # Wind speed was tested and dropped: it added only R2 0.304->0.325,
    # was not statistically significant (p=0.12), and cost ~1000 rows of
    # sample size to missing wind-speed data.

    results = []
    fitted = {}
    for label, x_cols in steps:
        res = ols(df, "pm25_mean", x_cols)
        fitted[label] = res
        print(f"\n=== {label} ===")
        print(f"n = {res['n']}, R2 = {res['r2']:.4f}, adj-R2 = {res['adj_r2']:.4f}, RMSE = {res['rmse']:.2f} ug/m3")
        print(res["coef_table"].to_string(index=False))
        results.append(dict(model=label, n=res["n"], r2=res["r2"], adj_r2=res["adj_r2"], rmse=res["rmse"]))

    pd.DataFrame(results).to_csv(OUT_DIR / "regression_progression_summary.csv", index=False)

    panel_labels = ["Model 1: PM2.5 ~ AOD", "Model 2b: + RH + Temperature (final)"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0))
    hbs = [annotated_scatter(ax, fitted[label], label)
           for ax, label in zip(axes, panel_labels)]
    add_count_colorbar(fig, axes, hbs)
    fig.suptitle("AOD-only vs. AOD+meteorology regression", fontweight="bold", fontsize=13, y=0.99)
    fig.savefig(OUT_DIR / "fig_predicted_vs_observed.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved figure: {OUT_DIR / 'fig_predicted_vs_observed.png'}")

    # Okabe-Ito colour-blind-safe colours, black axes, no grid
    r2_vals = [fitted[label]["r2"] for label, _ in steps]
    with plt.rc_context({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "font.size": 9, "axes.labelsize": 9, "axes.linewidth": 0.8, "axes.grid": False,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig2, ax2 = plt.subplots(figsize=(4.5, 3.2))
        ax2.bar(["AOD", "AOD + RH", "AOD + RH +\ntemperature"], r2_vals,
                color=["#0072B2", "#E69F00", "#009E73"], width=0.55)
        for i, v in enumerate(r2_vals):
            ax2.text(i, v + 0.006, f"{v:.3f}", ha="center")
        ax2.set_xlabel("Predictors of daily PM$_{2.5}$")
        ax2.set_ylabel("Coefficient of determination, R²")
        ax2.set_ylim(0, 0.35)
        fig2.tight_layout()
        fig2.savefig(OUT_DIR / "fig_r2_progression.png", dpi=300)
        plt.close(fig2)
    print(f"Saved figure: {OUT_DIR / 'fig_r2_progression.png'}")


def analysis2_seasonal_stratified(df):
    """Direction 1, Analysis 2: does the AOD+met -> PM2.5 relationship
    differ between the dry and wet season? (Rana et al. 2016 season split;
    Zheng et al. 2017 season-stratified-regression precedent.)"""
    d = df.copy()
    d["season"] = pd.to_datetime(d["date"]).dt.month.map(dry_wet_season)
    x_cols = ["aod", "rh_mean", "temp_mean"]

    print("\n" + "=" * 60)
    print("Direction 1, Analysis 2: season-stratified regression")
    print("=" * 60)
    counts = d.dropna(subset=["pm25_mean"] + x_cols).groupby("season").size()
    print(f"\nComplete-case counts by season:\n{counts.to_string()}")

    results = []
    fitted = {}
    for season in ["Dry (Nov-Apr)", "Wet (May-Oct)"]:
        sub = d.loc[d["season"] == season]
        res = ols(sub, "pm25_mean", x_cols)
        fitted[season] = res
        print(f"\n--- {season} ---")
        print(f"n = {res['n']}, R2 = {res['r2']:.4f}, RMSE = {res['rmse']:.2f} ug/m3")
        print(res["coef_table"].to_string(index=False))
        row = dict(season=season, n=res["n"], r2=res["r2"], rmse=res["rmse"])
        for _, r in res["coef_table"].iterrows():
            row[f"coef_{r['term']}"] = r["coef"]
        results.append(row)

    pd.DataFrame(results).to_csv(OUT_DIR / "direction1_seasonal_regression_summary.csv", index=False)

    season_order = ["Dry (Nov-Apr)", "Wet (May-Oct)"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0))
    hbs = [annotated_scatter(ax, fitted[season], season)
           for ax, season in zip(axes, season_order)]
    add_count_colorbar(fig, axes, hbs)
    fig.suptitle("AOD+meteorology model by season", fontweight="bold", fontsize=13, y=0.99)
    fig.savefig(OUT_DIR / "fig_seasonal_regression.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved figure: {OUT_DIR / 'fig_seasonal_regression.png'}")
    print(f"Saved table: {OUT_DIR / 'direction1_seasonal_regression_summary.csv'}")


def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    analysis1_regression_progression(df)
    analysis2_seasonal_stratified(df)


if __name__ == "__main__":
    main()
