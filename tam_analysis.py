"""
Statistical analysis of the TAM questionnaire comparing three Linked Data browsers
(Virtuoso Faceted Browser, DBpediaBrowser and LODmilla).

Usage:
    python tam_analysis.py INPUT [-o statistics.csv] [--figures DIR]

INPUT is one of:
  - a CSV file with the columns id, ferramenta, tempo, Q1-Q18 (one row per participant);
  - an .xlsx workbook with one sheet per tool, or a text export where each sheet starts
    with a "## Sheet name: ..." line followed by its CSV content. Expected columns, in
    order: e-mail, name, tool, time (min), 18 Likert items (Q1-Q18), comment.
"""
import argparse
import io
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scikit_posthocs as sp
import statsmodels.api as sm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy import stats
from statsmodels.stats.oneway import anova_oneway
from statsmodels.stats.outliers_influence import variance_inflation_factor

TOOLS = ["Virtuoso Faceted Browser", "DBpediaBrowser", "LODmilla"]
ABBR = {"Virtuoso Faceted Browser": "VF", "DBpediaBrowser": "DB", "LODmilla": "LM"}
COLORS = {"Virtuoso Faceted Browser": "#eb6834", "DBpediaBrowser": "#2a78d6", "LODmilla": "#1baf7a"}
TICK_LABELS = ["Virtuoso\nFaceted Browser", "DBpedia\nBrowser", "LODmilla"]
SEED = 20260101  # jitter of the points in the box plots and bootstrap resampling
N_BOOT = 10000
CONSTRUCTS = {
    "PU": range(1, 6),
    "PEOU": range(6, 11),
    "BI": range(11, 15),
}
# Q15-Q18 (items on similar systems) are not a construct: Q15 and Q17 describe the
# participant, whereas Q16 and Q18 evaluate the tool just used. They are analyzed one by one.
VARIABLES = ["Time", "PU", "PEOU", "BI"]
ITEMS = [f"q{i}" for i in range(1, 19)]
AS_ITEMS = ["q15", "q16", "q17", "q18"]
CORRELATION_PAIRS = [
    ("PEOU", "PU"), ("PU", "BI"), ("PEOU", "BI"),
    ("Time", "PU"), ("Time", "PEOU"), ("Time", "BI"),
]


def item_columns(construct):
    return [f"q{i}" for i in CONSTRUCTS[construct]]


def tool_from_sheet(name):
    key = name.lower().replace(" ", "")
    if any(k in key for k in ("virtuoso", "faceted", "explorer")):
        return "Virtuoso Faceted Browser"
    if "browser" in key:
        return "DBpediaBrowser"
    if "lodmilla" in key:
        return "LODmilla"
    return None


def read_sheets(path):
    if path.lower().endswith((".xlsx", ".xlsm", ".xls")):
        return pd.read_excel(path, sheet_name=None)

    with open(path, encoding="utf-8") as f:
        parts = re.split(r"^## Sheet name: (.*)$", f.read(), flags=re.M)
    return {
        parts[i].strip(): pd.read_csv(io.StringIO(parts[i + 1].strip()))
        for i in range(1, len(parts), 2)
    }


def load_csv(path):
    raw = pd.read_csv(path)
    data = raw.rename(columns={"ferramenta": "tool", "tempo": "Time",
                               **{f"Q{i}": f"q{i}" for i in range(1, 19)}})
    data = data[["Time"] + ITEMS + ["tool"]].copy()
    data[["Time"] + ITEMS] = data[["Time"] + ITEMS].apply(pd.to_numeric)
    return data


def load_data(path):
    if path.lower().endswith(".csv"):
        return load_csv(path)
    sheets = {}
    for name, df in read_sheets(path).items():
        tool = tool_from_sheet(name)
        if tool:
            sheets[tool] = df
    if set(sheets) != set(TOOLS):
        raise ValueError(f"expected sheets for {TOOLS}, found {list(sheets)}")

    frames = []
    for tool in TOOLS:
        df = sheets[tool].iloc[:, 3:22].copy()
        df.columns = ["Time"] + ITEMS
        df["tool"] = tool
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)
    data[["Time"] + ITEMS] = data[["Time"] + ITEMS].apply(pd.to_numeric)
    return data


def check_data(data):
    counts = data["tool"].value_counts()
    if data.isna().any().any():
        raise ValueError("data has missing values")
    if not (counts == 30).all():
        raise ValueError(f"expected 30 responses per tool, got {counts.to_dict()}")
    if not data[ITEMS].isin(range(1, 6)).all().all():
        raise ValueError("Likert items outside the 1-5 range")
    if (data["Time"] <= 0).any():
        raise ValueError("non-positive completion time")


def cronbach_alpha(items):
    k = items.shape[1]
    return k / (k - 1) * (1 - items.var(ddof=1).sum() / items.sum(axis=1).var(ddof=1))


def zscore(s):
    return (s - s.mean()) / s.std(ddof=1)


def htmt(data, items_a, items_b):
    """Heterotrait-monotrait ratio of correlations (Henseler et al., 2015)."""
    corr = data[items_a + items_b].corr().abs()

    def mean_within(items):
        c = corr.loc[items, items].to_numpy()
        n = len(items)
        return (c.sum() - n) / (n * n - n)

    between = corr.loc[items_a, items_b].to_numpy().mean()
    return between / np.sqrt(mean_within(items_a) * mean_within(items_b))


def dunn_z(data, variable, a, b):
    """Dunn's z for groups a and b (positive when a has higher ranks), with tie correction."""
    ranks = data[variable].rank()
    n = data.groupby("tool").size()
    mean_rank = ranks.groupby(data["tool"]).mean()
    _, counts = np.unique(data[variable], return_counts=True)
    total = len(data)
    sigma2 = total * (total + 1) / 12 - (counts ** 3 - counts).sum() / (12 * (total - 1))
    return (mean_rank[a] - mean_rank[b]) / np.sqrt(sigma2 * (1 / n[a] + 1 / n[b]))


def tool_dummies(data):
    return pd.get_dummies(data["tool"])[TOOLS[1:]].astype(float)


def partial_spearman(data, a, b):
    """Spearman correlation between a and b controlling for the tool (ranks residualized on dummies)."""
    x = sm.add_constant(tool_dummies(data))
    res_a = sm.OLS(data[a].rank(), x).fit().resid
    res_b = sm.OLS(data[b].rank(), x).fit().resid
    r = np.corrcoef(res_a, res_b)[0, 1]
    df = len(data) - 2 - (len(TOOLS) - 1)
    t = r * np.sqrt(df / (1 - r ** 2))
    return r, 2 * stats.t.sf(abs(t), df)


def hodges_lehmann(x, y, rng):
    """Hodges-Lehmann shift (median of pairwise differences x - y) with a 95% bootstrap CI."""
    estimate = np.median(np.subtract.outer(x, y))
    boot = [np.median(np.subtract.outer(rng.choice(x, len(x)), rng.choice(y, len(y))))
            for _ in range(N_BOOT)]
    low, high = np.percentile(boot, [2.5, 97.5])
    return estimate, low, high


# Sensitivity analyses: Q5 is worded as an intention to use, Q2 mentions effort
PU_VARIANTS = {
    "PU without Q5": [f"q{i}" for i in (1, 2, 3, 4)],
    "PU without Q2 and Q5": [f"q{i}" for i in (1, 3, 4)],
}


def tam_regressions(pu, peou, bi):
    pu_model = sm.OLS(zscore(pu), sm.add_constant(zscore(peou).rename("PEOU"))).fit()
    predictors = sm.add_constant(pd.concat([zscore(pu).rename("PU"), zscore(peou).rename("PEOU")], axis=1))
    bi_model = sm.OLS(zscore(bi), predictors).fit()
    return {
        "PU~PEOU": {
            "beta_PEOU": pu_model.params["PEOU"],
            "p_PEOU": pu_model.pvalues["PEOU"],
            "R2": pu_model.rsquared,
        },
        "BI~PU+PEOU": {
            "beta_PU": bi_model.params["PU"],
            "p_PU": bi_model.pvalues["PU"],
            "beta_PEOU": bi_model.params["PEOU"],
            "p_PEOU": bi_model.pvalues["PEOU"],
            "R2": bi_model.rsquared,
            "VIF": variance_inflation_factor(predictors.to_numpy(), 1),
        },
    }


def analyze(data):
    for construct in CONSTRUCTS:
        data[construct] = data[item_columns(construct)].mean(axis=1)

    groups = {v: [data.loc[data["tool"] == t, v] for t in TOOLS] for v in VARIABLES}
    n, k = len(data), len(TOOLS)
    results = {}

    results["alpha"] = {c: cronbach_alpha(data[item_columns(c)]) for c in CONSTRUCTS}

    results["descriptive"] = {
        v: {
            t: {
                "median": g.median(),
                "q1": g.quantile(0.25),
                "q3": g.quantile(0.75),
                "mean": g.mean(),
                "sd": g.std(ddof=1),
            }
            for t, g in zip(TOOLS, groups[v])
        }
        for v in VARIABLES
    }

    results["assumptions"] = {
        v: {
            "shapiro_p": {t: stats.shapiro(g).pvalue for t, g in zip(TOOLS, groups[v])},
            "brown_forsythe_p": stats.levene(*groups[v], center="median").pvalue,
        }
        for v in VARIABLES
    }

    results["kruskal"] = {}
    for v in VARIABLES:
        h, p = stats.kruskal(*groups[v])
        # Epsilon-squared style effect size; negative values are truncated to zero
        eta2 = max(0.0, (h - k + 1) / (n - k))
        results["kruskal"][v] = {"H": h, "p": p, "eta2H": eta2}

    # Welch's ANOVA (does not assume equal variances) as a robustness check
    results["welch_anova"] = {}
    for v in VARIABLES:
        w = anova_oneway(data[v], data["tool"], use_var="unequal")
        results["welch_anova"][v] = {"F": w.statistic, "df1": w.df[0], "df2": w.df[1], "p": w.pvalue}

    pairs = [(TOOLS[0], TOOLS[1]), (TOOLS[0], TOOLS[2]), (TOOLS[1], TOOLS[2])]
    results["dunn_bonferroni"] = {}
    for v in ["Time", "PU", "PEOU"]:
        pvals = sp.posthoc_dunn(data, val_col=v, group_col="tool", p_adjust="bonferroni")
        results["dunn_bonferroni"][v] = {
            f"{ABBR[a]} x {ABBR[b]}": pvals.loc[a, b] for a, b in pairs
        }

    # Effect size per pair: r = |z| / sqrt(n), n = size of the two groups compared
    results["dunn_z_r"] = {}
    for v in ["Time", "PU", "PEOU"]:
        results["dunn_z_r"][v] = {}
        for a, b in pairs:
            z = dunn_z(data, v, a, b)
            n_pair = (data["tool"] == a).sum() + (data["tool"] == b).sum()
            results["dunn_z_r"][v][f"{ABBR[a]} x {ABBR[b]}"] = {"z": z, "r": abs(z) / np.sqrt(n_pair)}

    # BI did not differ: size of the differences the data cannot rule out
    rng = np.random.default_rng(SEED)
    results["bi_hodges_lehmann"] = {}
    for a, b in pairs:
        est, low, high = hodges_lehmann(data.loc[data["tool"] == a, "BI"].to_numpy(),
                                        data.loc[data["tool"] == b, "BI"].to_numpy(), rng)
        results["bi_hodges_lehmann"][f"{ABBR[a]} - {ABBR[b]}"] = {"HL": est, "ci_low": low, "ci_high": high}

    q15 = sp.posthoc_dunn(data, val_col="q15", group_col="tool", p_adjust="bonferroni")
    results["q15_dunn"] = {f"{ABBR[a]} x {ABBR[b]}": q15.loc[a, b] for a, b in pairs}

    results["as_items"] = {}
    for q in AS_ITEMS:
        by_tool = [data.loc[data["tool"] == t, q] for t in TOOLS]
        h, p = stats.kruskal(*by_tool)
        results["as_items"][q] = {
            **{f"{ABBR[t]}_median": g.median() for t, g in zip(TOOLS, by_tool)},
            **{f"{ABBR[t]}_mean": g.mean() for t, g in zip(TOOLS, by_tool)},
            "H": h,
            "p": p,
        }

    results["as_item_correlations"] = {}
    for q in AS_ITEMS:
        for c in ["PU", "PEOU", "BI"]:
            rho, p = stats.spearmanr(data[q], data[c])
            results["as_item_correlations"][f"{q}-{c}"] = {"rho": rho, "p": p}

    results["spearman"] = {}
    for a, b in CORRELATION_PAIRS:
        rho, p = stats.spearmanr(data[a], data[b])
        results["spearman"][f"{a}-{b}"] = {"rho": rho, "p": p}

    results["regression"] = tam_regressions(data["PU"], data["PEOU"], data["BI"])

    # Controlling for the tool: partial and within-group correlations, regressions with dummies
    results["spearman_by_tool"] = {}
    for a, b in CORRELATION_PAIRS:
        r, p = partial_spearman(data, a, b)
        entry = {"partial_rho": r, "partial_p": p}
        for t in TOOLS:
            sub = data[data["tool"] == t]
            rho, rho_p = stats.spearmanr(sub[a], sub[b])
            entry[f"{ABBR[t]}_rho"] = rho
            entry[f"{ABBR[t]}_p"] = rho_p
        results["spearman_by_tool"][f"{a}-{b}"] = entry

    dummies = tool_dummies(data)
    dummies.columns = [ABBR[t] for t in dummies.columns]
    x_pu = sm.add_constant(pd.concat([zscore(data["PEOU"]).rename("PEOU"), dummies], axis=1))
    x_bi = sm.add_constant(pd.concat([zscore(data["PU"]).rename("PU"), zscore(data["PEOU"]).rename("PEOU"),
                                      dummies], axis=1))
    pu_tool = sm.OLS(zscore(data["PU"]), x_pu).fit()
    bi_tool = sm.OLS(zscore(data["BI"]), x_bi).fit()
    results["regression_with_tool"] = {
        "PU~PEOU+tool": {**{f"b_{k}": pu_tool.params[k] for k in x_pu.columns[1:]},
                         **{f"p_{k}": pu_tool.pvalues[k] for k in x_pu.columns[1:]}, "R2": pu_tool.rsquared},
        "BI~PU+PEOU+tool": {**{f"b_{k}": bi_tool.params[k] for k in x_bi.columns[1:]},
                            **{f"p_{k}": bi_tool.pvalues[k] for k in x_bi.columns[1:]}, "R2": bi_tool.rsquared},
    }

    results["htmt"] = {
        "PU-PEOU": htmt(data, item_columns("PU"), item_columns("PEOU")),
        "PU-BI": htmt(data, item_columns("PU"), item_columns("BI")),
        "PEOU-BI": htmt(data, item_columns("PEOU"), item_columns("BI")),
    }

    results["sensitivity"] = {}
    for name, items in PU_VARIANTS.items():
        pu = data[items].mean(axis=1)
        h, p = stats.kruskal(*[pu[data["tool"] == t] for t in TOOLS])
        dunn = sp.posthoc_dunn(data.assign(PU_alt=pu), val_col="PU_alt", group_col="tool",
                               p_adjust="bonferroni")
        rho, rho_p = stats.spearmanr(pu, data["BI"])
        results["sensitivity"][name] = {
            "alpha": cronbach_alpha(data[items]),
            "H": h,
            "p": p,
            **{f"dunn {ABBR[a]} x {ABBR[b]}": dunn.loc[a, b] for a, b in pairs},
            "rho_PU-BI": rho,
            "p_rho_PU-BI": rho_p,
            **{f"BI~PU+PEOU {k}": v
               for k, v in tam_regressions(pu, data["PEOU"], data["BI"])["BI~PU+PEOU"].items()},
        }

    return results


def boxplot(ax, data, variable, rng, ylim=None, neutral=False):
    values = [data.loc[data["tool"] == t, variable].to_numpy() for t in TOOLS]
    bp = ax.boxplot(values, positions=range(3), widths=0.5, patch_artist=True, showfliers=False,
                    medianprops=dict(color="black", lw=1.2), whiskerprops=dict(lw=0.6),
                    capprops=dict(lw=0.6), boxprops=dict(lw=0.6))
    for patch, tool in zip(bp["boxes"], TOOLS):
        patch.set_facecolor(COLORS[tool])
        patch.set_alpha(0.35)
    for i, (tool, x) in enumerate(zip(TOOLS, values)):
        jitter = rng.uniform(-0.14, 0.14, len(x))
        ax.scatter(i + jitter, x, s=7, color=COLORS[tool], alpha=0.85, lw=0, zorder=3)
        ax.scatter(i, x.mean(), marker="D", s=18, facecolor="white", edgecolor="black", lw=0.7, zorder=4)
    ax.set_xticks(range(3))
    ax.set_xticklabels(TICK_LABELS, fontsize=7)
    if ylim:
        ax.set_ylim(*ylim)
    if neutral:
        ax.axhline(3, color="gray", ls="--", lw=0.6, zorder=0)


def add_legend_entries(ax, neutral=False):
    if neutral:
        ax.plot([], [], color="gray", ls="--", lw=0.6, label="Neutral point")
    ax.scatter([], [], marker="D", s=18, facecolor="white", edgecolor="black", lw=0.7, label="Mean")
    ax.plot([], [], color="black", lw=1.2, label="Median")


def plot_time(data):
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    boxplot(ax, data, "Time", np.random.default_rng(SEED + 1), ylim=(0, 55))
    add_legend_entries(ax)
    ax.legend(frameon=False, fontsize=7, loc="upper left", ncol=2, handlelength=1.2, columnspacing=1)
    ax.set_xlabel("Tool")
    ax.set_ylabel("Time (min)")
    fig.tight_layout()
    return fig


def plot_constructs(data):
    titles = {
        "PU": "Perceived usefulness (PU)",
        "PEOU": "Perceived ease of use (PEOU)",
        "BI": "Behavioral intention (BI)",
    }
    rng = np.random.default_rng(SEED + 2)
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.5), sharey=True)
    for ax, (construct, title) in zip(axes, titles.items()):
        boxplot(ax, data, construct, rng, ylim=(0.8, 5.2), neutral=True)
        ax.set_title(title, fontsize=8)
    axes[0].set_ylabel("Score (1–5)")
    add_legend_entries(axes[2], neutral=True)
    fig.legend(*axes[2].get_legend_handles_labels(), frameon=False, fontsize=7,
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


def significance_stars(p):
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def plot_tam_model(results):
    fig, (ax_corr, ax_model) = plt.subplots(1, 2, figsize=(7.16, 2.9),
                                            gridspec_kw=dict(width_ratios=[1, 1.1]))

    names = ["PEOU", "PU", "BI", "Time"]
    spearman = results["spearman"]

    def correlation(a, b):
        return spearman.get(f"{a}-{b}") or spearman[f"{b}-{a}"]

    matrix = np.array([[1.0 if a == b else correlation(a, b)["rho"] for b in names] for a in names])
    im = ax_corr.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1)
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i == j:
                ax_corr.text(j, i, "1", ha="center", va="center", fontsize=7, color="white")
                continue
            r = correlation(a, b)
            ax_corr.text(j, i, f"{r['rho']:.2f}{significance_stars(r['p'])}", ha="center", va="center",
                         fontsize=7, color="white" if abs(r["rho"]) > 0.6 else "black")
    ax_corr.set_xticks(range(4))
    ax_corr.set_xticklabels(names)
    ax_corr.set_yticks(range(4))
    ax_corr.set_yticklabels(names)
    for spine in ax_corr.spines.values():
        spine.set_visible(False)
    ax_corr.set_title("(a) Spearman correlations", fontsize=8)
    cbar = fig.colorbar(im, ax=ax_corr, fraction=0.046, pad=0.03)
    cbar.ax.tick_params(labelsize=7)
    cbar.set_label("ρ", fontsize=8)

    ax_model.set_xlim(0, 10)
    ax_model.set_ylim(0, 6)
    ax_model.axis("off")
    ax_model.set_title("(b) Standardized coefficients (β)", fontsize=8)

    def node(x, y, label):
        ax_model.add_patch(FancyBboxPatch((x - 1, y - 0.45), 2, 0.9, boxstyle="round,pad=0.02,rounding_size=.15",
                                          fc="white", ec="black", lw=0.8))
        ax_model.text(x, y, label, ha="center", va="center", fontsize=9, weight="bold")

    def arrow(start, end, label, offset, ls="-"):
        ax_model.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=9, lw=1.1,
                                           color="black", ls=ls, shrinkA=2, shrinkB=2))
        x = (start[0] + end[0]) / 2 + offset[0]
        y = (start[1] + end[1]) / 2 + offset[1]
        ax_model.text(x, y, label, fontsize=7.5, ha="center", va="center", bbox=dict(fc="white", ec="none", pad=1))

    def beta_label(beta, p):
        stars = significance_stars(p)
        return f"β = {beta:.2f}{stars}" if stars else f"β = {beta:.2f} (n.s.)"

    pu, bi = results["regression"]["PU~PEOU"], results["regression"]["BI~PU+PEOU"]
    node(1.4, 3, "PEOU")
    node(5, 5, "PU")
    node(8.6, 3, "BI")
    arrow((2.0, 3.5), (4.4, 4.6), beta_label(pu["beta_PEOU"], pu["p_PEOU"]), (-0.9, 0.35))
    arrow((5.6, 4.6), (8.0, 3.5), beta_label(bi["beta_PU"], bi["p_PU"]), (0.9, 0.35))
    arrow((2.4, 3), (7.6, 3), beta_label(bi["beta_PEOU"], bi["p_PEOU"]), (0, -0.45),
          ls="-" if bi["p_PEOU"] < 0.05 else "--")
    ax_model.text(5, 0.6, f"R² (PU) = {pu['R2']:.2f};  R² (BI) = {bi['R2']:.2f}", ha="center", fontsize=7.5)
    ax_model.text(5, 0.05, "* p < 0.05; ** p < 0.01; *** p < 0.001", ha="center", fontsize=7)

    fig.tight_layout()
    return fig


def save_figures(data, results, folder):
    os.makedirs(folder, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    })
    figures = {
        "Fig1_time": plot_time(data),
        "Fig2_constructs": plot_constructs(data),
        "Fig3_tam_model": plot_tam_model(results),
    }
    for name, fig in figures.items():
        path = os.path.join(folder, name)
        fig.savefig(path + ".png", dpi=300, bbox_inches="tight", facecolor="white")
        fig.savefig(path + ".pdf", bbox_inches="tight", facecolor="white",
                    metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)


def flatten(d, prefix=""):
    rows = {}
    for key, value in d.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            rows.update(flatten(value, name + "."))
        else:
            rows[name] = float(value)
    return rows


def fmt_p(p):
    return "< 0.001" if p < 0.0005 else f"{p:.3f}"


def print_report(results):
    print("Cronbach's alpha")
    for c, a in results["alpha"].items():
        print(f"  {c:5s} {a:.2f}")

    print("\nDescriptive statistics: median [Q1-Q3]; mean (SD)")
    for v in VARIABLES:
        dec = 1 if v == "Time" else 2
        print(f"  {v}")
        for t in TOOLS:
            d = results["descriptive"][v][t]
            print(f"    {t:25s} {d['median']:.{dec}f} [{d['q1']:.{dec}f}-{d['q3']:.{dec}f}]; "
                  f"{d['mean']:.{dec}f} ({d['sd']:.{dec}f})")

    print("\nKruskal-Wallis")
    for v in VARIABLES:
        r = results["kruskal"][v]
        print(f"  {v:5s} H(2) = {r['H']:.2f}  p = {fmt_p(r['p'])}  eta2H = {r['eta2H']:.2f}")

    print("\nWelch's ANOVA")
    for v in VARIABLES:
        r = results["welch_anova"][v]
        print(f"  {v:5s} F({r['df1']:.0f}, {r['df2']:.1f}) = {r['F']:.2f}  p = {fmt_p(r['p'])}")

    print("\nDunn post-hoc (Bonferroni)")
    for v, comparisons in results["dunn_bonferroni"].items():
        cells = "  ".join(f"{pair}: {fmt_p(p)}" for pair, p in comparisons.items())
        print(f"  {v:5s} {cells}")

    print("\nDunn effect sizes: z (positive = first tool higher), r = |z|/sqrt(n_pair)")
    for v, comparisons in results["dunn_z_r"].items():
        cells = "  ".join(f"{pair}: z = {c['z']:.2f}, r = {c['r']:.2f}" for pair, c in comparisons.items())
        print(f"  {v:5s} {cells}")

    print("\nBI: Hodges-Lehmann shift with 95% bootstrap CI")
    for pair, c in results["bi_hodges_lehmann"].items():
        print(f"  {pair}: {c['HL']:.2f} [{c['ci_low']:.2f}, {c['ci_high']:.2f}]")

    print("\nItems on similar systems (Kruskal-Wallis by item)")
    for q, r in results["as_items"].items():
        medians = "; ".join(f"{ABBR[t]} {r[ABBR[t] + '_median']:.1f}" for t in TOOLS)
        print(f"  {q.upper():4s} {medians}  H(2) = {r['H']:.2f}  p = {fmt_p(r['p'])}")
    q15 = results["q15_dunn"]
    print("  Q15 Dunn (Bonferroni): " + "  ".join(f"{k}: {fmt_p(v)}" for k, v in q15.items()))
    print("  Spearman with the TAM constructs")
    for q in AS_ITEMS:
        cells = "  ".join(f"{c} {results['as_item_correlations'][f'{q}-{c}']['rho']:.2f} "
                          f"(p = {fmt_p(results['as_item_correlations'][f'{q}-{c}']['p'])})"
                          for c in ["PU", "PEOU", "BI"])
        print(f"    {q.upper():4s} {cells}")

    print("\nSpearman correlations (N = 90)")
    for pair, r in results["spearman"].items():
        print(f"  {pair:10s} rho = {r['rho']:.2f}  p = {fmt_p(r['p'])}")

    print("\nSpearman controlling for the tool: partial rho | within VF / DB / LM")
    for pair, e in results["spearman_by_tool"].items():
        within = " / ".join(f"{e[ABBR[t] + '_rho']:.2f} (p = {fmt_p(e[ABBR[t] + '_p'])})" for t in TOOLS)
        print(f"  {pair:10s} {e['partial_rho']:.2f} (p = {fmt_p(e['partial_p'])}) | {within}")

    print("\nStandardized regressions")
    pu, bi = results["regression"]["PU~PEOU"], results["regression"]["BI~PU+PEOU"]
    print(f"  PU ~ PEOU       beta = {pu['beta_PEOU']:.2f} (p = {fmt_p(pu['p_PEOU'])}), R2 = {pu['R2']:.2f}")
    print(f"  BI ~ PU + PEOU  beta_PU = {bi['beta_PU']:.2f} (p = {fmt_p(bi['p_PU'])}), "
          f"beta_PEOU = {bi['beta_PEOU']:.2f} (p = {fmt_p(bi['p_PEOU'])}), R2 = {bi['R2']:.2f}, "
          f"VIF = {bi['VIF']:.2f}")

    for name, m in results["regression_with_tool"].items():
        terms = ", ".join(f"{k[2:]} = {v:.2f} (p = {fmt_p(m['p_' + k[2:]])})"
                          for k, v in m.items() if k.startswith("b_"))
        print(f"  {name}: {terms}, R2 = {m['R2']:.2f}   (tool reference: VF)")

    print("\nDiscriminant validity (HTMT)")
    for pair, value in results["htmt"].items():
        print(f"  {pair:8s} {value:.2f}")

    print("\nSensitivity analyses (PU recomputed)")
    for name, r in results["sensitivity"].items():
        dunn = "  ".join(f"{k[5:]}: {fmt_p(v)}" for k, v in r.items() if k.startswith("dunn"))
        print(f"  {name}: alpha = {r['alpha']:.2f}; Kruskal-Wallis H(2) = {r['H']:.2f}, p = {fmt_p(r['p'])}")
        print(f"    Dunn  {dunn}")
        print(f"    rho PU-BI = {r['rho_PU-BI']:.2f}; BI ~ PU + PEOU: beta_PU = {r['BI~PU+PEOU beta_PU']:.2f} "
              f"(p = {fmt_p(r['BI~PU+PEOU p_PU'])}), beta_PEOU = {r['BI~PU+PEOU beta_PEOU']:.2f} "
              f"(p = {fmt_p(r['BI~PU+PEOU p_PEOU'])}), R2 = {r['BI~PU+PEOU R2']:.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input")
    parser.add_argument("-o", "--output", default="statistics.csv",
                        help="CSV file with every computed statistic")
    parser.add_argument("--figures", metavar="DIR", default="figures",
                        help="folder where the figures are saved (PNG and PDF)")
    args = parser.parse_args()

    data = load_data(args.input)
    check_data(data)
    results = analyze(data)

    print_report(results)
    pd.Series(flatten(results), name="value").rename_axis("statistic").to_csv(
        args.output, float_format="%.10g")
    print(f"\nAll statistics saved to {args.output}")

    save_figures(data, results, args.figures)
    print(f"Figures saved to {args.figures}/")


if __name__ == "__main__":
    main()