"""
analyze_experiment.py
---------------------
Proper A/B experiment analysis for the in-game store redesign test.

Steps
-----
1. Load the experiment data.
2. Sample-ratio mismatch (SRM) / balance check.
3. Conversion rate per group + absolute and relative lift.
4. Two-proportion z-test for significance (alpha = 0.05).
5. 95% confidence interval for the difference in conversion.
6. Revenue-per-user comparison (Welch's t-test).
7. Dashboard PNG -> dashboard/dashboard.png
8. Results summary -> data/results_summary.csv

Run from the project root:
    python3 python/analyze_experiment.py
"""

import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt
from scipy import stats

ALPHA = 0.05
DATA_PATH = "data/ab_test_data.csv"
DASH_PATH = "dashboard/dashboard.png"
SUMMARY_PATH = "data/results_summary.csv"

# Validated categorical palette (dataviz skill: slot 1 / slot 2).
C_CONTROL = "#257de0"    # blue
C_TREATMENT = "#f47230"  # orange
C_TEXT = "#191919"
C_GRID = "#d9d9d9"
C_MUTED = "#666666"


def two_proportion_ztest(successes, nobs):
    """Pooled two-proportion z-test. Returns (z, two-sided p-value)."""
    s1, s2 = successes
    n1, n2 = nobs
    p1, p2 = s1 / n1, s2 / n2
    p_pool = (s1 + s2) / (n1 + n2)
    se = np.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
    z = (p2 - p1) / se
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))
    return z, p_value


def conv_diff_ci(successes, nobs, alpha=ALPHA):
    """Unpooled (Wald) CI for p_treatment - p_control."""
    s1, s2 = successes
    n1, n2 = nobs
    p1, p2 = s1 / n1, s2 / n2
    diff = p2 - p1
    se = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    z_crit = stats.norm.ppf(1 - alpha / 2)
    return diff, diff - z_crit * se, diff + z_crit * se


def main():
    df = pd.read_csv(DATA_PATH)

    control = df[df["group"] == "control"]
    treatment = df[df["group"] == "treatment"]

    n_c, n_t = len(control), len(treatment)
    conv_c = int(control["converted"].sum())
    conv_t = int(treatment["converted"].sum())
    rate_c = conv_c / n_c
    rate_t = conv_t / n_t

    # --- 1. Sample-ratio mismatch (SRM) check -----------------------------
    # Expected 50/50; chi-square goodness-of-fit against equal split.
    total = n_c + n_t
    expected = total / 2
    srm_chi2, srm_p = stats.chisquare([n_c, n_t], [expected, expected])
    srm_ok = srm_p > 0.05  # not significant => groups balanced

    # --- 2. Conversion lift ----------------------------------------------
    abs_lift = rate_t - rate_c
    rel_lift = abs_lift / rate_c

    # --- 3. Two-proportion z-test ----------------------------------------
    z_stat, p_conv = two_proportion_ztest([conv_c, conv_t], [n_c, n_t])
    conv_significant = p_conv < ALPHA

    # --- 4. CI for difference in conversion ------------------------------
    diff, ci_lo, ci_hi = conv_diff_ci([conv_c, conv_t], [n_c, n_t])

    # --- 5. Revenue per user (Welch's t-test) ----------------------------
    rev_c = control["revenue"].values
    rev_t = treatment["revenue"].values
    mean_rev_c, mean_rev_t = rev_c.mean(), rev_t.mean()
    t_stat, p_rev = stats.ttest_ind(rev_t, rev_c, equal_var=False)
    rev_significant = p_rev < ALPHA
    rev_abs_lift = mean_rev_t - mean_rev_c
    rev_rel_lift = rev_abs_lift / mean_rev_c

    # --- Console report ---------------------------------------------------
    def pct(x):
        return f"{x * 100:.2f}%"

    print("=" * 62)
    print("A/B TEST ANALYSIS - In-game store redesign")
    print("=" * 62)
    print(f"\n[Sample-ratio check]")
    print(f"  control n = {n_c:,} | treatment n = {n_t:,} "
          f"(split {n_c/total*100:.1f}% / {n_t/total*100:.1f}%)")
    print(f"  chi2 = {srm_chi2:.3f}, p = {srm_p:.3f} -> "
          f"{'balanced, no SRM' if srm_ok else 'WARNING: SRM detected'}")

    print(f"\n[Conversion]")
    print(f"  control    = {pct(rate_c)}  ({conv_c:,}/{n_c:,})")
    print(f"  treatment  = {pct(rate_t)}  ({conv_t:,}/{n_t:,})")
    print(f"  abs lift   = {abs_lift*100:+.2f} pp")
    print(f"  rel lift   = {rel_lift*100:+.1f}%")
    print(f"  z = {z_stat:.3f}, p = {p_conv:.6f} -> "
          f"{'SIGNIFICANT' if conv_significant else 'not significant'} "
          f"at alpha={ALPHA}")
    print(f"  95% CI for diff = [{ci_lo*100:+.2f} pp, {ci_hi*100:+.2f} pp]")

    print(f"\n[Revenue per user]")
    print(f"  control    = ${mean_rev_c:.4f}")
    print(f"  treatment  = ${mean_rev_t:.4f}")
    print(f"  abs lift   = ${rev_abs_lift:+.4f} ({rev_rel_lift*100:+.1f}%)")
    print(f"  Welch t = {t_stat:.3f}, p = {p_rev:.6f} -> "
          f"{'SIGNIFICANT' if rev_significant else 'not significant'} "
          f"at alpha={ALPHA}")
    print("=" * 62)

    # --- Results summary CSV ---------------------------------------------
    summary = pd.DataFrame(
        [
            ["users_control", n_c],
            ["users_treatment", n_t],
            ["sample_split_control_pct", round(n_c / total * 100, 2)],
            ["sample_split_treatment_pct", round(n_t / total * 100, 2)],
            ["srm_chi2", round(srm_chi2, 4)],
            ["srm_p_value", round(srm_p, 4)],
            ["srm_balanced", srm_ok],
            ["conv_rate_control", round(rate_c, 4)],
            ["conv_rate_treatment", round(rate_t, 4)],
            ["conv_abs_lift_pp", round(abs_lift * 100, 4)],
            ["conv_rel_lift_pct", round(rel_lift * 100, 2)],
            ["conv_z_stat", round(z_stat, 4)],
            ["conv_p_value", round(p_conv, 6)],
            ["conv_significant_a05", conv_significant],
            ["conv_diff_ci95_low_pp", round(ci_lo * 100, 4)],
            ["conv_diff_ci95_high_pp", round(ci_hi * 100, 4)],
            ["revenue_per_user_control", round(mean_rev_c, 4)],
            ["revenue_per_user_treatment", round(mean_rev_t, 4)],
            ["revenue_abs_lift", round(rev_abs_lift, 4)],
            ["revenue_rel_lift_pct", round(rev_rel_lift * 100, 2)],
            ["revenue_t_stat", round(t_stat, 4)],
            ["revenue_p_value", round(p_rev, 6)],
            ["revenue_significant_a05", rev_significant],
        ],
        columns=["metric", "value"],
    )
    summary.to_csv(SUMMARY_PATH, index=False)
    print(f"\nWrote {SUMMARY_PATH}")

    # --- Dashboard --------------------------------------------------------
    build_dashboard(
        df,
        rate_c, rate_t, n_c, n_t,
        conv_c, conv_t,
        p_conv, conv_significant,
        abs_lift, rel_lift, ci_lo, ci_hi,
        rev_c, rev_t, mean_rev_c, mean_rev_t, p_rev,
    )
    print(f"Wrote {DASH_PATH}")


def build_dashboard(df, rate_c, rate_t, n_c, n_t, conv_c, conv_t,
                    p_conv, conv_significant, abs_lift, rel_lift,
                    ci_lo, ci_hi, rev_c, rev_t, mean_rev_c, mean_rev_t, p_rev):
    plt.rcParams.update({
        "font.size": 11,
        "axes.edgecolor": C_MUTED,
        "axes.linewidth": 0.8,
        "text.color": C_TEXT,
        "axes.labelcolor": C_TEXT,
        "xtick.color": C_MUTED,
        "ytick.color": C_MUTED,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(
        "A/B Test: In-Game Store Redesign  -  Control vs. Treatment",
        fontsize=16, fontweight="bold", y=0.98,
    )

    colors = [C_CONTROL, C_TREATMENT]
    labels = ["Control\n(current store)", "Treatment\n(redesigned store)"]

    # --- Panel 1: Conversion rate with 95% error bars --------------------
    ax = axes[0, 0]
    rates = np.array([rate_c, rate_t])
    # Standard error of a proportion for each group's error bar.
    se = np.sqrt(rates * (1 - rates) / np.array([n_c, n_t]))
    ci95 = 1.96 * se
    bars = ax.bar([0, 1], rates * 100, yerr=ci95 * 100, capsize=8,
                  color=colors, width=0.55,
                  error_kw={"ecolor": C_MUTED, "elinewidth": 1.5})
    for i, r in enumerate(rates):
        ax.text(i, r * 100 + ci95[i] * 100 + 0.25, f"{r*100:.2f}%",
                ha="center", va="bottom", fontweight="bold", fontsize=12)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_ylabel("Conversion rate (%)")
    ax.set_title("Conversion rate by group (95% CI)", fontweight="bold", loc="left")
    ax.set_ylim(0, max(rates * 100) + 3)
    ax.grid(axis="y", color=C_GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)

    # --- Panel 2: Relative lift + significance callout -------------------
    ax = axes[0, 1]
    ax.axis("off")
    sig_txt = "STATISTICALLY SIGNIFICANT" if conv_significant else "NOT SIGNIFICANT"
    sig_color = C_TREATMENT if conv_significant else C_MUTED
    ax.text(0.5, 0.92, "Headline result", ha="center", fontsize=13,
            color=C_MUTED, transform=ax.transAxes)
    ax.text(0.5, 0.68, f"{rel_lift*100:+.1f}%", ha="center", fontsize=52,
            fontweight="bold", color=C_TREATMENT, transform=ax.transAxes)
    ax.text(0.5, 0.52, "relative lift in conversion", ha="center",
            fontsize=12, color=C_TEXT, transform=ax.transAxes)
    ax.text(0.5, 0.37, f"Absolute: {abs_lift*100:+.2f} pp   "
                       f"(95% CI {ci_lo*100:+.2f} to {ci_hi*100:+.2f} pp)",
            ha="center", fontsize=11, color=C_TEXT, transform=ax.transAxes)
    ax.text(0.5, 0.24, f"p = {p_conv:.4f}", ha="center", fontsize=12,
            color=C_TEXT, transform=ax.transAxes)
    ax.text(0.5, 0.10, sig_txt, ha="center", fontsize=13, fontweight="bold",
            color=sig_color, transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.5", fc="white", ec=sig_color, lw=1.5))

    # --- Panel 3: Revenue per user (all users) ---------------------------
    ax = axes[1, 0]
    means = [mean_rev_c, mean_rev_t]
    se_rev = [rev_c.std(ddof=1) / np.sqrt(len(rev_c)),
              rev_t.std(ddof=1) / np.sqrt(len(rev_t))]
    ci_rev = [1.96 * s for s in se_rev]
    ax.bar([0, 1], means, yerr=ci_rev, capsize=8, color=colors, width=0.55,
           error_kw={"ecolor": C_MUTED, "elinewidth": 1.5})
    for i, m in enumerate(means):
        ax.text(i, m + ci_rev[i] + 0.02, f"${m:.3f}", ha="center",
                va="bottom", fontweight="bold", fontsize=12)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_ylabel("Revenue per user ($)")
    ax.set_title(f"Avg revenue per user (95% CI)  -  t-test p = {p_rev:.4f}",
                 fontweight="bold", loc="left")
    ax.set_ylim(0, max(means) + max(ci_rev) + 0.25)
    ax.grid(axis="y", color=C_GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)

    # --- Panel 4: Revenue distribution among spenders --------------------
    ax = axes[1, 1]
    spend_c = rev_c[rev_c > 0]
    spend_t = rev_t[rev_t > 0]
    bins = np.linspace(0, max(spend_c.max(), spend_t.max()), 30)
    ax.hist(spend_c, bins=bins, color=C_CONTROL, alpha=0.6,
            label=f"Control (n={len(spend_c)})", edgecolor="white", linewidth=0.5)
    ax.hist(spend_t, bins=bins, color=C_TREATMENT, alpha=0.6,
            label=f"Treatment (n={len(spend_t)})", edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Revenue per spender ($)")
    ax.set_ylabel("Number of users")
    ax.set_title("Spend distribution (converters only)", fontweight="bold", loc="left")
    ax.legend(frameon=False)
    ax.grid(axis="y", color=C_GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)

    fig.text(0.5, 0.005,
             "Simulated data (seeded). Modeled on common mobile-game experiment patterns.",
             ha="center", fontsize=9, color=C_MUTED, style="italic")
    fig.tight_layout(rect=[0, 0.02, 1, 0.96])
    fig.savefig(DASH_PATH, dpi=130, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
