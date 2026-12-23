"""
generate_data.py
----------------
Simulate a realistic A/B experiment dataset for a mobile game.

Scenario
--------
A mobile game studio redesigned its in-game store layout. The experiment
tests whether the new store ("treatment") increases the share of players
who make a purchase (conversion) versus the existing store ("control").

The simulation seeds the RNG for full reproducibility and bakes in a
modest, realistic lift: control conversion ~10%, treatment ~12%.

Output
------
data/ab_test_data.csv
"""

import numpy as np
import pandas as pd

# --- Reproducibility --------------------------------------------------------
SEED = 42
rng = np.random.default_rng(SEED)

# --- Experiment design ------------------------------------------------------
N_USERS = 8000                 # total players in the experiment
P_CONTROL = 0.10               # baseline conversion rate (control)
P_TREATMENT = 0.12             # conversion rate with redesigned store

PLATFORMS = ["iOS", "Android"]
PLATFORM_WEIGHTS = [0.45, 0.55]

# --- Assign users to groups (near 50/50 with realistic randomness) ----------
# A real randomized assignment won't be exactly 50/50; sample from Binomial.
group = rng.choice(["control", "treatment"], size=N_USERS, p=[0.5, 0.5])

user_id = np.arange(100000, 100000 + N_USERS)
platform = rng.choice(PLATFORMS, size=N_USERS, p=PLATFORM_WEIGHTS)

# --- Conversion -------------------------------------------------------------
conv_prob = np.where(group == "treatment", P_TREATMENT, P_CONTROL)
converted = rng.binomial(1, conv_prob)

# --- Engagement: sessions and days_active ----------------------------------
# Treatment nudges engagement slightly; converters are more engaged.
base_sessions = rng.poisson(lam=8, size=N_USERS)
treatment_bump = np.where(group == "treatment", rng.poisson(0.6, N_USERS), 0)
converter_bump = np.where(converted == 1, rng.poisson(3, N_USERS), 0)
sessions = base_sessions + treatment_bump + converter_bump + 1  # >=1 session

days_active = np.clip(
    rng.binomial(n=14, p=0.35, size=N_USERS)
    + np.where(converted == 1, rng.integers(0, 4, N_USERS), 0),
    1, 14,
)

# --- Revenue ----------------------------------------------------------------
# Only converters spend. Spend amount is right-skewed (gamma), and the
# treatment store lifts average order value modestly as well.
revenue = np.zeros(N_USERS)
converter_mask = converted == 1
n_converters = converter_mask.sum()

aov_shape = 2.0
aov_scale = np.where(group[converter_mask] == "treatment", 6.2, 5.5)
revenue[converter_mask] = rng.gamma(shape=aov_shape, scale=aov_scale)
revenue = np.round(revenue, 2)

# --- Assemble ---------------------------------------------------------------
df = pd.DataFrame(
    {
        "user_id": user_id,
        "group": group,
        "converted": converted,
        "revenue": revenue,
        "sessions": sessions,
        "days_active": days_active,
        "platform": platform,
    }
)

# Shuffle rows so group/platform aren't ordered.
df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

OUT = "data/ab_test_data.csv"
df.to_csv(OUT, index=False)

# --- Console summary --------------------------------------------------------
print(f"Wrote {OUT}  ({len(df):,} rows)")
print(df["group"].value_counts().to_string())
print("\nConversion by group:")
print(df.groupby("group")["converted"].mean().round(4).to_string())
print("\nMean revenue per user by group:")
print(df.groupby("group")["revenue"].mean().round(4).to_string())
