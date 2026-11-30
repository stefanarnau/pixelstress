from pathlib import Path

import h5py
import numpy as np
import pandas as pd

# ------------------------------------------------------------
# Settings
# ------------------------------------------------------------
PATH_IN = Path("/mnt/data_dump/pixelstress/3_trial_data/")

FILE_EEG = PATH_IN / "trial_level_eeg.h5"
FILE_METADATA = PATH_IN / "trial_level_metadata.csv"

CNV_CHANNELS = ["Cz", "FCz", "C1", "C2", "CPz"]
CNV_WINDOW = (-0.1, 0.0)

THETA_CHANNELS = ["FCz", "FC1", "FC2", "Cz", "C1", "C2"]
THETA_WINDOW = (0.1, 0.3)

BASELINE_WINDOW = (-1.8, -1.4)

# ------------------------------------------------------------
# Load metadata
# ------------------------------------------------------------
df = pd.read_csv(FILE_METADATA)

participant_ids = df["id"].to_numpy()

# ------------------------------------------------------------
# Helper: read selected channels and time samples
# ------------------------------------------------------------
def read_roi(dataset, channels, times, roi, window,
             include_endpoint=True):

    channel_idx = np.array([
        np.where(channels == ch)[0][0]
        for ch in roi
    ])

    if include_endpoint:
        time_idx = np.where(
            (times >= window[0]) &
            (times <= window[1])
        )[0]
    else:
        time_idx = np.where(
            (times >= window[0]) &
            (times < window[1])
        )[0]

    assert len(time_idx) > 0, f"Empty window: {window}"

    # Sort channel indices for h5py
    read_order = np.argsort(channel_idx)
    restore_order = np.argsort(read_order)

    start = time_idx.min()
    stop = time_idx.max() + 1

    data = np.asarray(
        dataset[:, channel_idx[read_order], start:stop],
        dtype=np.float64
    )

    return data[:, restore_order, :][:, :, time_idx - start]


# ------------------------------------------------------------
# Extract EEG measures
# ------------------------------------------------------------
with h5py.File(FILE_EEG, "r") as h5:

    times = h5["times"][:]
    channels = np.asarray(h5["channels"].asstr()[:])

    assert h5["erp"].shape[0] == len(df)
    assert h5["theta"].shape[0] == len(df)

    # CNV
    cnv_data = read_roi(
        h5["erp"],
        channels,
        times,
        CNV_CHANNELS,
        CNV_WINDOW
    )

    df["cnv"] = cnv_data.mean(axis=(1, 2))

    # Theta: analysis window
    theta_data = read_roi(
        h5["theta"],
        channels,
        times,
        THETA_CHANNELS,
        THETA_WINDOW
    )

    # Theta: baseline window
    theta_baseline = read_roi(
        h5["theta"],
        channels,
        times,
        THETA_CHANNELS,
        BASELINE_WINDOW,
        include_endpoint=False
    )

# ------------------------------------------------------------
# Theta baseline correction
# ------------------------------------------------------------
theta_log = 10 * np.log10(theta_data)
baseline_log = 10 * np.log10(theta_baseline)

for participant in np.unique(participant_ids):

    mask = participant_ids == participant

    # Participant-specific baseline per channel
    reference = baseline_log[mask].mean(axis=(0, 2))

    theta_log[mask] -= reference[None, :, None]

df["theta"] = theta_log.mean(axis=(1, 2))

# Release intermediate arrays
del cnv_data, theta_data, theta_baseline
del theta_log, baseline_log


# ------------------------------------------------------------
# Experimental predictors
# ------------------------------------------------------------
df["experimental"] = (
    df["group"] == "experimental"
).astype(int)

for col in ["feedback", "sequence_difficulty"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
    df[f"{col}_c"] = df[col] - df[col].mean()

df["feedback2_c"] = df["feedback_c"] ** 2

df["sequence_uid"] = (
    df["id"].astype(str)
    + "_b" + df["block_nr"].astype(str)
    + "_s" + df["sequence_nr"].astype(str)
)

# ------------------------------------------------------------
# Within-participant EEG standardization
# ------------------------------------------------------------
def within_zscore(x):
    return (x - x.mean()) / x.std(ddof=0)

df["cnv_z"] = df.groupby("id")["cnv"].transform(
    within_zscore
)

df["theta_z"] = df.groupby("id")["theta"].transform(
    within_zscore
)

# Reverse CNV polarity:
# Higher values indicate greater CNV negativity
df["cnv_z"] *= -1


import statsmodels.formula.api as smf

# ------------------------------------------------------------
# Select valid RT trials
# ------------------------------------------------------------
rt_df = df.loc[
    (df["accuracy"] == 1)
    & np.isfinite(df["rt"])
    & (df["rt"] >= 150)
    & (df["rt"] <= 1200)
].copy().reset_index(drop=True)

print(f"Participants: {rt_df['id'].nunique()}")
print(f"Trials:       {len(rt_df)}")

# ------------------------------------------------------------
# Model A: General brain–behavior relationships
# ------------------------------------------------------------
formula_a = (
    "rt ~ cnv_z + theta_z"
    " + sequence_difficulty_c + experimental"
)

# ------------------------------------------------------------
# Model B: Brain–behavior relationships adjusted for feedback
# ------------------------------------------------------------
formula_b = (
    "rt ~ cnv_z + theta_z"
    " + sequence_difficulty_c"
    " + experimental * (feedback_c + feedback2_c)"
)

# ------------------------------------------------------------
# Fit models
# ------------------------------------------------------------
results = {}

rt_df["rt_s"] = rt_df["rt"] / 1000

results = {}

for name, formula in [
    ("general", formula_a),
    ("feedback_adjusted", formula_b)
]:
    formula_s = formula.replace("rt ~", "rt_s ~", 1)

    model = smf.mixedlm(
        formula=formula_s,
        data=rt_df,
        groups=rt_df["id"],
        re_formula="1 + cnv_z + theta_z"
    )

    results[name] = model.fit(
        reml=False,
        method="bfgs",
        maxiter=5000
    )

    print(f"\n{name}")
    print(results[name].summary())
    print(f"Converged: {results[name].converged}")

    print("\nRandom-effects SDs (ms):")
    print(
        np.sqrt(np.diag(results[name].cov_re)) * 1000
    )
    
formula_c = (
    "rt_s ~ cnv_z + theta_z"
    " + sequence_difficulty_c"
    " + experimental * (feedback_c + feedback2_c)"
    " + experimental:cnv_z"
    " + experimental:theta_z"
)

model_c = smf.mixedlm(
    formula=formula_c,
    data=rt_df,
    groups=rt_df["id"],
    re_formula="1 + cnv_z + theta_z"
)

result_c = model_c.fit(
    reml=False,
    method="bfgs",
    maxiter=5000
)

print(result_c.summary())
print(f"Converged: {result_c.converged}")


from scipy.stats import norm

def test_contrast(result, weights, label):

    names = result.fe_params.index

    c = np.array([
        weights.get(name, 0.0) for name in names
    ])

    beta = result.fe_params.to_numpy()
    cov = result.cov_params().loc[names, names].to_numpy()

    estimate = c @ beta
    se = np.sqrt(c @ cov @ c)
    z = estimate / se

    return {
        "effect": label,
        "b_ms": estimate * 1000,
        "se_ms": se * 1000,
        "z": z,
        "p": 2 * norm.sf(abs(z)),
        "ci_low_ms": (estimate - 1.96 * se) * 1000,
        "ci_high_ms": (estimate + 1.96 * se) * 1000
    }


contrasts = {
    "CNV: control": {
        "cnv_z": 1
    },
    "CNV: experimental": {
        "cnv_z": 1,
        "experimental:cnv_z": 1
    },
    "Theta: control": {
        "theta_z": 1
    },
    "Theta: experimental": {
        "theta_z": 1,
        "experimental:theta_z": 1
    },
    "CNV: group difference": {
        "experimental:cnv_z": 1
    },
    "Theta: group difference": {
        "experimental:theta_z": 1
    },
    "Differential group modulation": {
        "experimental:cnv_z": 1,
        "experimental:theta_z": -1
    }
}

contrast_df = pd.DataFrame([
    test_contrast(result_c, weights, label)
    for label, weights in contrasts.items()
])

print(contrast_df.round(4).to_string(index=False))