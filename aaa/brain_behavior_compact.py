from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from scipy.stats import pearsonr

PATH_IN = Path("/mnt/data_dump/pixelstress/3_trial_data/")

df = pd.read_csv(PATH_IN / "trial_level_metadata.csv")


# ------------------------------------------------------------
# Extract EEG measures
# ------------------------------------------------------------
with h5py.File(PATH_IN / "trial_level_eeg.h5", "r") as h5:

    times = h5["times"][:]
    channels = np.asarray(h5["channels"].asstr()[:])

    def read_roi(key, roi, window):
        ch_idx = sorted(np.where(channels == ch)[0][0] for ch in roi)
        t_idx = np.where(
            (times >= window[0]) & (times <= window[1])
        )[0]

        return np.asarray(
            h5[key][:, ch_idx, t_idx[0]:t_idx[-1] + 1],
            dtype=np.float64
        )

    df["cnv"] = read_roi(
        "erp",
        ["Cz", "FCz", "C1", "C2", "CPz"],
        (-0.1, 0.0)
    ).mean(axis=(1, 2))

    df["theta"] = (
        10 * np.log10(read_roi(
            "theta",
            ["FCz", "FC1", "FC2", "Cz", "C1", "C2"],
            (0.1, 0.3)
        ))
    ).mean(axis=(1, 2))


# ------------------------------------------------------------
# Prepare predictors
# ------------------------------------------------------------
for col in ["feedback", "sequence_difficulty"]:
    df[f"{col}_c"] = df[col] - df[col].mean()

df["feedback2_c"] = df["feedback_c"] ** 2

for col in ["cnv", "theta"]:
    df[f"{col}_z"] = df.groupby("id")[col].transform(
        lambda x: (x - x.mean()) / x.std(ddof=0)
    )

df["cnv_z"] *= -1


# ------------------------------------------------------------
# Participant-specific quadratic effects
# ------------------------------------------------------------
predictors = "feedback_c + feedback2_c + sequence_difficulty_c"

rows = []

for participant, sub in df.groupby("id"):

    rt_sub = sub.loc[
        (sub["accuracy"] == 1)
        & sub["rt"].between(150, 1200)
    ]

    rows.append({
        "id": participant,
        "group": sub["group"].iloc[0],

        "cnv_quad": -smf.ols(
            f"cnv_z ~ {predictors}", data=sub
        ).fit().params["feedback2_c"],

        "theta_quad": -smf.ols(
            f"theta_z ~ {predictors}", data=sub
        ).fit().params["feedback2_c"],

        "rt_quad": smf.ols(
            f"rt ~ {predictors}", data=rt_sub
        ).fit().params["feedback2_c"]
    })

coef_df = pd.DataFrame(rows)


# ------------------------------------------------------------
# Bootstrap group differences in brain–behavior correlations
# ------------------------------------------------------------
cols = ["cnv_quad", "theta_quad", "rt_quad"]

ctrl = coef_df.loc[
    coef_df["group"] == "control", cols
].to_numpy()

exp = coef_df.loc[
    coef_df["group"] == "experimental", cols
].to_numpy()


def get_effects(ctrl, exp):

    rc = np.corrcoef(ctrl, rowvar=False)
    re = np.corrcoef(exp, rowvar=False)

    cnv_ctrl = rc[0, 2]
    theta_ctrl = rc[1, 2]

    cnv_exp = re[0, 2]
    theta_exp = re[1, 2]

    delta_cnv = cnv_exp - cnv_ctrl
    delta_theta = theta_exp - theta_ctrl

    return np.array([
        cnv_ctrl,
        theta_ctrl,
        cnv_exp,
        theta_exp,
        delta_cnv,
        delta_theta,
        delta_theta - delta_cnv
    ])


observed = get_effects(ctrl, exp)

rng = np.random.default_rng(42)
n_boot = 10000

boot = np.array([
    get_effects(
        ctrl[rng.integers(len(ctrl), size=len(ctrl))],
        exp[rng.integers(len(exp), size=len(exp))]
    )
    for _ in range(n_boot)
])

ci = np.percentile(boot, [2.5, 97.5], axis=0)

summary = pd.DataFrame({
    "effect": [
        "CNV–RT: control",
        "Theta–RT: control",
        "CNV–RT: experimental",
        "Theta–RT: experimental",
        "CNV–RT: group difference",
        "Theta–RT: group difference",
        "Crossover contrast"
    ],
    "estimate": observed,
    "CI_low": ci[0],
    "CI_high": ci[1]
})

print("\nBootstrap results:")
print(summary.round(3).to_string(index=False))

# ------------------------------------------------------------
# Figure: quadratic brain–behavior associations
# ------------------------------------------------------------
colors = {"control": "#526B80", "experimental": "#BD587A"}
fig, axes = plt.subplots(1, 3, figsize=(12, 4),
                         layout="constrained")

rt_min = coef_df["rt_quad"].min()
rt_max = coef_df["rt_quad"].max()
rt_pad = 0.08 * (rt_max - rt_min)
rt_lim = (rt_min - rt_pad, rt_max + rt_pad)

panels = [
    ("cnv_quad", "CNV", "A  CNV–RT association"),
    ("theta_quad", "Theta", "B  Theta–RT association")
]

for ax, (x, xlabel, title) in zip(axes[:2], panels):
    ax.axhline(0, color="0.75", lw=0.8)
    ax.axvline(0, color="0.75", lw=0.8)
    print(f"\n{title}")

    for group, sub in coef_df.groupby("group"):
        color = colors[group]
        xx = sub[x].to_numpy()
        yy = sub["rt_quad"].to_numpy()
        r, p = pearsonr(xx, yy)
        print(f"{group}: r = {r:.3f}, r² = {r**2:.3f}, p = {p:.4f}")

        ax.scatter(xx, yy, s=35, color=color, alpha=0.65,
                   edgecolors="none", label=f"{group.capitalize()} (r = {r:.2f})")
        slope, intercept = np.polyfit(xx, yy, 1)
        xfit = np.linspace(xx.min(), xx.max(), 100)
        ax.plot(xfit, intercept + slope * xfit, color=color, lw=2)

    eeg_lim = np.abs(coef_df[x]).max() * 1.1
    ax.set(xlim=(-eeg_lim, eeg_lim), ylim=rt_lim,
           xlabel=f"{xlabel} quadratic effect", ylabel="RT quadratic effect (ms)")
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_box_aspect(1)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

# C: Interaction plot of correlations and bootstrap confidence intervals
ax = axes[2]
ax.axhline(0, color="0.75", lw=0.8)

for group, idx, offset in [
    ("control", [0, 1], -0.035),
    ("experimental", [2, 3], 0.035)
]:
    r = observed[idx]
    lower, upper = ci[:, idx]
    ax.errorbar(np.arange(2) + offset, r,
                yerr=[r - lower, upper - r], color=colors[group],
                marker="o", markersize=7, lw=2, elinewidth=1.5, capsize=4,
                label=group.capitalize())

ax.set(xticks=[0, 1], xticklabels=["CNV", "Theta"],
       xlim=(-0.4, 1.4), ylim=(-0.4, 0.9),
       ylabel="Correlation with RT (r)")
ax.set_title("C  Differential associations", loc="left", fontweight="bold")
ax.text(0.5, 0.97,
        f"Interaction contrast = {observed[-1]:.3f}\n"
        f"95% CI [{ci[0, -1]:.3f}, {ci[1, -1]:.3f}]",
        transform=ax.transAxes, ha="center", va="top", fontsize=10)
ax.set_box_aspect(1)
ax.spines[["top", "right"]].set_visible(False)



fig.tight_layout(w_pad=2.5)

fig.savefig(
    "brain_behavior_quadratic.pdf",
    bbox_inches="tight",
    facecolor="white"
)

fig.savefig(
    "brain_behavior_quadratic.png",
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)

plt.show()
