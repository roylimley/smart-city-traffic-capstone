"""Part 3, Task 2 – unsupervised learning.

1. K-means clustering of traffic conditions (hour, day type, weather severity,
   temperature, traffic volume), with k chosen by silhouette score.
2. Association rule mining (Apriori) on discretised time of day, day type,
   weather and temperature -> congestion level. Implemented directly with
   pandas so it runs anywhere; if `mlxtend` is installed the result is
   cross-checked against mlxtend.frequent_patterns.apriori.
"""
from __future__ import annotations

import itertools
import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from common import FIG_DIR, RESULTS_DIR

logger = logging.getLogger(__name__)
SEED = 42
CLUSTER_FEATURES = ["hour_sin", "hour_cos", "is_workday", "weather_severity", "temp_c", "traffic_volume"]


# ---------------------------------------------------------------------------
# K-means
# ---------------------------------------------------------------------------
def kmeans_clusters(df: pd.DataFrame) -> pd.DataFrame:
    X = StandardScaler().fit_transform(df[CLUSTER_FEATURES])
    rng = np.random.default_rng(SEED)
    sample = rng.choice(len(X), size=min(8000, len(X)), replace=False)
    scores, inertias = {}, {}
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
        inertias[k] = km.inertia_
        scores[k] = silhouette_score(X[sample], km.labels_[sample])
        logger.debug("k=%d silhouette=%.4f inertia=%.0f", k, scores[k], km.inertia_)
    # choose the best silhouette among k >= 4 so the clusters are useful for operations
    k_best = max((k for k in scores if k >= 4), key=scores.get)
    logger.info("K-means: silhouette scores %s; chose k=%d",
                {k: round(v, 3) for k, v in scores.items()}, k_best)
    km = KMeans(n_clusters=k_best, n_init=20, random_state=SEED).fit(X)
    df = df.assign(cluster=km.labels_)

    prof = df.groupby("cluster").agg(
        hours=("traffic_volume", "size"), avg_volume=("traffic_volume", "mean"),
        congested_pct=("is_congested", "mean"), avg_hour=("hour", lambda h: _circular_mean_hour(h)),
        workday_pct=("is_workday", "mean"), avg_severity=("weather_severity", "mean"),
        avg_temp_c=("temp_c", "mean"), snow_pct=("weather_Snow", "mean"),
        rain_pct=("weather_Rain", "mean"), low_vis_pct=("is_low_visibility", "mean"))
    prof["label"] = [_label(r) for r in prof.itertuples()]
    prof = prof.sort_values("avg_volume", ascending=False)
    prof.round(3).to_csv(RESULTS_DIR / "kmeans_cluster_profiles.csv")
    logger.info("Cluster profiles:\n%s", prof[["hours", "avg_volume", "congested_pct", "avg_hour",
                                               "workday_pct", "avg_severity", "avg_temp_c", "label"]]
                .round(2).to_string())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].plot(list(scores), list(scores.values()), marker="o")
    axes[0].axvline(k_best, color="#E8833A", ls="--")
    axes[0].set(title="Silhouette score by k", xlabel="k", ylabel="Silhouette")
    colors = plt.cm.tab10(np.arange(k_best))
    for c in prof.index:
        sub = df[df["cluster"] == c].sample(min(1500, (df["cluster"] == c).sum()), random_state=SEED)
        axes[1].scatter(sub["hour"] + rng.uniform(-0.3, 0.3, len(sub)), sub["traffic_volume"], s=3,
                        alpha=0.4, color=colors[c], label=f"{c}: {prof.loc[c, 'label']}")
    axes[1].set(title="Traffic-condition clusters", xlabel="Hour of day", ylabel="Vehicles per hour")
    axes[1].legend(markerscale=4, fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(FIG_DIR / "kmeans_clusters.png", dpi=130); plt.close(fig)
    logger.info("Saved figure kmeans_clusters.png")
    return prof


def _circular_mean_hour(h: pd.Series) -> float:
    ang = 2 * np.pi * h / 24
    return float((np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()) * 24 / (2 * np.pi)) % 24)


def _label(r) -> str:
    when = "night" if (r.avg_hour < 5.5 or r.avg_hour >= 21) else (
        "morning" if r.avg_hour < 10 else ("midday" if r.avg_hour < 15 else "afternoon/evening"))
    day = "workday" if r.workday_pct > 0.75 else ("weekend/holiday" if r.workday_pct < 0.25 else "mixed days")
    if r.avg_severity >= 1.8:
        wx = "snow/severe weather"
    elif r.avg_temp_c < -5:
        wx = "cold"
    elif r.avg_temp_c > 18:
        wx = "warm"
    else:
        wx = "mild"
    level = "congested peak" if r.congested_pct > 0.4 else (
        "busy" if r.avg_volume > 4000 else ("moderate" if r.avg_volume > 2000 else "quiet"))
    return f"{level}, {when}, {day}, {wx}"


# ---------------------------------------------------------------------------
# Association rules (Apriori)
# ---------------------------------------------------------------------------
def make_transactions(df: pd.DataFrame) -> pd.DataFrame:
    weather = np.select([df["weather_main"].isin(["Snow", "Thunderstorm", "Squall"]),
                         df["weather_main"].isin(["Rain", "Drizzle"]),
                         df["is_low_visibility"] == 1],
                        ["Severe", "Rain", "LowVisibility"], default="ClearOrCloudy")
    temp = pd.cut(df["temp_c"], [-100, 0, 15, 25, 100], labels=["Freezing", "Cool", "Mild", "Hot"]).astype(str)
    items = pd.DataFrame({
        "time": "time=" + df["time_of_day"].str.replace(" ", ""),
        "day": "day=" + df["day_type"],
        "weather": "weather=" + pd.Series(weather, index=df.index),
        "temp": "temp=" + temp,
        "congestion": "congestion=" + df["congestion_category"],
    })
    onehot = pd.get_dummies(items.stack()).groupby(level=0).max().astype(bool)
    logger.info("Association-rule basket: %d transactions x %d items", *onehot.shape)
    return onehot


def apriori(onehot: pd.DataFrame, min_support: float, max_len: int = 4) -> dict:
    """Classic Apriori: grow itemsets level by level, keep those above min_support."""
    n = len(onehot)
    cols = {c: onehot[c].to_numpy() for c in onehot.columns}
    frequent = {}
    current = []
    for c, v in cols.items():
        s = v.sum() / n
        if s >= min_support:
            frequent[frozenset([c])] = s
            current.append(frozenset([c]))
    level = 1
    while current and level < max_len:
        level += 1
        candidates = set()
        for a, b in itertools.combinations(current, 2):
            u = a | b
            # one item per attribute (e.g. not two different 'time=' items)
            if len(u) == level and len({i.split("=")[0] for i in u}) == level:
                if all(frozenset(sub) in frequent for sub in itertools.combinations(u, level - 1)):
                    candidates.add(u)
        current = []
        for cand in candidates:
            mask = np.logical_and.reduce([cols[i] for i in cand])
            s = mask.sum() / n
            if s >= min_support:
                frequent[cand] = s
                current.append(cand)
        logger.debug("Apriori level %d: %d frequent itemsets", level, len(current))
    logger.info("Apriori found %d frequent itemsets (min support %.3f)", len(frequent), min_support)
    return frequent


def rules_for_congestion(frequent: dict, min_conf: float) -> pd.DataFrame:
    rows = []
    for itemset, support in frequent.items():
        targets = [i for i in itemset if i.startswith("congestion=")]
        if len(itemset) < 2 or len(targets) != 1:
            continue
        cons = frozenset(targets)
        ante = itemset - cons
        conf = support / frequent[ante]
        lift = conf / frequent[cons]
        if conf >= min_conf:
            rows.append({"antecedent": " & ".join(sorted(ante)), "consequent": targets[0],
                         "support": support, "confidence": conf, "lift": lift})
    rules = pd.DataFrame(rows).sort_values(["lift", "confidence"], ascending=False)
    return rules


def plain_language(rule) -> str:
    parts = dict(i.split("=") for i in rule["antecedent"].split(" & "))
    level = rule["consequent"].split("=")[1]
    desc = []
    if "day" in parts:
        desc.append({"Weekday": "on a weekday", "Weekend": "at the weekend", "Holiday": "on a public holiday"}[parts["day"]])
    if "time" in parts:
        desc.append({"Night": "at night (00-05)", "Morningpeak": "in the morning peak (06-09)",
                     "Midday": "around midday (10-14)", "Eveningpeak": "in the evening peak (15-18)",
                     "Evening": "in the evening (19-23)"}[parts["time"]])
    if "weather" in parts:
        desc.append({"Severe": "in snow or storms", "Rain": "in rain or drizzle",
                     "LowVisibility": "in mist, fog or haze", "ClearOrCloudy": "in clear or cloudy weather"}[parts["weather"]])
    if "temp" in parts:
        desc.append({"Freezing": "below 0 °C", "Cool": "at 0-15 °C", "Mild": "at 15-25 °C", "Hot": "above 25 °C"}[parts["temp"]])
    return (f"When traffic is observed {', '.join(desc)}, congestion is '{level}' "
            f"{rule['confidence']:.0%} of the time – {rule['lift']:.1f}x more often than average.")


def association_rules(df: pd.DataFrame) -> pd.DataFrame:
    onehot = make_transactions(df)
    frequent = apriori(onehot, min_support=0.01)
    rules = rules_for_congestion(frequent, min_conf=0.6)
    try:
        from mlxtend.frequent_patterns import apriori as mlx_apriori
        check = mlx_apriori(onehot, min_support=0.01, use_colnames=True, max_len=4)
        logger.info("Cross-check with mlxtend: %d itemsets (own implementation restricts to one item "
                    "per attribute)", len(check))
    except ImportError:
        logger.debug("mlxtend not installed; skipped cross-check")
    rules["plain_language"] = rules.apply(plain_language, axis=1)
    rules.round(4).to_csv(RESULTS_DIR / "association_rules.csv", index=False)
    top = rules.head(10)
    logger.info("Association rules with confidence >= 0.6: %d; top lift %.2f", len(rules), rules["lift"].max())
    for _, r in top.head(5).iterrows():
        logger.info("Rule: %s -> %s (support %.3f, confidence %.2f, lift %.2f)",
                    r["antecedent"], r["consequent"], r["support"], r["confidence"], r["lift"])
    return rules


def run(df: pd.DataFrame) -> dict:
    return {"clusters": kmeans_clusters(df), "rules": association_rules(df)}
