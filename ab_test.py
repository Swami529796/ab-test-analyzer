"""A/B Test Analyzer: a defensible verdict from raw test data, in plain words.

Reads one row per user (variant, converted 0/1, optional revenue, date and segment
columns), runs health checks BEFORE looking at the result, then analyses it:

    Health checks   sample ratio mismatch, test too short / partial weeks, sample below
                    plan, users seen in more than one variant, a lift that fades (novelty)
    Conversion      rate per variant, absolute and relative lift with a 95% confidence
                    interval, two-proportion z-test
    Revenue/user    bootstrap confidence interval and Welch's t-test (revenue is skewed
                    and mostly zeros, so the usual normal-theory interval is not trusted)
    Bayesian view   probability that each challenger beats the control, and the expected
                    loss if you pick it and it is actually worse
    Corrections     Holm adjustment across every variant and metric tested
    Verdict         exactly one of: SHIP <variant>, KEEP <control>, NO DETECTABLE
                    DIFFERENCE (with the extra users needed), RESULT NOT TRUSTWORTHY
    Segments        a breakdown labelled EXPLORATORY, with a warning about false winners

Other modes: plan a test (sample size and duration, or the effect a sample can detect),
analyse pre-aggregated counts, and simulate "peeking" to show how checking daily and
stopping at the first p < 0.05 inflates false winners.

Usage:
    python ab_test.py                                         # analyse the bundled sample test
    python ab_test.py analyze --data data/test_srm_novelty.csv
    python ab_test.py analyze --data my_test.csv --control control --variant-col group
    python ab_test.py counts A:10000:380 B:10000:410          # variant:users:conversions
    python ab_test.py plan --baseline 0.038 --mde 0.10 --daily-users 5000
    python ab_test.py plan --baseline 0.038 --users-per-variant 10000
    python ab_test.py peeking

Author : Swaminathan Narayanan
Repo   : https://github.com/Swami529796/ab-test-analyzer
"""
from __future__ import annotations

import argparse
import html
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from openpyxl.styles import Font, PatternFill  # noqa: E402
from scipy import optimize, stats  # noqa: E402

HERE = Path(__file__).parent
DEFAULT_CONFIG = HERE / "config.yaml"
NAVY, LIGHT_BLUE, AMBER, GREY = "#1F4E78", "#9DB7D5", "#E08A00", "#595959"

DEFAULTS: dict = {
    "data": "data/test_moderate_effect.csv",
    "output": "output",
    "columns": {"user": "user_id", "variant": "variant", "converted": "converted", "revenue": "revenue",
                "date": "date", "segments": []},
    "control": "A",
    "intended_split": None,
    "alpha": 0.05,
    "power": 0.80,
    "min_worthwhile_lift": 0.05,
    "plan": {"baseline": 0.20, "mde": 0.15},
    "planned_users_per_variant": "auto",
    "srm_threshold": 0.001,
    "max_duplicate_share": 0.01,
    "bootstrap_samples": 2000,
    "bayes_draws": 200000,
    "seed": 2026,
}

GLOSSARY = {
    "Baseline rate": "the conversion rate you get today, without the change",
    "Minimum detectable effect (MDE)": "the smallest real lift the test is built to catch",
    "Significance level (alpha)": "the accepted chance of declaring a winner when nothing changed (a false alarm)",
    "Power": "the chance of catching the effect if it really is as big as the MDE",
    "p-value": "if there were no real difference, how often a gap this big would appear by chance",
    "Confidence interval": "the range of lifts that fit the data; if it crosses 0%, 'no effect' is still possible",
}


# ----------------------------------------------------------------------------- configuration

def load_config(path: Path | None) -> dict:
    """Defaults, overlaid with the YAML file if it exists."""
    config = {key: (value.copy() if isinstance(value, dict) else value) for key, value in DEFAULTS.items()}
    if path and Path(path).exists():
        loaded = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        for key, value in loaded.items():
            if isinstance(value, dict) and isinstance(config.get(key), dict):
                config[key].update(value)
            else:
                config[key] = value
    return config


def parse_split(text: str | None) -> dict | None:
    """'A=50,B=25,C=25' -> {'A': 50.0, 'B': 25.0, 'C': 25.0}"""
    if not text:
        return None
    split = {}
    for part in text.split(","):
        name, _, weight = part.partition("=")
        split[name.strip()] = float(weight)
    return split


# ----------------------------------------------------------------------------- planning

def _z(q: float) -> float:
    return float(stats.norm.ppf(q))


def _users_needed(p1: float, p2: float, alpha: float, power: float) -> float:
    """Users per variant for a two-sided two-proportion test (normal approximation)."""
    p_bar = (p1 + p2) / 2
    top = (_z(1 - alpha / 2) * math.sqrt(2 * p_bar * (1 - p_bar))
           + _z(power) * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return top / (p2 - p1) ** 2


def sample_size(baseline: float, mde: float, alpha: float = 0.05, power: float = 0.80,
                relative: bool = True) -> int:
    """Users needed per variant to detect a lift of `mde` over `baseline`."""
    target = baseline * (1 + mde) if relative else baseline + mde
    if not 0 < baseline < 1 or not 0 < target < 1 or target == baseline:
        raise ValueError(f"Baseline {baseline} and effect {mde} do not give a valid target rate ({target:.4f})")
    return math.ceil(_users_needed(baseline, target, alpha, power))


def detectable_lift(baseline: float, users_per_variant: int, alpha: float = 0.05, power: float = 0.80) -> float:
    """The smallest relative lift that `users_per_variant` can detect (the reverse of sample_size)."""
    high = 1 - 1e-9
    if _users_needed(baseline, high, alpha, power) > users_per_variant:
        return float("nan")
    target = optimize.brentq(lambda p2: _users_needed(baseline, p2, alpha, power) - users_per_variant,
                             baseline + 1e-9, high)
    return target / baseline - 1


def planned_users(config: dict, comparisons: int) -> int | None:
    planned = config.get("planned_users_per_variant")
    if planned in (None, "", "none"):
        return None
    if str(planned).lower() == "auto":
        plan = config["plan"]
        return sample_size(plan["baseline"], plan["mde"], config["alpha"] / comparisons, config["power"])
    return int(planned)


# ----------------------------------------------------------------------------- statistics

def two_proportion(n_a: int, x_a: int, n_b: int, x_b: int, alpha: float = 0.05) -> dict:
    """Rates, lifts with confidence intervals, and the pooled two-proportion z-test."""
    p_a, p_b = x_a / n_a, x_b / n_b
    diff = p_b - p_a
    z_crit = _z(1 - alpha / 2)
    se = math.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)
    pooled = (x_a + x_b) / (n_a + n_b)
    se_null = math.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    z_stat = diff / se_null if se_null > 0 else 0.0
    result = {"rate_control": p_a, "rate_variant": p_b, "abs_lift": diff, "abs_low": diff - z_crit * se,
              "abs_high": diff + z_crit * se, "z": z_stat, "p_value": float(2 * stats.norm.sf(abs(z_stat))),
              "rel_lift": float("nan"), "rel_low": float("nan"), "rel_high": float("nan")}
    if x_a > 0 and x_b > 0:
        log_ratio = math.log(p_b / p_a)                                  # delta method on log(pB / pA)
        se_log = math.sqrt((1 - p_a) / x_a + (1 - p_b) / x_b)
        result.update(rel_lift=p_b / p_a - 1, rel_low=math.exp(log_ratio - z_crit * se_log) - 1,
                      rel_high=math.exp(log_ratio + z_crit * se_log) - 1)
    return result


def revenue_test(control: np.ndarray, variant: np.ndarray, alpha: float, samples: int,
                 rng: np.random.Generator) -> dict:
    """Welch's t-test plus a percentile bootstrap interval for revenue per user."""
    mean_a, mean_b = control.mean(), variant.mean()
    welch = stats.ttest_ind(variant, control, equal_var=False)
    diffs, ratios = [], []
    for start in range(0, samples, 250):
        k = min(250, samples - start)
        boot_a = control[rng.integers(0, len(control), (k, len(control)))].mean(axis=1)
        boot_b = variant[rng.integers(0, len(variant), (k, len(variant)))].mean(axis=1)
        diffs.append(boot_b - boot_a)
        ratios.append(boot_b / np.where(boot_a > 0, boot_a, np.nan) - 1)
    diffs, ratios = np.concatenate(diffs), np.concatenate(ratios)
    q = [alpha / 2, 1 - alpha / 2]
    abs_low, abs_high = np.quantile(diffs, q)
    rel_low, rel_high = np.nanquantile(ratios, q)
    return {"mean_control": mean_a, "mean_variant": mean_b, "abs_lift": mean_b - mean_a, "abs_low": abs_low,
            "abs_high": abs_high, "rel_lift": mean_b / mean_a - 1 if mean_a else float("nan"),
            "rel_low": rel_low, "rel_high": rel_high, "p_value": float(welch.pvalue)}


def bayesian_summary(n_a: int, x_a: int, n_b: int, x_b: int, draws: int, rng: np.random.Generator) -> dict:
    """Beta-Binomial with a flat Beta(1, 1) prior."""
    post_a = rng.beta(1 + x_a, 1 + n_a - x_a, draws)
    post_b = rng.beta(1 + x_b, 1 + n_b - x_b, draws)
    return {"prob_beats_control": float((post_b > post_a).mean()),
            "loss_if_pick_variant": float(np.maximum(post_a - post_b, 0).mean()),
            "loss_if_keep_control": float(np.maximum(post_b - post_a, 0).mean())}


def holm(p_values) -> np.ndarray:
    """Holm step-down adjusted p-values."""
    p = np.asarray(p_values, dtype=float)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, index in enumerate(np.argsort(p)):
        running = max(running, (len(p) - rank) * p[index])
        adjusted[index] = min(1.0, running)
    return adjusted


# ----------------------------------------------------------------------------- loading

def load_tests(path: Path, config: dict) -> tuple[pd.DataFrame, list[dict], int]:
    """Read the file, standardise column names, and set aside (never silently drop) bad rows."""
    columns = config["columns"]
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    for role in ("variant", "converted"):
        if columns[role] not in raw.columns:
            raise ValueError(f"Column '{columns[role]}' ({role}) not found in {path.name}. "
                             f"Columns present: {', '.join(raw.columns)}")
    frame = pd.DataFrame({"variant": raw[columns["variant"]].str.strip()})
    frame["converted"] = pd.to_numeric(raw[columns["converted"]].str.strip(), errors="coerce")
    reason = pd.Series("", index=raw.index)
    reason[frame["variant"] == ""] = "Missing variant"
    reason[(reason == "") & ~frame["converted"].isin([0, 1])] = "Converted is not 0 or 1"

    if columns.get("user") and columns["user"] in raw.columns:
        frame["user"] = raw[columns["user"]].str.strip()
        reason[(reason == "") & (frame["user"] == "")] = "Missing user id"
    if columns.get("revenue") and columns["revenue"] in raw.columns:
        frame["revenue"] = pd.to_numeric(raw[columns["revenue"]].str.strip(), errors="coerce")
        reason[(reason == "") & (frame["revenue"].isna() | (frame["revenue"] < 0))] = "Revenue missing or negative"
        reason[(reason == "") & (frame["converted"] == 0) & (frame["revenue"] > 0)] = "Revenue without a conversion"
    if columns.get("date") and columns["date"] in raw.columns:
        frame["date"] = pd.to_datetime(raw[columns["date"]].str.strip(), errors="coerce")
        reason[(reason == "") & frame["date"].isna()] = "Date not readable"
    for segment in columns.get("segments") or []:
        if segment in raw.columns:
            frame[f"seg:{segment}"] = raw[segment].str.strip().replace("", "(blank)")

    bad = reason != ""
    issues = [{"row": index + 2, "user": frame.at[index, "user"] if "user" in frame else "",
               "variant": frame.at[index, "variant"], "reason": reason[index]} for index in raw.index[bad]]
    clean = frame[~bad].copy()
    clean["converted"] = clean["converted"].astype(int)
    return clean.reset_index(drop=True), issues, len(raw)


def counts_to_frame(specs: list[str]) -> pd.DataFrame:
    """'A:10000:380' -> 10,000 rows for A, 380 of them converted."""
    parts = []
    for spec in specs:
        try:
            name, users, conversions = spec.split(":")
            users, conversions = int(users), int(conversions)
        except ValueError:
            raise ValueError(f"Could not read '{spec}': expected variant:users:conversions") from None
        if not 0 <= conversions <= users:
            raise ValueError(f"'{spec}': conversions must be between 0 and users")
        converted = np.zeros(users, dtype=int)
        converted[:conversions] = 1
        parts.append(pd.DataFrame({"variant": name, "converted": converted}))
    return pd.concat(parts, ignore_index=True)


# ----------------------------------------------------------------------------- health checks

@dataclass
class Check:
    name: str
    status: str            # PASS, WARN, FAIL, NOT CHECKED
    detail: str
    why: str


def check_duplicates(frame: pd.DataFrame, max_share: float) -> tuple[Check, pd.DataFrame]:
    why = "A user who saw two versions cannot be credited to either one."
    if "user" not in frame:
        return Check("Users in more than one variant", "NOT CHECKED", "No user id column", why), frame
    per_user = frame.groupby("user")["variant"].nunique()
    crossed = per_user[per_user > 1].index
    share = len(crossed) / len(per_user)
    frame = frame[~frame["user"].isin(crossed)]
    repeats = int(frame.duplicated(["user", "variant"]).sum())
    if repeats:                                   # several rows for one user in one variant: one user, one outcome
        agg = {"converted": "max", **{c: "first" for c in frame.columns if c not in ("user", "variant", "converted")}}
        if "revenue" in frame:
            agg["revenue"] = "sum"
        if "date" in frame:
            agg["date"] = "min"
        frame = frame.groupby(["user", "variant"], as_index=False, sort=False).agg(agg)
    detail = f"{len(crossed):,} of {len(per_user):,} users ({share:.2%}) were in more than one variant"
    if repeats:
        detail += f"; {repeats:,} repeat rows within a variant were combined"
    if len(crossed) == 0:
        status = "PASS"
    elif share <= max_share:
        status, detail = "WARN", detail + "; they were removed from the analysis"
    else:
        status, detail = "FAIL", detail + f", above the {max_share:.0%} limit: assignment is not reliable"
    return Check("Users in more than one variant", status, detail, why), frame.reset_index(drop=True)


def check_srm(counts: pd.Series, split: dict | None, threshold: float) -> Check:
    weights = np.array([split[v] for v in counts.index], dtype=float) if split else np.ones(len(counts))
    expected = counts.sum() * weights / weights.sum()
    chi2, p_value = stats.chisquare(counts.to_numpy(), expected)
    shares = " / ".join(f"{v} {n:,} ({n / counts.sum():.1%})" for v, n in counts.items())
    intended = " / ".join(f"{w / weights.sum():.0%}" for w in weights)
    status = "FAIL" if p_value < threshold else "PASS"
    detail = f"{shares} vs intended {intended}; chi-square {p_eq(p_value)}"
    if status == "FAIL":
        detail += ". Users went missing or were mis-assigned, so the groups are no longer comparable"
    return Check("Sample ratio mismatch", status, detail,
                 "If the split is not what was intended, something in the set-up is broken and biases the result.")


def check_duration(frame: pd.DataFrame) -> Check:
    why = "Behaviour differs by weekday; a test should cover whole weeks, at least one."
    if "date" not in frame:
        return Check("Test duration", "NOT CHECKED", "No date column", why)
    first, last = frame["date"].min(), frame["date"].max()
    days = (last - first).days + 1
    detail = f"{days} days ({first:%d-%b-%Y} to {last:%d-%b-%Y})"
    if days < 7:
        return Check("Test duration", "FAIL", detail + ": shorter than one full week", why)
    if days % 7:
        return Check("Test duration", "WARN", detail + f": {days // 7} full weeks plus {days % 7} days", why)
    return Check("Test duration", "PASS", detail + f": {days // 7} full weeks", why)


def check_sample(counts: pd.Series, planned: int | None) -> Check:
    why = "Stopping before the planned size means the test cannot reliably detect the effect it was designed for."
    if planned is None:
        return Check("Sample size vs plan", "NOT CHECKED", "No planned size given", why)
    smallest = counts.min()
    detail = f"Smallest variant {smallest:,} users; plan needs {planned:,} per variant"
    return Check("Sample size vs plan", "FAIL" if smallest < planned else "PASS", detail, why)


def check_novelty(frame: pd.DataFrame, control: str, treatments: list[str]) -> Check:
    why = "A lift that is big at the start and fades is usually curiosity about something new, not a lasting gain."
    if "date" not in frame:
        return Check("Lift stable over time", "NOT CHECKED", "No date column", why)
    days = sorted(frame["date"].dt.normalize().unique())
    if len(days) < 4:
        return Check("Lift stable over time", "NOT CHECKED", "Too few days to compare halves", why)
    cut = days[(len(days) + 1) // 2]
    notes, fading = [], False
    for treatment in treatments:
        lifts, variances = [], []
        for half in (frame[frame["date"] < cut], frame[frame["date"] >= cut]):
            a = half.loc[half["variant"] == control, "converted"]
            b = half.loc[half["variant"] == treatment, "converted"]
            lifts.append(b.mean() - a.mean())
            variances.append(a.var() / len(a) + b.var() / len(b))
        z_stat = (lifts[0] - lifts[1]) / math.sqrt(sum(variances))
        p_value = 2 * stats.norm.sf(abs(z_stat))
        notes.append(f"{treatment}: {lifts[0] * 100:+.1f} pp in the first half, {lifts[1] * 100:+.1f} pp in the second "
                     f"({p_eq(p_value)})")
        fading |= lifts[0] > 0 and lifts[0] > lifts[1] and p_value < 0.05
    detail = "; ".join(notes)
    if fading:
        return Check("Lift stable over time", "WARN", detail + ". The lift is fading: likely a novelty effect", why)
    return Check("Lift stable over time", "PASS", detail, why)


# ----------------------------------------------------------------------------- analysis

@dataclass
class Analysis:
    source: str
    control: str
    variants: list[str]
    counts: pd.Series
    checks: list[Check]
    conversion: pd.DataFrame
    revenue: pd.DataFrame | None
    bayes: pd.DataFrame
    segments: pd.DataFrame | None
    daily: pd.DataFrame | None
    decision: str = ""
    reasons: list[str] = field(default_factory=list)
    issues: list[dict] = field(default_factory=list)
    rows_read: int = 0


def analyze(frame: pd.DataFrame, config: dict, source: str = "", issues: list[dict] | None = None,
            rows_read: int | None = None, planned: int | None = None, use_plan: bool = True) -> Analysis:
    control = str(config["control"])
    found = sorted(frame["variant"].unique())
    if control not in found:
        raise ValueError(f"Control variant '{control}' not found. Variants in the data: {', '.join(found)}")
    if len(found) < 2:
        raise ValueError("Need at least two variants")
    variants = [control] + [v for v in found if v != control]
    treatments = variants[1:]
    alpha = config["alpha"]
    rng = np.random.default_rng(config["seed"])
    split = config.get("intended_split")
    if split:
        missing = [v for v in variants if v not in split]
        if missing:
            raise ValueError(f"intended_split has no weight for: {', '.join(missing)}")

    duplicate_check, frame = check_duplicates(frame, config["max_duplicate_share"])
    counts = frame["variant"].value_counts().reindex(variants)
    if use_plan and planned is None:
        planned = planned_users(config, len(treatments))
    checks = [check_srm(counts, split, config["srm_threshold"]), check_duration(frame),
              check_sample(counts, planned), duplicate_check, check_novelty(frame, control, treatments)]

    groups = {v: frame[frame["variant"] == v] for v in variants}
    conversion_rows, revenue_rows, bayes_rows = [], [], []
    for t in treatments:
        a, b = groups[control], groups[t]
        result = two_proportion(len(a), int(a["converted"].sum()), len(b), int(b["converted"].sum()), alpha)
        conversion_rows.append({"variant": t, "users": len(b), "conversions": int(b["converted"].sum()), **result})
        bayes = bayesian_summary(len(a), int(a["converted"].sum()), len(b), int(b["converted"].sum()),
                                 config["bayes_draws"], rng)
        bayes_rows.append({"variant": t, **bayes})
        if "revenue" in frame:
            rev = revenue_test(a["revenue"].to_numpy(float), b["revenue"].to_numpy(float), alpha,
                               config["bootstrap_samples"], rng)
            revenue_rows.append({"variant": t, "users": len(b), **rev})
    conversion = pd.DataFrame(conversion_rows)
    revenue = pd.DataFrame(revenue_rows) if revenue_rows else None

    # Holm across every variant x metric tested
    p_all = list(conversion["p_value"]) + (list(revenue["p_value"]) if revenue is not None else [])
    adjusted = holm(p_all)
    conversion["p_holm"] = adjusted[:len(conversion)]
    if revenue is not None:
        revenue["p_holm"] = adjusted[len(conversion):]

    analysis = Analysis(source=source, control=control, variants=variants, counts=counts, checks=checks,
                        conversion=conversion, revenue=revenue, bayes=pd.DataFrame(bayes_rows),
                        segments=segment_table(frame, control, treatments), daily=daily_table(frame, variants),
                        issues=issues or [], rows_read=rows_read if rows_read is not None else len(frame))
    analysis.decision, analysis.reasons = decide(analysis, frame, config)
    return analysis


def segment_table(frame: pd.DataFrame, control: str, treatments: list[str]) -> pd.DataFrame | None:
    columns = [c for c in frame.columns if c.startswith("seg:")]
    if not columns:
        return None
    rows = []
    for column in columns:
        for value, part in frame.groupby(column):
            a = part[part["variant"] == control]
            for t in treatments:
                b = part[part["variant"] == t]
                if len(a) == 0 or len(b) == 0:
                    continue
                result = two_proportion(len(a), int(a["converted"].sum()), len(b), int(b["converted"].sum()))
                rows.append({"segment": column[4:], "value": value, "variant": t, "users_control": len(a),
                             "users_variant": len(b), "rate_control": result["rate_control"],
                             "rate_variant": result["rate_variant"], "rel_lift": result["rel_lift"],
                             "p_value_unadjusted": result["p_value"]})
    return pd.DataFrame(rows)


def daily_table(frame: pd.DataFrame, variants: list[str]) -> pd.DataFrame | None:
    if "date" not in frame:
        return None
    table = (frame.assign(day=frame["date"].dt.normalize())
             .pivot_table(index="day", columns="variant", values="converted", aggfunc=["size", "sum"])
             .reindex(columns=variants, level=1).fillna(0))
    daily = pd.DataFrame(index=table.index)
    for v in variants:
        daily[f"users {v}"] = table[("size", v)].astype(int)
        daily[f"conversions {v}"] = table[("sum", v)].astype(int)
        daily[f"rate {v}"] = table[("sum", v)] / table[("size", v)]
    for v in variants[1:]:
        daily[f"lift {v} (rel)"] = daily[f"rate {v}"] / daily[f"rate {variants[0]}"] - 1
        cum_a = daily[f"conversions {variants[0]}"].cumsum() / daily[f"users {variants[0]}"].cumsum()
        cum_b = daily[f"conversions {v}"].cumsum() / daily[f"users {v}"].cumsum()
        daily[f"cumulative lift {v} (rel)"] = cum_b / cum_a - 1
    return daily.reset_index().rename(columns={"day": "date"})


def decide(analysis: Analysis, frame: pd.DataFrame, config: dict) -> tuple[str, list[str]]:
    """Exactly one of: SHIP <v>, KEEP <control>, NO DETECTABLE DIFFERENCE, RESULT NOT TRUSTWORTHY."""
    alpha, worthwhile, control = config["alpha"], config["min_worthwhile_lift"], analysis.control
    conv = analysis.conversion
    failed = [c for c in analysis.checks if c.status == "FAIL"]
    if failed:
        best = conv.loc[conv["rel_lift"].idxmax()]
        reasons = [f"FAILED: {c.name}. {c.detail}." for c in failed]
        reasons.append(f"Taken at face value, {best['variant']} shows {best['rel_lift']:+.1%} ("
                       f"{p_eq(best['p_value'])}). That is exactly the kind of number that gets shipped, "
                       "but with a failed health check it cannot be trusted. Fix the cause and re-run the test.")
        reasons += [f"Also ({c.name}): {c.detail}." for c in analysis.checks if c.status == "WARN"]
        return "RESULT NOT TRUSTWORTHY", reasons

    significant = conv[conv["p_holm"] < alpha]
    better = significant[significant["rel_lift"] > 0]
    worthwhile_winners = better[better["rel_lift"] >= worthwhile]
    reasons = []
    warnings = [c for c in analysis.checks if c.status == "WARN"]

    if len(worthwhile_winners):
        win = worthwhile_winners.loc[worthwhile_winners["rel_lift"].idxmax()]
        decision = f"SHIP {win['variant']}"
        reasons.append(f"{win['variant']} converts at {win['rate_variant']:.2%} against {win['rate_control']:.2%} for "
                       f"{control}: a lift of {win['rel_lift']:+.1%} (95% CI {win['rel_low']:+.1%} to "
                       f"{win['rel_high']:+.1%}), {p_eq(win['p_value'])} "
                       f"({p_eq(win['p_holm'])} after the Holm correction).")
        if win["rel_low"] < worthwhile:
            reasons.append(f"The lift is above the {worthwhile:.0%} worth-acting-on threshold, but the low end of the "
                           f"interval ({win['rel_low']:+.1%}) is not: expect a gain somewhere in that range.")
        bayes = analysis.bayes.set_index("variant").loc[win["variant"]]
        reasons.append(f"Bayesian view: {bayes['prob_beats_control']:.2%} chance {win['variant']} beats {control}; "
                       f"if it does not, the expected loss is {bayes['loss_if_pick_variant'] * 100:.4f} points "
                       "of conversion.")
        for other in conv[conv["variant"] != win["variant"]].itertuples():
            verdict = ("worse than " + control if other.p_holm < alpha and other.rel_lift < 0 else
                       "also better, but by less" if other.p_holm < alpha else "no detectable difference from " + control)
            reasons.append(f"{other.variant}: {verdict} ({other.rel_lift:+.1%}, {p_eq(other.p_holm)} after Holm). "
                           f"Do not ship {other.variant}.")
    elif len(better):
        small = better.loc[better["rel_lift"].idxmax()]
        decision = f"KEEP {control}"
        reasons.append(f"{small['variant']} is really better ({small['rel_lift']:+.1%}, "
                       f"{p_eq(small['p_holm'])} after Holm), but the lift is below the {worthwhile:.0%} minimum "
                       "worth acting on. A real but tiny gain rarely pays for the change, its risk and its upkeep.")
    elif len(significant):
        worse = significant.loc[significant["rel_lift"].idxmin()]
        decision = f"KEEP {control}"
        reasons.append(f"{worse['variant']} is worse than {control}: {worse['rel_lift']:+.1%} "
                       f"({p_eq(worse['p_holm'])} after Holm).")
    else:
        decision = "NO DETECTABLE DIFFERENCE"
        k = len(analysis.variants)
        base = conv["rate_control"].iloc[0]
        needed = sample_size(base, worthwhile, alpha / (k - 1), config["power"])
        have = int(analysis.counts.min())
        reasons.append("No challenger differs from " + control + " by more than chance would explain (" +
                       ", ".join(f"{r.variant}: {r.rel_lift:+.1%}, {p_eq(r.p_holm)} after Holm"
                                 for r in conv.itertuples()) + ").")
        if needed > have:
            more = needed - have
            text = (f"To detect the smallest lift worth acting on ({worthwhile:.0%}) with {config['power']:.0%} power, "
                    f"about {needed:,} users per variant are needed: {more:,} more per variant")
            if "date" in frame:
                days_run = (frame["date"].max() - frame["date"].min()).days + 1
                per_day = len(frame) / days_run
                text += f", roughly {math.ceil(more * k / per_day)} more days at the current {per_day:,.0f} users a day"
            reasons.append(text + ".")
        else:
            reasons.append(f"The test already had enough users to detect a {worthwhile:.0%} lift, so any real "
                           "effect is most likely smaller than is worth acting on.")
    if analysis.revenue is not None:
        hurt = analysis.revenue[(analysis.revenue["p_holm"] < alpha) & (analysis.revenue["rel_lift"] < 0)]
        if decision.startswith("SHIP"):
            hurt = hurt[hurt["variant"] == decision.split(" ", 1)[1]]
        for row in hurt.itertuples():
            reasons.append(f"Guardrail: revenue per user is lower for {row.variant} ({row.rel_lift:+.1%}).")
    for check in warnings:
        reasons.append(f"Warning ({check.name}): {check.detail}.")
    return decision, reasons


# ----------------------------------------------------------------------------- peeking simulation

def simulate_peeking(sims: int = 20000, days: int = 28, users_per_day: int = 200, rate: float = 0.20,
                     alpha: float = 0.05, seed: int = 7) -> dict:
    """A/A tests (no real difference) checked every day; how often is a 'winner' declared?"""
    rng = np.random.default_rng(seed)
    x_a = rng.binomial(users_per_day, rate, (sims, days)).cumsum(axis=1)
    x_b = rng.binomial(users_per_day, rate, (sims, days)).cumsum(axis=1)
    n = users_per_day * np.arange(1, days + 1)
    pooled = (x_a + x_b) / (2 * n)
    se = np.sqrt(pooled * (1 - pooled) * 2 / n)
    p = 2 * stats.norm.sf(np.abs((x_b - x_a) / n / np.where(se > 0, se, np.nan)))
    significant = np.nan_to_num(p, nan=1.0) < alpha
    stopped_by_day = np.maximum.accumulate(significant, axis=1).mean(axis=0)
    weekly = significant[:, 6::7].any(axis=1).mean()
    return {"sims": sims, "days": days, "users_per_day": users_per_day, "rate": rate, "alpha": alpha,
            "single_look": float(significant[:, -1].mean()), "weekly_looks": float(weekly),
            "daily_looks": float(stopped_by_day[-1]), "stopped_by_day": stopped_by_day}


# ----------------------------------------------------------------------------- charts

def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GREY)
    ax.spines["bottom"].set_color(GREY)
    ax.tick_params(colors=GREY)


def lift_chart(analysis: Analysis, worthwhile: float, alpha: float, path: Path) -> None:
    conv = analysis.conversion
    fig, ax = plt.subplots(figsize=(9, 1.9 + 0.9 * len(conv)))
    for i, row in enumerate(conv.itertuples()):
        real = row.p_holm < alpha
        colour = NAVY if real else LIGHT_BLUE
        ax.plot([row.rel_low * 100, row.rel_high * 100], [i, i], color=colour, lw=6, solid_capstyle="round")
        ax.plot(row.rel_lift * 100, i, "o", color="white", mec=colour, mew=2.5, ms=11, zorder=3)
        ax.annotate(f"{row.rel_lift:+.1%}  ({row.rel_low:+.1%} to {row.rel_high:+.1%})", (row.rel_lift * 100, i),
                    xytext=(0, 13), textcoords="offset points", ha="center", va="bottom", color=GREY, fontsize=10)
    ax.axvline(0, color=GREY, lw=1)
    ax.axvline(worthwhile * 100, color=AMBER, lw=1.5, ls="--")
    ax.text(worthwhile * 100, len(conv) - 0.45, f" minimum worthwhile lift ({worthwhile:.0%})", color=AMBER,
            fontsize=9, va="bottom")
    ax.set_yticks(range(len(conv)), [f"{v} vs {analysis.control}" for v in conv["variant"]], fontsize=11)
    ax.set_ylim(-0.75, len(conv) - 0.2)
    ax.invert_yaxis()
    low, high = min(conv["rel_low"].min(), 0) * 100, max(conv["rel_high"].max(), worthwhile) * 100
    ax.set_xlim(low - (high - low) * 0.15, high + (high - low) * 0.15)
    ax.set_xlabel("Relative lift in conversion rate, % (bar = 95% confidence interval)\n"
                  "dark = significant after the Holm correction, light = could be noise", color=GREY, fontsize=9)
    parts = [f"{r.variant} {r.rel_lift:+.0%} ({'significant' if r.p_holm < alpha else 'could be noise'})"
             for r in conv.itertuples()]
    ax.set_title(f"{analysis.decision}: " + ", ".join(parts), loc="left", fontsize=12, color="black", pad=12)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def daily_chart(analysis: Analysis, path: Path) -> None:
    daily = analysis.daily
    fig, ax = plt.subplots(figsize=(9, 4.4))
    novelty = next(c for c in analysis.checks if c.name == "Lift stable over time")
    colours = [NAVY, AMBER, GREY]
    for i, v in enumerate(analysis.variants[1:]):
        colour = colours[i % 3]
        ax.bar(mdates.date2num(daily["date"]) + (i - (len(analysis.variants) - 2) / 2) * 0.35,
               daily[f"lift {v} (rel)"] * 100, width=0.35 if len(analysis.variants) > 2 else 0.6,
               color=LIGHT_BLUE if i == 0 else "#F3C98B", label=f"{v}: lift on each day")
        ax.plot(daily["date"], daily[f"cumulative lift {v} (rel)"] * 100, color=colour, lw=2.5, marker="o", ms=4,
                label=f"{v}: cumulative lift (what a dashboard shows)")
    ax.axhline(0, color=GREY, lw=1)
    ax.set_ylabel(f"Lift in conversion vs {analysis.control}, %", color=GREY)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    first = analysis.variants[1]
    early = daily[f"lift {first} (rel)"].iloc[: (len(daily) + 1) // 2]
    late = daily[f"lift {first} (rel)"].iloc[(len(daily) + 1) // 2:]
    title = (f"{first}'s lift fades: {early.mean():+.0%} on an average day in the first half of the test, "
             f"{late.mean():+.0%} in the second"
             if novelty.status == "WARN" else f"{first}'s lift by day: steady over the test")
    ax.set_title(title, loc="left", fontsize=12, pad=12)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def peeking_chart(sim: dict, path: Path) -> None:
    days = np.arange(1, sim["days"] + 1)
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.plot(days, sim["stopped_by_day"] * 100, color=NAVY, lw=2.5, label="Checked every day, stopped at first p < 0.05")
    ax.axhline(sim["alpha"] * 100, color=AMBER, lw=1.5, ls="--")
    ax.text(8, sim["alpha"] * 100 + 0.6, f"the promised {sim['alpha']:.0%} false-positive rate", color=AMBER, fontsize=9)
    ax.plot(days[-1], sim["single_look"] * 100, "o", color=GREY, ms=8)
    ax.annotate(f"checked once, at the end: {sim['single_look']:.1%}", (days[-1], sim["single_look"] * 100),
                xytext=(-10, -18), textcoords="offset points", ha="right", color=GREY, fontsize=9)
    ax.annotate(f"{sim['daily_looks']:.1%}", (days[-1], sim["daily_looks"] * 100), xytext=(6, 0),
                textcoords="offset points", va="center", color=NAVY, fontsize=10, weight="bold")
    ax.set_xlim(0.5, sim["days"] + 3)
    ax.set_ylim(0, max(sim["daily_looks"] * 100 * 1.2, 10))
    ax.set_xlabel("Day of the test", color=GREY)
    ax.set_ylabel("A/A tests wrongly declared a winner, %", color=GREY)
    ax.legend(frameon=False, fontsize=9, loc="center right")
    ax.set_title(f"Peeking daily turns a {sim['alpha']:.0%} false-winner rate into {sim['daily_looks']:.0%} "
                 f"({sim['sims']:,} A/A tests, no real difference)", loc="left", fontsize=12, pad=12)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------- reporting

def format_p(p: float) -> str:
    return "<0.0001" if p < 0.0001 else f"{p:.4f}"


def p_eq(p: float) -> str:
    """'p = 0.0123' or 'p < 0.0001'"""
    return "p < 0.0001" if p < 0.0001 else f"p = {p:.4f}"


def text_report(a: Analysis, config: dict) -> str:
    lines = [f"A/B TEST ANALYSIS  {a.source}"]
    lines.append(f"Rows read: {a.rows_read:,}   excluded as bad data: {len(a.issues):,}   "
                 f"users analysed: {int(a.counts.sum()):,}")
    for issue in a.issues[:10]:
        lines.append(f"  ! row {issue['row']}: {issue['reason']}")
    if len(a.issues) > 10:
        lines.append(f"  ! ... and {len(a.issues) - 10} more (see the Data Issues sheet)")
    failed = [c for c in a.checks if c.status == "FAIL"]
    if failed:
        bar = "!" * 78
        lines += ["", bar, "!!  RESULT NOT TRUSTWORTHY: a health check failed. Do not act on the numbers below.", bar]
    lines += ["", "HEALTH CHECKS (read these before the results)"]
    for c in a.checks:
        lines.append(f"  {c.status:<11} {c.name}: {c.detail}")

    conv = a.conversion
    base_rate = conv["rate_control"].iloc[0]
    lines += ["", "CONVERSION (primary metric)",
              f"  {'Variant':<8}{'Users':>8}{'Conv.':>7}{'Rate':>8}{'Abs lift':>11}{'Rel lift [95% CI]':>27}"
              f"{'p':>10}{'p (Holm)':>10}",
              f"  {a.control + ' (ctl)':<8}{int(a.counts[a.control]):>8,}"
              f"{int(round(base_rate * a.counts[a.control])):>7,}{base_rate:>8.2%}"]
    for r in conv.itertuples():
        ci = f"{r.rel_lift:+.1%} [{r.rel_low:+.1%}, {r.rel_high:+.1%}]"
        lines.append(f"  {r.variant:<8}{r.users:>8,}{r.conversions:>7,}{r.rate_variant:>8.2%}"
                     f"{r.abs_lift * 100:>+9.2f}pp{ci:>27}{format_p(r.p_value):>10}{format_p(r.p_holm):>10}")
    if a.revenue is not None:
        rev = a.revenue
        lines += ["", "REVENUE PER USER, Rs (secondary metric: bootstrap CI and Welch's t-test, because most users",
                  "spend nothing and a few spend a lot, so averages are skewed)",
                  f"  {'Variant':<8}{'Rs/user':>10}{'Diff, Rs [95% CI]':>28}{'Rel lift':>10}{'p':>10}{'p (Holm)':>10}",
                  f"  {a.control + ' (ctl)':<8}{rev['mean_control'].iloc[0]:>10,.1f}"]
        for r in rev.itertuples():
            ci = f"{r.abs_lift:+.1f} [{r.abs_low:+.1f}, {r.abs_high:+.1f}]"
            lines.append(f"  {r.variant:<8}{r.mean_variant:>10,.1f}{ci:>28}{r.rel_lift:>+10.1%}"
                         f"{format_p(r.p_value):>10}{format_p(r.p_holm):>10}")
    lines += ["", "BAYESIAN VIEW (flat prior)"]
    for r in a.bayes.itertuples():
        lines.append(f"  {r.variant}: {r.prob_beats_control:.2%} chance it beats {a.control}; expected loss if you pick "
                     f"it and it is worse: {r.loss_if_pick_variant * 100:.4f} points of conversion")
    if a.segments is not None and len(a.segments):
        seg = a.segments
        hits = int((seg["p_value_unadjusted"] < 0.05).sum())
        lines += ["", "SEGMENTS: EXPLORATORY ONLY. Do not ship on a segment result.",
                  f"  {len(seg)} slices compared; even with no real effect about {len(seg) * 0.05:.1f} would show "
                  f"p < 0.05 by chance. Found: {hits}."]
        width = max(len(f"{r.segment}={r.value}") for r in seg.itertuples())
        for r in seg.itertuples():
            flag = "  <- p < 0.05 unadjusted" if r.p_value_unadjusted < 0.05 else ""
            label = f"{r.segment}={r.value}"
            lines.append(f"  {label:<{width}}  {r.variant}: {r.rate_control:.1%} -> {r.rate_variant:.1%} "
                         f"({r.rel_lift:+.1%}, {p_eq(r.p_value_unadjusted)}){flag}")
    lines += ["", "=" * 78, f"VERDICT: {a.decision}", "=" * 78]
    for reason in a.reasons:
        lines.append(f"  - {reason}")
    return "\n".join(lines)


def write_workbook(a: Analysis, path: Path) -> None:
    sheets = {
        "Verdict": pd.DataFrame({"Item": ["Verdict"] + [f"Reason {i}" for i in range(1, len(a.reasons) + 1)],
                                 "Detail": [a.decision] + a.reasons}),
        "Health Checks": pd.DataFrame([{"Check": c.name, "Status": c.status, "Detail": c.detail,
                                        "Why it matters": c.why} for c in a.checks]),
        "Conversion": a.conversion.rename(columns={"abs_low": "abs_lift_low", "abs_high": "abs_lift_high",
                                                   "rel_low": "rel_lift_low", "rel_high": "rel_lift_high",
                                                   "z": "z_stat", "p_value": "p_value"}),
    }
    if a.revenue is not None:
        sheets["Revenue"] = a.revenue.rename(columns={"mean_control": "rs_per_user_control",
                                                      "mean_variant": "rs_per_user_variant", "abs_lift": "diff_rs",
                                                      "abs_low": "diff_rs_low", "abs_high": "diff_rs_high",
                                                      "rel_low": "rel_lift_low", "rel_high": "rel_lift_high",
                                                      "p_value": "p_welch"})
    sheets["Bayesian"] = a.bayes
    if a.segments is not None:
        sheets["Segments (Exploratory)"] = a.segments
    if a.daily is not None:
        sheets["Daily"] = a.daily
    sheets["Data Issues"] = pd.DataFrame(a.issues, columns=["row", "user", "variant", "reason"])

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, table in sheets.items():
            table = table.rename(columns=lambda c: str(c).replace("_", " ").title() if c == c.lower() else c)
            table.to_excel(writer, sheet_name=name, index=False)
            sheet = writer.sheets[name]
            for cell in sheet[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", start_color="1F4E78")
            sheet.freeze_panes = "A2"
            for column in sheet.columns:
                longest = max(len(str(cell.value)) if cell.value is not None else 0 for cell in column)
                sheet.column_dimensions[column[0].column_letter].width = min(longest + 2, 90)
            headers = [str(cell.value) for cell in sheet[1]]
            for row in sheet.iter_rows(min_row=2):
                for header, cell in zip(headers, row):
                    low = header.lower()
                    rupees = low.startswith("rs ") or " rs" in low
                    if any(w in low for w in ("rate", "lift", "low", "high", "prob", "loss")) and not rupees \
                            and isinstance(cell.value, float):
                        cell.number_format = "0.00%"
                    elif low.startswith("p ") or low == "p value unadjusted":
                        cell.number_format = "0.0000"
                    elif rupees:
                        cell.number_format = "#,##0.00"
                    elif low == "date":
                        cell.number_format = "dd-mmm-yyyy"
        sheet = writer.sheets["Health Checks"]
        fills = {"FAIL": "FFC7CE", "WARN": "FFEB9C", "PASS": "C6EFCE"}
        for row in sheet.iter_rows(min_row=2):
            if row[1].value in fills:
                row[1].fill = PatternFill("solid", start_color=fills[row[1].value])
        verdict = writer.sheets["Verdict"]["B2"]
        verdict.font = Font(bold=True, size=14)
        colour = "FFC7CE" if "TRUST" in a.decision else "C6EFCE" if a.decision.startswith("SHIP") else "FFEB9C"
        verdict.fill = PatternFill("solid", start_color=colour)


def write_html(a: Analysis, path: Path, charts: list[Path]) -> None:
    esc = html.escape
    colour = "#C00000" if "TRUST" in a.decision else "#2E7D32" if a.decision.startswith("SHIP") else AMBER
    if a.decision.startswith("NO DETECT"):
        colour = GREY
    rows = "".join(f"<tr class='{c.status.split()[0].lower()}'><td><b>{c.status}</b></td><td>{esc(c.name)}</td>"
                   f"<td>{esc(c.detail)}</td><td>{esc(c.why)}</td></tr>" for c in a.checks)
    failed = [c for c in a.checks if c.status == "FAIL"]
    banner = ("<div class='alarm'>A health check FAILED. The result below is not trustworthy and must not be "
              "acted on: " + esc("; ".join(c.name for c in failed)) + "</div>") if failed else ""
    conv = a.conversion[["variant", "users", "conversions", "rate_control", "rate_variant", "abs_lift", "rel_lift",
                         "rel_low", "rel_high", "p_value", "p_holm"]].copy()
    conv.columns = ["Variant", "Users", "Conversions", "Control rate", "Variant rate", "Abs lift", "Rel lift",
                    "CI low", "CI high", "p", "p (Holm)"]
    pct = ["Control rate", "Variant rate", "Abs lift", "Rel lift", "CI low", "CI high"]
    for column in pct:
        conv[column] = conv[column].map(lambda x: f"{x:+.2%}" if "lift" in column or "CI" in column else f"{x:.2%}")
    for column in ("p", "p (Holm)"):
        conv[column] = conv[column].map(format_p)
    images = "".join(f"<img src='{esc(os.path.relpath(c, path.parent).replace(os.sep, '/'))}' alt='chart'>"
                     for c in charts)
    seg_html = ""
    if a.segments is not None and len(a.segments):
        seg = a.segments.copy()
        for column in ("rate_control", "rate_variant", "rel_lift"):
            seg[column] = seg[column].map(lambda x: f"{x:.1%}")
        seg["p_value_unadjusted"] = seg["p_value_unadjusted"].map(format_p)
        seg_html = ("<h2>Segments: exploratory only</h2><p class='note'>Slicing a test into many segments will "
                    f"turn up 'winners' by chance: with {len(seg)} slices, about {len(seg) * 0.05:.1f} would show "
                    "p &lt; 0.05 even if nothing changed. Use these to form the next hypothesis, never to ship."
                    "</p>" + seg.to_html(index=False, border=0))
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>A/B Test Report</title><style>
body{{font-family:Segoe UI,Arial,sans-serif;max-width:1000px;margin:24px auto;padding:0 16px;color:#222}}
.verdict{{background:{colour};color:#fff;padding:16px 20px;font-size:22px;font-weight:bold;border-radius:4px}}
.alarm{{background:#FFC7CE;border:2px solid #C00000;color:#9C0006;padding:12px;margin:12px 0;font-weight:bold}}
table{{border-collapse:collapse;width:100%;font-size:13px;margin:8px 0}}
td,th{{border-bottom:1px solid #ddd;padding:5px 8px;text-align:left}} th{{background:#1F4E78;color:#fff}}
tr.fail td{{background:#FFC7CE}} tr.warn td{{background:#FFEB9C}} .note{{color:#595959}} img{{max-width:100%}}
</style></head><body><h1>A/B test report</h1><p class="note">{esc(a.source)}: {int(a.counts.sum()):,} users analysed,
{len(a.issues)} rows excluded as bad data.</p>{banner}<div class="verdict">{esc(a.decision)}</div><ul>
{''.join(f'<li>{esc(r)}</li>' for r in a.reasons)}</ul><h2>Health checks</h2><table><tr><th>Status</th><th>Check</th>
<th>Detail</th><th>Why it matters</th></tr>{rows}</table><h2>Conversion</h2>{conv.to_html(index=False, border=0)}
{images}{seg_html}</body></html>"""
    path.write_text(page, encoding="utf-8")


# ----------------------------------------------------------------------------- commands

def cmd_analyze(args: argparse.Namespace, config: dict) -> int:
    for key in ("data", "output", "control", "alpha", "power", "min_worthwhile_lift"):
        if getattr(args, key, None) is not None:
            config[key] = getattr(args, key)
    for role in ("user", "variant", "converted", "revenue", "date"):
        value = getattr(args, f"{role}_col", None)
        if value is not None:
            config["columns"][role] = value or None
    if args.segments is not None:
        config["columns"]["segments"] = [s for s in args.segments.split(",") if s]
    if args.split:
        config["intended_split"] = parse_split(args.split)
    if args.planned_n is not None:
        config["planned_users_per_variant"] = args.planned_n

    data = Path(config["data"])
    if not data.is_absolute() and not data.exists():
        data = HERE / data
    if not data.exists():
        print(f"Data file not found: {config['data']}", file=sys.stderr)
        return 1
    started = time.perf_counter()
    frame, issues, rows_read = load_tests(data, config)
    analysis = analyze(frame, config, source=data.name, issues=issues, rows_read=rows_read)
    print(text_report(analysis, config))

    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=True)
    chart_dir = Path(args.chart_dir) if args.chart_dir else output
    chart_dir.mkdir(parents=True, exist_ok=True)
    charts = []
    if args.charts in ("all", "lift"):
        charts.append(chart_dir / f"{data.stem}_lift.png")
        lift_chart(analysis, config["min_worthwhile_lift"], config["alpha"], charts[-1])
    if args.charts in ("all", "daily") and analysis.daily is not None:
        charts.append(chart_dir / f"{data.stem}_daily.png")
        daily_chart(analysis, charts[-1])
    workbook, report = output / f"{data.stem}_results.xlsx", output / f"{data.stem}_report.html"
    write_workbook(analysis, workbook)
    write_html(analysis, report, charts)
    print(f"\nWorkbook: {workbook}\nReport:   {report}\nCharts:   {', '.join(str(c) for c in charts) or 'none'}")
    print(f"Time taken: {time.perf_counter() - started:.1f} sec")
    return 0


def cmd_counts(args: argparse.Namespace, config: dict) -> int:
    for key in ("control", "alpha", "power", "min_worthwhile_lift"):
        if getattr(args, key, None) is not None:
            config[key] = getattr(args, key)
    if args.split:
        config["intended_split"] = parse_split(args.split)
    frame = counts_to_frame(args.specs)
    analysis = analyze(frame, config, source="counts entered on the command line", planned=args.planned_n,
                       use_plan=False)
    print(text_report(analysis, config))
    return 0


def cmd_plan(args: argparse.Namespace, config: dict) -> int:
    baseline = args.baseline if args.baseline is not None else config["plan"]["baseline"]
    alpha = args.alpha if args.alpha is not None else config["alpha"]
    power = args.power if args.power is not None else config["power"]
    comparisons = args.variants - 1
    test_alpha = alpha / comparisons
    print("TEST PLAN")
    print(f"  Baseline rate                {baseline:.2%}")
    print(f"  Significance level (alpha)   {alpha:.2f}" + (f" (split across {comparisons} comparisons: "
                                                            f"{test_alpha:.4f} each)" if comparisons > 1 else ""))
    print(f"  Power                        {power:.0%}")
    print(f"  Variants                     {args.variants} (1 control + {comparisons} challenger"
          f"{'s' if comparisons > 1 else ''})")
    if args.users_per_variant:
        lift = detectable_lift(baseline, args.users_per_variant, test_alpha, power)
        print(f"\n  With {args.users_per_variant:,} users per variant the smallest lift this test can reliably "
              f"detect is {lift:+.1%} relative ({baseline:.2%} -> {baseline * (1 + lift):.2%}).")
        print("  A smaller real effect may well be there, but this test would usually miss it.")
    else:
        mde = args.mde if args.mde is not None else config["plan"]["mde"]
        target = baseline + mde if args.absolute else baseline * (1 + mde)
        n = sample_size(baseline, target - baseline, test_alpha, power, relative=False)
        print(f"  Minimum detectable effect    {target / baseline - 1:+.1%} relative ({baseline:.2%} -> {target:.2%})")
        print(f"\n  Users needed per variant     {n:,}")
        print(f"  Users needed in total        {n * args.variants:,}")
        if args.daily_users:
            days = math.ceil(n * args.variants / args.daily_users)
            weeks = max(1, math.ceil(days / 7))
            print(f"  Duration at {args.daily_users:,} users/day  {days} days -> run {weeks * 7} days "
                  f"({weeks} full week{'s' if weeks > 1 else ''}, so every weekday counts equally)")
    print("\nWHAT THE TERMS MEAN")
    for term, meaning in GLOSSARY.items():
        print(f"  {term}: {meaning}")
    return 0


def cmd_peeking(args: argparse.Namespace, config: dict) -> int:
    started = time.perf_counter()
    sim = simulate_peeking(args.sims, args.days, args.users_per_day, args.rate, config["alpha"], args.seed)
    print(f"PEEKING SIMULATION: {sim['sims']:,} A/A tests (both groups identical, true rate {sim['rate']:.0%}), "
          f"{sim['users_per_day']} users per group per day for {sim['days']} days")
    print(f"  Checked once, at the end           {sim['single_look']:.1%} wrongly declared a winner")
    print(f"  Checked weekly, stopped at p<0.05  {sim['weekly_looks']:.1%}")
    print(f"  Checked daily, stopped at p<0.05   {sim['daily_looks']:.1%}")
    print(f"  Promised false-positive rate       {sim['alpha']:.1%}")
    chart_dir = Path(args.chart_dir or config["output"])
    chart_dir.mkdir(parents=True, exist_ok=True)
    peeking_chart(sim, chart_dir / "peeking.png")
    print(f"Chart: {chart_dir / 'peeking.png'}   Time taken: {time.perf_counter() - started:.1f} sec")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="A/B test analysis with health checks and a plain-English verdict.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="YAML settings file")
    sub = parser.add_subparsers(dest="command")

    def shared(p):
        p.add_argument("--control", help="name of the control variant")
        p.add_argument("--alpha", type=float, help="significance level")
        p.add_argument("--power", type=float)
        p.add_argument("--min-worthwhile-lift", dest="min_worthwhile_lift", type=float,
                       help="relative lift below which a change is not worth shipping, e.g. 0.05")
        p.add_argument("--split", help="intended split, e.g. A=50,B=50 (default: equal)")
        p.add_argument("--planned-n", dest="planned_n", type=int, help="planned users per variant")

    a = sub.add_parser("analyze", help="analyse a file with one row per user (the default)")
    a.add_argument("--data", help="CSV file, one row per user")
    a.add_argument("--output", help="output folder")
    for role in ("user", "variant", "converted", "revenue", "date"):
        a.add_argument(f"--{role}-col", dest=f"{role}_col", help=f"name of the {role} column ('' if absent)")
    a.add_argument("--segments", help="comma-separated segment columns")
    a.add_argument("--charts", choices=["all", "lift", "daily", "none"], default="all")
    a.add_argument("--chart-dir", help="folder for the charts (default: the output folder)")
    shared(a)

    c = sub.add_parser("counts", help="analyse pre-aggregated counts")
    c.add_argument("specs", nargs="+", help="variant:users:conversions, e.g. A:10000:380 B:10000:410")
    shared(c)

    p = sub.add_parser("plan", help="sample size and duration, or the effect a sample can detect")
    p.add_argument("--baseline", type=float, help="current conversion rate, e.g. 0.038")
    p.add_argument("--mde", type=float, help="minimum detectable effect, relative (0.10 = +10%%)")
    p.add_argument("--absolute", action="store_true", help="read --mde as percentage points, e.g. 0.005")
    p.add_argument("--alpha", type=float)
    p.add_argument("--power", type=float)
    p.add_argument("--variants", type=int, default=2, help="number of variants including the control")
    p.add_argument("--daily-users", dest="daily_users", type=int, help="users entering the test per day")
    p.add_argument("--users-per-variant", dest="users_per_variant", type=int,
                   help="reverse mode: what lift can this many users detect?")

    k = sub.add_parser("peeking", help="simulate A/A tests checked daily")
    k.add_argument("--sims", type=int, default=20000)
    k.add_argument("--days", type=int, default=28)
    k.add_argument("--users-per-day", dest="users_per_day", type=int, default=200)
    k.add_argument("--rate", type=float, default=0.20)
    k.add_argument("--seed", type=int, default=7)
    k.add_argument("--chart-dir", help="folder for the chart (default: the output folder)")
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    commands = {"analyze", "counts", "plan", "peeking"}
    if not any(arg in commands for arg in argv) and not {"-h", "--help"} & set(argv):
        argv.insert(2 if argv[:1] == ["--config"] else 0, "analyze")
    parser = build_parser()
    args = parser.parse_args(argv)
    config = load_config(args.config)
    handlers = {"analyze": cmd_analyze, "counts": cmd_counts, "plan": cmd_plan, "peeking": cmd_peeking}
    try:
        return handlers[args.command](args, config)
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
