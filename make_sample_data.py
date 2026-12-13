"""Create three sample A/B tests whose true answer is known, so the analyzer can be checked.

The shop is a made-up online home-goods store, Saffron Lane. Every file has one row per
visitor who reached the cart page: user_id, variant, converted (1 = placed an order),
revenue (order value in Rs, 0 if no order), date, device and customer_type.

    data/test_moderate_effect.csv   New checkout page. Three variants: A (control), B, C.
                                    TRUTH: B really converts better (20% -> 25%, +25% relative);
                                    C is identical to A. Planted problem: 10 users were shown
                                    both A and B (a login/cookie mix-up), which must be reported
                                    and removed.

    data/test_no_effect.csv         Free-delivery banner. A vs B.
                                    TRUTH: no difference at all (both 20%). Planted problem:
                                    4 rows with a missing variant or a missing converted flag.

    data/test_srm_novelty.csv       Redesigned product page. A vs B, intended 50/50.
                                    TRUTH: B has no lasting effect. Planted problems:
                                    (1) sample ratio mismatch: a redirect bug lost about 15% of
                                        B's mobile visitors who left without buying, so B has
                                        too few users and its rate looks better than it is;
                                    (2) novelty effect: B converts far better on day one
                                        (people click on what is new) and the lift fades to
                                        nothing within about a week.

Repeatable (fixed seed):

    python make_sample_data.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data"
SEED = 20260907
MEDIAN_ORDER_RS = 1600
# multipliers on the base conversion rate; each pair averages to 1.0 over the mix
DEVICE = {"mobile": (0.68, 0.92), "desktop": (0.32, 1.17)}
CUSTOMER = {"new": (0.60, 0.85), "returning": (0.40, 1.225)}
DAY_WEIGHTS = np.array([1.0, 0.95, 0.95, 1.0, 1.1, 1.35, 1.3])   # Mon..Sun: more traffic at weekends


def visitors(rng: np.random.Generator, n: int, start: str, days: int) -> pd.DataFrame:
    start_day = pd.Timestamp(start)
    weekday = (start_day.dayofweek + np.arange(days)) % 7
    weights = DAY_WEIGHTS[weekday] / DAY_WEIGHTS[weekday].sum()
    day = rng.choice(days, size=n, p=weights)
    device = rng.choice(list(DEVICE), size=n, p=[v[0] for v in DEVICE.values()])
    customer = rng.choice(list(CUSTOMER), size=n, p=[v[0] for v in CUSTOMER.values()])
    return pd.DataFrame({"day": day, "date": start_day + pd.to_timedelta(day, unit="D"),
                         "device": device, "customer_type": customer})


def outcomes(rng: np.random.Generator, frame: pd.DataFrame, rate: np.ndarray | float) -> pd.DataFrame:
    factor = frame["device"].map(lambda d: DEVICE[d][1]) * frame["customer_type"].map(lambda c: CUSTOMER[c][1])
    probability = np.clip(np.asarray(rate) * factor.to_numpy(), 0, 1)
    converted = (rng.random(len(frame)) < probability).astype(int)
    order = np.round(rng.lognormal(np.log(MEDIAN_ORDER_RS), 0.65, len(frame)))
    frame = frame.copy()
    frame["converted"] = converted
    frame["revenue"] = (converted * order).astype(int)
    return frame


def finish(parts: list[pd.DataFrame], rng: np.random.Generator, first_id: int) -> pd.DataFrame:
    data = pd.concat(parts, ignore_index=True)
    data = data.iloc[rng.permutation(len(data))].reset_index(drop=True)
    data.insert(0, "user_id", np.arange(first_id, first_id + len(data)))
    return data


def save(data: pd.DataFrame, name: str) -> None:
    columns = ["user_id", "variant", "converted", "revenue", "date", "device", "customer_type"]
    data = data.sort_values(["date", "user_id"], kind="stable")
    data["date"] = pd.to_datetime(data["date"]).dt.strftime("%Y-%m-%d")
    data[columns].to_csv(DATA / name, index=False)
    known = data[data["variant"].isin(["A", "B", "C"])]
    rates = pd.to_numeric(known["converted"], errors="coerce").groupby(known["variant"]).agg(["size", "mean"])
    summary = ", ".join(f"{v} {row['size']:,.0f} users {row['mean']:.1%}" for v, row in rates.iterrows())
    print(f"Wrote {len(data):,} rows to data/{name}: {summary}")


def moderate_effect(rng: np.random.Generator) -> pd.DataFrame:
    parts = []
    for variant, rate in [("A", 0.20), ("B", 0.25), ("C", 0.20)]:
        frame = outcomes(rng, visitors(rng, 4000, "2026-09-07", 14), rate)
        frame["variant"] = variant
        parts.append(frame)
    data = finish(parts, rng, 100001)
    # planted: 10 A users who were also shown B (logged in on a second device)
    crossed = data[data["variant"] == "A"].sample(10, random_state=1).copy()
    crossed = outcomes(rng, crossed.drop(columns=["converted", "revenue"]), 0.25)
    crossed["variant"] = "B"
    return pd.concat([data, crossed], ignore_index=True)


def no_effect(rng: np.random.Generator) -> pd.DataFrame:
    parts = []
    for variant in ["A", "B"]:
        frame = outcomes(rng, visitors(rng, 3500, "2026-10-05", 14), 0.20)
        frame["variant"] = variant
        parts.append(frame)
    data = finish(parts, rng, 300001).astype({"variant": object, "converted": object})
    # planted: tracking glitches
    broken = rng.choice(len(data), size=4, replace=False)
    data.loc[broken[:2], "variant"] = ""
    data.loc[broken[2:], "converted"] = ""
    return data


def srm_novelty(rng: np.random.Generator) -> pd.DataFrame:
    a = outcomes(rng, visitors(rng, 3500, "2026-11-02", 14), 0.20)
    a["variant"] = "A"
    b = visitors(rng, 3500, "2026-11-02", 14)
    novelty = 0.20 * 0.65 ** b["day"].to_numpy()          # +20 points on day 1, halving about every 1.6 days
    b = outcomes(rng, b, 0.20 + novelty)
    b["variant"] = "B"
    # planted: redirect bug loses 15% of B's mobile visitors who leave without buying
    lost = (b["device"] == "mobile") & (b["converted"] == 0) & (rng.random(len(b)) < 0.15)
    b = b[~lost]
    return finish([a, b], rng, 500001)


def main() -> None:
    rng = np.random.default_rng(SEED)
    DATA.mkdir(exist_ok=True)
    save(moderate_effect(rng), "test_moderate_effect.csv")
    save(no_effect(rng), "test_no_effect.csv")
    save(srm_novelty(rng), "test_srm_novelty.csv")


if __name__ == "__main__":
    main()
