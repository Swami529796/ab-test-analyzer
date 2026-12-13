# A/B Test Analyzer (Python + Statistics)

Takes the raw data from a marketing or product test and gives a verdict you can defend in a meeting: **ship B, keep A, no detectable difference, or result not trustworthy**. It checks that the test was run properly *before* reading the result, tells you whether a difference is real or just noise, whether it is big enough to matter, and how many more users you would need if it cannot tell yet.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat&logo=pandas&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=flat&logo=scipy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat)
![Tests](https://img.shields.io/badge/tests-9%20passing-brightgreen?style=flat)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat)

---

## The Problem

The marketing team at an online store tries a new checkout page. After a few days the dashboard says **B converts at 4.1% and A at 3.8%**, so B is declared the winner and rolled out. Three months later, sales are where they were.

What went wrong is common:

- **Nobody checked whether the difference was real.** With 10,000 visitors per version, 3.8% against 4.1% is well within ordinary day-to-day noise.
- **The test was stopped the moment it looked good.** Checking every day and stopping at the first "significant" result makes false winners several times more likely.
- **Ten metrics and five segments were checked until one "won".** Look at enough numbers and something always looks significant by chance.
- **Nobody checked the set-up.** If one version quietly loses users to a bug, the comparison is broken, however good the numbers look.

Decisions get made on noise, and the team stops trusting testing.

## The Solution

```bash
python ab_test.py
```

```mermaid
flowchart LR
    A[test data<br>one row per user] --> B[Validate rows<br>bad rows reported]
    B --> C{Health checks}
    C -->|any FAIL| V4[RESULT NOT<br>TRUSTWORTHY]
    C -->|pass / warn| D[Conversion: lift, CI, z-test<br>Revenue: bootstrap, Welch<br>Bayesian: P B beats A]
    D --> E[Holm correction<br>across variants and metrics]
    E --> F{Real? Big enough?}
    F --> V1[SHIP B]
    F --> V2[KEEP A]
    F --> V3[NO DETECTABLE<br>DIFFERENCE<br>+ users still needed]
```

1. **Validate** every row: a missing variant, a "converted" value that is not 0 or 1, negative revenue or an unreadable date is set aside and listed with the row number and reason.
2. **Health checks first.** Sample ratio mismatch, test duration, sample size against the plan, users who saw two versions, and whether the lift fades over time. A failed check stops the verdict.
3. **Analyse** conversion (rates, lift with a 95% confidence interval, two-proportion z-test), revenue per user (bootstrap interval and Welch's t-test) and a Bayesian summary.
4. **Correct for multiple comparisons** with the Holm method across every variant and metric tested.
5. **Decide** using both statistical and practical significance: a lift must be real *and* at least the minimum worth acting on (5% by default).
6. **Write** an Excel workbook, a short HTML report and charts to `output/`.

## Results on Three Tests With a Known Answer

`make_sample_data.py` creates three tests where the truth is known, so the tool can be checked against it. All three get the right verdict.

| Test | What is really going on | Verdict |
|---|---|---|
| `test_moderate_effect.csv` (new checkout page, A/B/C) | B truly converts better (20% to 25%); C is the same as A | **SHIP B** |
| `test_no_effect.csv` (free-delivery banner) | No difference at all | **NO DETECTABLE DIFFERENCE** |
| `test_srm_novelty.csv` (redesigned product page) | A bug lost some of B's users, and B's early lift is curiosity that fades | **RESULT NOT TRUSTWORTHY** |

### 1. A real effect: SHIP B

```
HEALTH CHECKS (read these before the results)
  PASS        Sample ratio mismatch: A 3,990 (33.3%) / B 4,000 (33.4%) / C 4,000 (33.4%) vs intended 33% / 33% / 33%; chi-square p = 0.9917
  PASS        Test duration: 14 days (07-Sep-2026 to 20-Sep-2026): 2 full weeks
  PASS        Sample size vs plan: Smallest variant 3,990 users; plan needs 3,564 per variant
  WARN        Users in more than one variant: 10 of 12,000 users (0.08%) were in more than one variant; they were removed from the analysis
  PASS        Lift stable over time: B: +3.2 pp in the first half, +3.9 pp in the second (p = 0.7186); C: -2.3 pp in the first half, -1.5 pp in the second (p = 0.6844)

CONVERSION (primary metric)
  Variant    Users  Conv.    Rate   Abs lift          Rel lift [95% CI]         p  p (Holm)
  A (ctl)    3,990    879  22.03%
  B          4,000  1,025  25.62%    +3.59pp     +16.3% [+7.5%, +25.8%]    0.0002    0.0006
  C          4,000    805  20.12%    -1.91pp      -8.6% [-16.1%, -0.5%]    0.0368    0.0368

REVENUE PER USER, Rs (secondary metric: bootstrap CI and Welch's t-test, because most users
spend nothing and a few spend a lot, so averages are skewed)
  Variant    Rs/user           Diff, Rs [95% CI]  Rel lift         p  p (Holm)
  A (ctl)      440.6
  B            510.5       +69.9 [+19.8, +118.4]    +15.9%    0.0051    0.0154
  C            377.9       -62.7 [-106.1, -18.0]    -14.2%    0.0066    0.0154

BAYESIAN VIEW (flat prior)
  B: 100.00% chance it beats A; expected loss if you pick it and it is worse: 0.0000 points of conversion
  C: 1.85% chance it beats A; expected loss if you pick it and it is worse: 1.9101 points of conversion

==============================================================================
VERDICT: SHIP B
==============================================================================
  - B converts at 25.62% against 22.03% for A: a lift of +16.3% (95% CI +7.5% to +25.8%), p = 0.0002 (p = 0.0006 after the Holm correction).
  - Bayesian view: 100.00% chance B beats A; if it does not, the expected loss is 0.0000 points of conversion.
  - C: worse than A (-8.6%, p = 0.0368 after Holm). Do not ship C.
  - Warning (Users in more than one variant): 10 of 12,000 users (0.08%) were in more than one variant; they were removed from the analysis.
```

![Lift with confidence interval per variant](images/test_moderate_effect_lift.png)

**What this says:** B's whole confidence interval sits above zero and above the 5% "worth acting on" line, so it is a clear ship. The 10 users who saw both A and B were found and removed rather than counted twice.

**An honest note on C.** In truth C is identical to A, yet the tool calls it significantly worse. That is a genuine false alarm, and a useful one to see: by chance the control group drew a high rate (22.0% against a true 20%), which makes C look worse and also shrinks B's measured lift from the true +25% to +16.3%. A 5% significance level means this happens about once in twenty comparisons, even with the Holm correction. The decision on B is still right; the decision "do not ship C" costs nothing.

**Why revenue gets a different test:** most visitors spend Rs 0 and a few spend thousands. The bootstrap (re-drawing the users thousands of times and recomputing the difference) gives an interval that does not assume a bell curve, and Welch's t-test does not assume both groups have the same spread.

### 2. No real effect: NO DETECTABLE DIFFERENCE

```
Rows read: 7,000   excluded as bad data: 4   users analysed: 6,996
  ! row 2712: Converted is not 0 or 1
  ! row 3825: Converted is not 0 or 1
  ! row 4472: Missing variant
  ! row 6451: Missing variant
...
  B          3,498    682  19.50%    +0.26pp      +1.3% [-7.9%, +11.5%]    0.7854    1.0000
...
VERDICT: NO DETECTABLE DIFFERENCE
  - No challenger differs from A by more than chance would explain (B: +1.3%, p = 1.0000 after Holm).
  - To detect the smallest lift worth acting on (5%) with 80% power, about 26,855 users per variant are needed: 23,357 more per variant, roughly 94 more days at the current 500 users a day.
```

**What this says:** the test cannot rule out a lift of up to +11.5% or a loss of 7.9%. Instead of "B lost" or "B won", the honest answer is "we cannot tell", plus the cost of finding out: about three more months at this traffic. The business can decide whether that is worth it. The four broken rows are listed, not silently dropped.

### 3. A broken test: RESULT NOT TRUSTWORTHY

```
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
!!  RESULT NOT TRUSTWORTHY: a health check failed. Do not act on the numbers below.
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

HEALTH CHECKS (read these before the results)
  FAIL        Sample ratio mismatch: A 3,500 (52.2%) / B 3,202 (47.8%) vs intended 50% / 50%; chi-square p = 0.0003. Users went missing or were mis-assigned, so the groups are no longer comparable
  PASS        Test duration: 14 days (02-Nov-2026 to 15-Nov-2026): 2 full weeks
  PASS        Sample size vs plan: Smallest variant 3,202 users; plan needs 2,943 per variant
  PASS        Users in more than one variant: 0 of 6,702 users (0.00%) were in more than one variant
  WARN        Lift stable over time: B: +7.9 pp in the first half, +2.2 pp in the second (p = 0.0060). The lift is fading: likely a novelty effect
...
VERDICT: RESULT NOT TRUSTWORTHY
  - FAILED: Sample ratio mismatch. ...
  - Taken at face value, B shows +24.2% (p < 0.0001). That is exactly the kind of number that gets shipped, but with a failed health check it cannot be trusted. Fix the cause and re-run the test.
  - Also (Lift stable over time): B: +7.9 pp in the first half, +2.2 pp in the second (p = 0.0060). The lift is fading: likely a novelty effect.
```

![Daily lift fading over the test](images/test_srm_novelty_daily.png)

**What this says:** read naively, this is the best test of the three: +24% with p < 0.0001. Both problems are invisible in the headline number. The split should be 50/50 but B is short of about 150 users; in the data, a redirect bug lost B's mobile visitors who left without buying, which flatters B's rate. And B's lift was huge in the first days (people click on something new) and had mostly faded by the second week. The chart shows why a dashboard misleads: the cumulative line still reads +24% at the end because it carries the early days.

### 4. Why "stop when it looks good" fails: the peeking simulation

```bash
python ab_test.py peeking
```

```
PEEKING SIMULATION: 20,000 A/A tests (both groups identical, true rate 20%), 200 users per group per day for 28 days
  Checked once, at the end           5.1% wrongly declared a winner
  Checked weekly, stopped at p<0.05  12.7%
  Checked daily, stopped at p<0.05   27.6%
  Promised false-positive rate       5.0%
```

![False winners from daily peeking](images/peeking.png)

**What this says:** in an A/A test the two groups get exactly the same experience, so every "winner" is a false one. Checked once at the planned end, the false-winner rate is the promised 5%. Checked every day and stopped at the first p < 0.05, more than **one test in four** produces a false winner. Seeded, and runs in under a second.

### 5. The "4.1% vs 3.8%" from the problem, and a real but tiny lift

Pre-aggregated counts (variant:users:conversions) work too:

```bash
python ab_test.py counts A:10000:380 B:10000:410
```

```
  B         10,000    410   4.10%    +0.30pp      +7.9% [-5.9%, +23.7%]    0.2761    0.2761
VERDICT: NO DETECTABLE DIFFERENCE
  - To detect the smallest lift worth acting on (5%) with 80% power, about 162,773 users per variant are needed: 152,773 more per variant.
```

With a very large sample, even a tiny lift becomes "statistically significant". The tool calls out that significant is not the same as worth doing:

```bash
python ab_test.py counts A:400000:16000 B:400000:16520
```

```
  B        400,000 16,520   4.13%    +0.13pp       +3.2% [+1.1%, +5.5%]    0.0032    0.0032
VERDICT: KEEP A
  - B is really better (+3.2%, p = 0.0032 after Holm), but the lift is below the 5% minimum worth acting on. A real but tiny gain rarely pays for the change, its risk and its upkeep.
```

### 6. Planning a test before it starts

```bash
python ab_test.py plan --baseline 0.038 --mde 0.10 --daily-users 5000
```

```
TEST PLAN
  Baseline rate                3.80%
  Significance level (alpha)   0.05
  Power                        80%
  Variants                     2 (1 control + 1 challenger)
  Minimum detectable effect    +10.0% relative (3.80% -> 4.18%)

  Users needed per variant     41,644
  Users needed in total        83,288
  Duration at 5,000 users/day  17 days -> run 21 days (3 full weeks, so every weekday counts equally)

WHAT THE TERMS MEAN
  Baseline rate: the conversion rate you get today, without the change
  Minimum detectable effect (MDE): the smallest real lift the test is built to catch
  Significance level (alpha): the accepted chance of declaring a winner when nothing changed (a false alarm)
  Power: the chance of catching the effect if it really is as big as the MDE
  p-value: if there were no real difference, how often a gap this big would appear by chance
  Confidence interval: the range of lifts that fit the data; if it crosses 0%, 'no effect' is still possible
```

And the reverse question, "what can this many users detect?":

```bash
python ab_test.py plan --baseline 0.038 --users-per-variant 10000
```

```
  With 10,000 users per variant the smallest lift this test can reliably detect is +20.9% relative (3.80% -> 4.59%).
  A smaller real effect may well be there, but this test would usually miss it.
```

## What It Handles

| Situation | What the tool does |
|---|---|
| Split is not what was intended (sample ratio mismatch) | Chi-square test against the intended split; p < 0.001 **fails** the test |
| Test shorter than a week | **Fails**; a partial last week is a warning |
| Fewer users than the plan | **Fails** (the plan comes from `config.yaml`, or `--planned-n`) |
| Users who saw two versions | Removed and reported; more than 1% of users **fails** the test |
| A lift that fades (novelty effect) | First half against second half of the test; flagged as a warning |
| More than one challenger, more than one metric | Holm correction across every test run |
| Statistically real but tiny lift | KEEP A, with the reason (minimum worthwhile lift is configurable) |
| No clear result | NO DETECTABLE DIFFERENCE, with the users and days still needed |
| Revenue with many zeros and a long tail | Bootstrap confidence interval and Welch's t-test |
| Slicing by segment | Shown, labelled **exploratory**, with how many false winners to expect by chance |
| Bad rows | Listed with row number and reason in the console and in the workbook |
| Your own column names and control name | `config.yaml` or `--variant-col`, `--converted-col`, `--control`, ... |

## Output

`output/<test>_results.xlsx`:

| Sheet | Contents |
|---|---|
| Verdict | The decision and every reason behind it |
| Health Checks | PASS / WARN / FAIL with colour, detail and why each check matters |
| Conversion | Rates, absolute and relative lift with confidence intervals, p-values before and after Holm |
| Revenue | Revenue per user in Rs, bootstrap interval, Welch p-value |
| Bayesian | Probability each challenger beats the control, expected loss either way |
| Segments (Exploratory) | Every slice, unadjusted p-values |
| Daily | Users, conversions, rates and lift by day |
| Data Issues | Every excluded row and why |

`output/<test>_report.html` is a one-page summary with the verdict, a red banner if a check failed, and the charts.

## How to Use

```bash
pip install -r requirements.txt
```

```bash
python make_sample_data.py
```

```bash
python ab_test.py
```

```bash
python ab_test.py analyze --data data/test_srm_novelty.csv
```

Your own file, with your own column names and an uneven split:

```bash
python ab_test.py analyze --data my_test.csv --variant-col group --converted-col purchased --control control --split control=50,new=50
```

```bash
python ab_test.py counts A:10000:380 B:10000:410
```

```bash
python ab_test.py plan --baseline 0.038 --mde 0.10 --daily-users 5000
```

```bash
python ab_test.py peeking
```

To regenerate the README charts:

```bash
python ab_test.py analyze --chart-dir images --charts lift
```

```bash
python ab_test.py analyze --data data/test_srm_novelty.csv --chart-dir images --charts daily
```

```bash
python ab_test.py peeking --chart-dir images
```

Run the tests:

```bash
python -m pytest
```

| Option | Default | Description |
|---|---|---|
| `--data` | `data/test_moderate_effect.csv` | CSV with one row per user |
| `--output` | `output` | Folder for the workbook, report and charts |
| `--control` | `A` | Name of the control variant |
| `--variant-col`, `--converted-col` | `variant`, `converted` | Required columns |
| `--user-col`, `--revenue-col`, `--date-col` | `user_id`, `revenue`, `date` | Optional columns (pass `''` if absent) |
| `--segments` | `device,customer_type` | Comma-separated segment columns |
| `--split` | equal | Intended split, e.g. `A=50,B=25,C=25` |
| `--alpha` / `--power` | `0.05` / `0.80` | Significance level and power |
| `--min-worthwhile-lift` | `0.05` | Relative lift below which a change is not worth shipping |
| `--planned-n` | from the plan in `config.yaml` | Planned users per variant |
| `--charts` / `--chart-dir` | `all` / output folder | Which charts to draw and where |
| `--config` | `config.yaml` | Settings file; every option above can be set there |

## About the Data and the Method

The three test files are **generated** (`make_sample_data.py`, fixed seed) for a made-up online home-goods store. Conversion depends on device and new or returning customer, and the problems (crossed users, broken rows, a lost-user bug, a fading novelty effect) are planted on purpose and listed in the script's docstring. The data were not tuned to make the results look good; the false alarm on variant C above is left in as it came out.

Limits worth knowing:

- Confidence intervals and the z-test use the normal approximation, which is fine for the thousands of users a real test has but not for a handful.
- The planned sample size for several challengers splits alpha evenly (Bonferroni), which is slightly conservative.
- The novelty check compares the first and second halves of the test. It catches a clear fade, not subtle trends, and is a warning rather than a failure.
- The Bayesian summary uses a flat prior; with real history, an informed prior would be better.
- The tool assumes users were randomly assigned. It can detect some symptoms of broken assignment, not prove that assignment was correct.

## Project Structure

```
ab-test-analyzer/
├── ab_test.py                  # health checks, analysis, verdict, planning, peeking simulation
├── config.yaml                 # column names, control, thresholds, test plan
├── make_sample_data.py         # recreates the three sample tests (fixed seed)
├── data/
│   ├── test_moderate_effect.csv    # A/B/C, B really better
│   ├── test_no_effect.csv          # A/B, no difference
│   └── test_srm_novelty.csv        # A/B, sample ratio mismatch and a fading novelty effect
├── tests/
│   └── test_ab_test.py         # 9 tests
├── images/                     # charts shown in this README
├── requirements.txt
├── README.md
└── LICENSE
```

## Roadmap

- [ ] Sequential testing (for example, alpha spending) so a test can be checked early without inflating false winners
- [ ] Variance reduction using pre-test behaviour (CUPED) to reach a verdict with fewer users
- [ ] Ratio metrics such as average order value, with the delta method

---

**Author:** [Swaminathan Narayanan](https://www.linkedin.com/in/swaminathan-narayanan-9781a7154/): Data Analytics | Excel & VBA Automation | Python | SQL | Power BI
