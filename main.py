"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot of game records and writes a ranked shortlist of
the eligible games (visits < 25,000) most likely to reach 100,000
visits within the 30 days after the snapshot.

How it works
------------
1. Each game's 14 daily counts are spike-cleaned: a single day above
   three times the median of the nonzero days is replaced by that
   median, so a one-day spike cannot masquerade as growth.
2. A log-linear fit over the cleaned series gives a per-day growth
   rate and a fitted level at the last day; the trend is projected
   exponentially over the next 30 days.
3. Twenty-one features per game (growth, fitted level, projected
   total versus the 100k bar, favorites share, session length, age,
   half-over-half momentum, acceleration, fit noise, coverage,
   platform drift, interactions, plus last-day level, last-three-day
   share, peak retention, second-half slope and log favorites) feed
   two models fitted offline on the public practice snapshots with
   my own trainer: a logistic breakout model and a ridge regression
   on the log of the final visit count from the reference outcomes.
   The final order is a rank ensemble, twice-weighted toward the
   logistic rank.
4. The platform drift -- the median week-over-week change of the
   established games (visits >= 25,000) -- gates the answer: in a
   strongly falling week the model answers an empty list, and the
   list length is capped by the drift band (2 / 4 / 10, tuned by
   grid search on the practice snapshots).

Input / output: the program reads the single .in file from
MAKEFUN_INPUT_DIR (falling back to /input) and writes the answer as
<stem>.out in MAKEFUN_OUTPUT_DIR (falling back to /output). When no
input directory holds a case it reads stdin and writes stdout.
Pure standard library, no network, deterministic.
"""

import json
import math
import os
import sys

BAR = 100000.0
ELIGIBLE_LIMIT = 25000
MAX_AGE_DAYS = 90

# Model constants, fitted offline on the twelve practice snapshots
# with my own trainer (/tmp trainer: gradient-descent logistic plus
# a ridge regression on log final visits from the reference
# outcomes, both over the unified 21-feature standardization below;
# the ensemble weights and per-band caps were grid-searched on the
# same snapshots and lifted the local mean score from 0.623 to
# 0.661, with the sponsor example still passing).
BIAS = -2.4670270070386904
WEIGHTS = [
    0.0912920954007298, 1.0012236572581408, 0.9991035256580463,
    0.42283652914484304, 0.21438967620978192, -0.21006401179975212,
    -0.31167998646899087, 0.5435181782046722, 1.5158055061307631,
    0.3374322905587793, -0.6055891187413496, 0.820251833619511,
    0.9111939808036392, -1.0655736848357547, 0.28004367674558867,
    -0.8690180386377058, 0.0, 0.0, 0.0, 0.0, 0.0,
]
RIDGE_BIAS = 4.024436475991426
RIDGE_WEIGHTS = [
    0.009404610941330323, 0.11822670013042359, 0.16201375107315644,
    -0.01009594612998866, 0.025363929064780556, 0.1442002365096402,
    0.023255939134944132, 0.09724482639113995, 0.26542885184653686,
    -0.06538285619554014, -0.17067999693056127, 0.2989834321427063,
    0.07107771684914241, -0.10510145720217753, 0.013222650863751111,
    -0.11170498377885806, 0.07741968574639224, 0.2831255975345331,
    -0.04576372845860694, 0.08094232379338852, 0.12110925550168697,
]
MEANS = [
    0.16405269173038448, 2.147404630191799, 0.11748405200009292,
    0.052800859780804364, 13.930866540164454, 3.433412067163414,
    1.1760863141616735, 1.8472893891372328, 2.217205510789487,
    0.11380485463900271, 0.6906587514027814, 0.7827324478178368,
    1.0078007478420992, 0.4080001914003009, 0.019517484413120085,
    2.841194951599584, 2.2358717183710692, 0.3851562805066913,
    0.6664190632122474, 0.2419300408512886, 2.094153424571998,
]
STDS = [
    0.2296403863239569, 0.6985450980702326, 1.683848496788553,
    0.030270373847298863, 7.823872132802045, 0.5875353236365033,
    0.47882486492818027, 2.986264950630754, 2.7209130199863965,
    0.6313354363756385, 0.7044967717179701, 0.326518610682211,
    0.14000560504546045, 0.6705275131093665, 0.06097115187656856,
    0.7277415008402036, 0.5332792237028136, 0.2865680668258398,
    0.20202063084491448, 0.4678065726800029, 0.6272184315854546,
]

DRIFT_EMPTY_BELOW = 0.88
# Per-drift-band list cap: falling, flat, rising.
BAND_CAPS = [2, 4, 10]


def median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return float(s[m]) if n % 2 else 0.5 * (s[m - 1] + s[m])


def clean_series(daily):
    nz = [v for v in daily if v > 0]
    if not nz:
        return [float(v) for v in daily], 0.0
    med = median(nz)
    out = []
    replaced = 0
    for v in daily:
        if med > 0 and v > 3.0 * med:
            out.append(med)
            replaced += 1
        else:
            out.append(float(v))
    return out, replaced / max(len(daily), 1)


def ols_slope(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0, (ys[0] if ys else 0.0), 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return 0.0, my, 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx
    a = my - b * mx
    var = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys)) / n
    return b, a, math.sqrt(var)


def platform_drift(games):
    ratios = []
    for g in games:
        if g.get("visits", 0) >= ELIGIBLE_LIMIT:
            d = g.get("daily_visits") or []
            h = len(d) // 2
            first = sum(d[:h])
            second = sum(d[h:])
            if first > 0:
                ratios.append(second / first)
    return median(ratios) if ratios else 1.0


def game_features(g, drift):
    daily = [float(v) for v in (g.get("daily_visits") or [])]
    n = len(daily)
    if n == 0:
        return None
    cleaned, spike_frac = clean_series(daily)
    logs = [math.log(v + 1.0) for v in cleaned]
    xs = list(range(n))
    b, a, resid_std = ols_slope(xs, logs)
    level_last = math.exp(a + b * (n - 1)) - 1.0
    if level_last < 0.0:
        level_last = 0.0
    bc = min(max(b, -0.3), 0.35)
    proj = 0.0
    lvl = level_last
    for _ in range(30):
        lvl *= math.exp(bc)
        proj += lvl
    visits = g.get("visits", 0)
    proj_total = visits + proj
    h = n // 2
    first_sum = sum(cleaned[:h]) + 1.0
    second_sum = sum(cleaned[h:]) + 1.0
    half_ratio = math.log(second_sum / first_sum)
    b1, _, _ = ols_slope(xs[:h], logs[:h])
    b2, _, _ = ols_slope(xs[h:], logs[h:])
    accel = b2 - b1
    mean_c = sum(cleaned) / n
    last_ratio = (cleaned[-1] / mean_c) if mean_c > 0 else 0.0
    coverage = sum(1 for v in daily if v > 0) / n
    fav_share = g.get("favorites", 0) / max(visits, 1)
    gap = max(BAR - visits, 0.0)
    days_needed = gap / max(level_last, 1.0)
    log_level = math.log10(level_last + 1.0)
    peak = max(cleaned) if cleaned else 0.0
    last3 = sum(cleaned[-3:]) / 3.0 if n >= 3 else mean_c
    last3_share = sum(cleaned[-3:]) / (sum(cleaned) + 1.0)
    peak_retention = (last3 / peak) if peak > 0 else 0.0
    return [
        b,
        log_level,
        math.log10(max(proj_total, 1.0) / BAR),
        fav_share,
        float(g.get("avg_session_min", 0.0)),
        math.log10(visits + 1.0),
        math.log10(max(g.get("days_since_release", 1), 1)),
        half_ratio,
        last_ratio,
        accel,
        resid_std,
        coverage,
        drift,
        b * log_level,
        spike_frac,
        math.log10(days_needed + 1.0),
        math.log10(cleaned[-1] + 1.0),
        last3_share,
        peak_retention,
        b2,
        math.log10(g.get("favorites", 0) + 1.0),
    ]


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def probability(feats):
    z = BIAS
    for j, w in enumerate(WEIGHTS):
        z += w * (feats[j] - MEANS[j]) / STDS[j]
    return sigmoid(z)


def ridge_score(feats):
    z = RIDGE_BIAS
    for j, w in enumerate(RIDGE_WEIGHTS):
        z += w * (feats[j] - MEANS[j]) / STDS[j]
    return z


def rank_games(snapshot):
    games = snapshot.get("games", [])
    drift = platform_drift(games)
    if drift < DRIFT_EMPTY_BELOW:
        return []
    if drift < 1.00:
        cap = BAND_CAPS[0]
    elif drift < 1.12:
        cap = BAND_CAPS[1]
    else:
        cap = BAND_CAPS[2]
    cand = []
    for g in games:
        visits = g.get("visits", 0)
        if visits >= ELIGIBLE_LIMIT:
            continue
        if g.get("days_since_release", 1) > MAX_AGE_DAYS:
            continue
        feats = game_features(g, drift)
        if feats is None:
            continue
        cand.append((g["id"], probability(feats), ridge_score(feats)))
    by_log = sorted(cand, key=lambda t: (-t[1], t[0]))
    by_ridge = sorted(cand, key=lambda t: (-t[2], t[0]))
    rank_log = {gid: i for i, (gid, _, _) in enumerate(by_log)}
    rank_ridge = {gid: i for i, (gid, _, _) in enumerate(by_ridge)}
    cand.sort(key=lambda t: (2 * rank_log[t[0]] + rank_ridge[t[0]],
                             t[0]))
    return [gid for gid, _, _ in cand[:cap]]


def solve(text):
    snapshot = json.loads(text)
    ranked = rank_games(snapshot)
    return json.dumps({"ranked": ranked}) + "\n"


def find_case(indir):
    if not indir or not os.path.isdir(indir):
        return None
    names = sorted(n for n in os.listdir(indir) if n.endswith(".in"))
    if not names:
        return None
    return os.path.join(indir, names[0])


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    case = find_case(in_dir)
    if case is not None:
        with open(case, "r", encoding="utf-8") as f:
            text = f.read()
        answer = solve(text)
        stem = os.path.splitext(os.path.basename(case))[0]
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(answer)
        return 0
    text = sys.stdin.read()
    if text.strip():
        sys.stdout.write(solve(text))
    return 0


if __name__ == "__main__":
    sys.exit(main())
