# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/wahyunp26-source/undervisited-radar-20261204-r2/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/wahyunp26-source/undervisited-radar-20261204-r2/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Bounty: https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4

Given one snapshot of Roblox game records, this program ranks the
games under 25,000 total visits that are most likely to pass 100,000
visits within the next 30 days — surest first, at most ten of them.

## How it works

1. **Spike cleaning.** Each game's 14 daily visit counts are scanned
   for one-day spikes: any day above three times the median of the
   nonzero days is replaced by that median, so a single freak day
   cannot fake a growth trend.
2. **Trend fit and projection.** A log-linear regression over the
   cleaned series yields a per-day growth rate and a fitted level at
   the last day. The trend is projected exponentially over the next
   30 days and compared against the 100,000-visit bar.
3. **Two-model rank ensemble.** Twenty-one features per game —
   growth rate, fitted level, projected total versus the bar,
   favorites share, average session length, log visits, log age,
   second-half versus first-half momentum, last-day strength,
   acceleration, fit residual noise, nonzero-day coverage, platform
   drift, a growth×level interaction, the spike-replaced fraction,
   the days needed at the current level to close the gap to 100k,
   plus last-day level, last-three-day share, peak retention,
   second-half slope and log favorites — feed two models fitted
   offline on the twelve public practice snapshots with my own
   trainer: a gradient-descent logistic breakout model and a ridge
   regression on the log of the final visit count taken from the
   reference outcomes. The final order blends the two rankings,
   twice-weighted toward the logistic rank.
4. **Week-kind gating.** The platform drift (median week-over-week
   ratio of the established games, visits ≥ 25,000) reveals what
   kind of week the snapshot is. In a strongly falling week the
   program answers an empty list; otherwise the shortlist is capped
   by drift band (2 / 4 / 10), as tuned by grid search on the
   practice snapshots.

The program is pure Python 3.13 standard library, uses no network,
is fully deterministic (two runs produce byte-identical output), and
answers each snapshot in a few hundredths of a second.

## Run it

The grader harness passes one case per run through environment
variables:

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

The program reads the single `.in` file in the input directory and
writes `<same-stem>.out` in the output directory. Without those
variables it falls back to `/input` and `/output`, and if no case
file exists there it reads the snapshot from stdin and writes the
answer to stdout:

```sh
python3 main.py < snapshot.json
# {"ranked": ["g114"]}
```

---

Built for the [make.fun bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) — follow the leaderboard and rewards there.
