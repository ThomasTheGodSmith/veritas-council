"""Before/after report for the full 2016-2026 world-news dataset.

"Before" is the snapshot in data/snapshots/before_news_2016_2026/ (taken just before the re-run, when
world news had a gap from 2016-07 to 2021-04). "After" is the current models/ and results/.

Run:  uv run python scripts/compare_news_update.py      -> writes NEWS_UPDATE_COMPARISON.md

Only saved results are read; nothing is trained or tuned here.

The verdict rule (one rule everywhere): take the best baseline's score p on n decisions and its
95% margin m = 1.96 * sqrt(p(1-p)/n). A model "beats" the baseline if its score is above p + m,
"loses" if below p - m, otherwise it shows "no edge".
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

BEFORE = Path("data/snapshots/before_news_2016_2026")
OUT = Path("NEWS_UPDATE_COMPARISON.md")
PROGRAMS = {"DOW": "Main: the Dow + its companies", "DJI": "The Dow on its own", "AMD": "AMD", "JNJ": "Johnson & Johnson",
            "MOS": "Mosaic", "KO": "Coca-Cola", "CAT": "Caterpillar", "MSFT": "Microsoft", "GS": "Goldman Sachs",
            "HD": "Home Depot", "MRK": "Merck", "BA": "Boeing", "IBM": "IBM"}
ANALYSTS = ["momentum", "mean_reversion", "ml_forecaster", "risk_officer", "news_reaction", "pattern_oracle",
            "raw_reader", "market_regime", "macro", "dow_breadth", "devils_advocate", "council"]
BASELINES = ["always_buy", "previous_direction", "sma50_rule"]
BASE_NAMES = {"always_buy": '"always up"', "previous_direction": '"same as last 20 days"', "sma50_rule": "50-day average rule"}
MONEY_BASE = ["Always buy", "Random, same buy rate", "Always buy + stop-loss"]


def dirs(key: str, root: Path) -> tuple[Path, Path]:
    if key == "DOW":
        return root / "models", root / "results"
    return root / "models/scenarios" / key, root / "results/scenarios" / key


def now_dirs(key: str) -> tuple[Path, Path]:
    return (Path("models"), Path("results")) if key == "DOW" else (Path("models/scenarios") / key, Path("results/scenarios") / key)


def margin(p: float, n: float) -> float:
    return 1.96 * math.sqrt(p * (1 - p) / n)


def verdict(x: float, p: float, m: float) -> str:
    return "beats" if x > p + m else "loses" if x < p - m else "no edge"


def pct(x: float) -> str:
    return f"{x:.1%}"


def read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def direction_rows(key: str, csv: str, label: str) -> list[dict]:
    """Test-year direction accuracy, before and after, for one backtest file."""
    (_, rb), (_, ra) = dirs(key, BEFORE), now_dirs(key)
    if not (rb / csv).exists() or not (ra / csv).exists():
        return []
    b, a = pd.read_csv(rb / csv, index_col=0), pd.read_csv(ra / csv, index_col=0)
    rows = []
    for name in ANALYSTS:
        if name not in a.index or name not in b.index:
            continue
        n = a.loc[name, "n"]
        best_b = a.loc[BASELINES, "accuracy"].idxmax()
        p = a.loc[best_b, "accuracy"]
        m = margin(p, n)
        p_old, n_old = b.loc[BASELINES, "accuracy"].max(), b.loc[name, "n"]
        old, new = b.loc[name, "accuracy"], a.loc[name, "accuracy"]
        v_old, v_new = verdict(old, p_old, margin(p_old, n_old)), verdict(new, p, m)
        rows.append({"program": PROGRAMS[key], "set": label, "model": name, "n": int(n), "old": old, "new": new,
                     "baseline": BASE_NAMES[best_b], "p": p, "m": m, "v_old": v_old, "v_new": v_new})
    return rows


def validation_rows(key: str) -> list[dict]:
    """Validation-year (2016-2019) accuracy from track_records.json, against "always up" on the same rows."""
    (mb, _), (ma, _) = dirs(key, BEFORE), now_dirs(key)
    tb, ta = read_json(mb / "track_records.json"), read_json(ma / "track_records.json")
    vb, va = read_json(mb / "council_validation.json"), read_json(ma / "council_validation.json")
    if not (tb and ta and va):
        return []
    rows = []
    for name in ANALYSTS:
        if name not in ta or name not in tb:
            continue
        n = ta[name]["n"]
        p_new, p_old = va["base_rate_up"], (vb or va)["base_rate_up"]
        old, new = tb[name]["validation_accuracy"], ta[name]["validation_accuracy"]
        if name == "devils_advocate":   # it predicts "the majority is wrong", so always-up isn't its baseline
            continue
        p = max(p_new, 1 - p_new)
        m = margin(p, n)
        po = max(p_old, 1 - p_old)
        rows.append({"program": PROGRAMS[key], "model": name, "n": int(n), "old": old, "new": new, "p": p, "m": m,
                     "v_old": verdict(old, po, margin(po, tb[name]["n"])), "v_new": verdict(new, p, m)})
    return rows


def money_rows(key: str) -> list[dict]:
    (_, rb), (_, ra) = dirs(key, BEFORE), now_dirs(key)
    b, a = read_json(rb / "robust.json"), read_json(ra / "robust.json")
    if not (a and b):
        return []
    out = []
    for metric, best, label in [("S500_becomes", max, "S$500 became"), ("lost_over_50", min, "purchases that lost >S$50")]:
        rb_, ra_ = b["results"], a["results"]
        bb = best(MONEY_BASE, key=lambda k: ra_[k][metric]["mean"])
        cb_old = best(rb_[k][metric]["mean"] for k in MONEY_BASE)
        c_old, c_new = rb_["Council"][metric]["mean"], ra_["Council"][metric]["mean"]
        lo, hi = ra_["Council"][metric]["min"], ra_["Council"][metric]["max"]
        better = (lambda x, y: x > y) if best is max else (lambda x, y: x < y)
        out.append({"program": PROGRAMS[key], "metric": label, "old": c_old, "new": c_new, "range": (lo, hi),
                    "baseline": bb, "base": ra_[bb][metric]["mean"],
                    "base_range": (ra_[bb][metric]["min"], ra_[bb][metric]["max"]),
                    "w_old": "better" if better(c_old, cb_old) else "worse" if better(cb_old, c_old) else "equal",
                    "w_new": "better" if better(c_new, ra_[bb][metric]["mean"]) else
                    "worse" if better(ra_[bb][metric]["mean"], c_new) else "equal"})
    return out


def changed(a: str, b: str) -> str:
    return "same" if a == b else f"**{a} → {b}**"


def main() -> None:
    test = [r for k in PROGRAMS for r in direction_rows(k, "backtest_index.csv", "index")]
    test += direction_rows("DOW", "backtest_members.csv", "companies")
    val = [r for k in PROGRAMS for r in validation_rows(k)]
    money = [r for k in PROGRAMS for r in money_rows(k)]

    L = ["# Before and after the full 2016–2026 world-news dataset", "",
         "> This project is a prototype and is not financial advice.", "",
         "**What changed:** the world-news headlines (top 25 r/worldnews posts per Dow trading day) used to have a gap "
         "from 2016-07-02 to 2021-04-21. The new file `worldnews_djia_2016_2026.csv` (Arctic Shift archive, built in "
         "the Kaggle Combined_News_DJIA layout) fills it: 2,607 trading days from 2016-07-05 to 2026-11-13. Every "
         "program was re-run from scratch with the same code, splits and rules (train 1992–2019, validation "
         "2016–2019, test 2020–2026, split by date, never shuffled). Nothing else changed.", "",
         "**Before** = the snapshot taken just before the re-run (`data/snapshots/before_news_2016_2026/`). "
         "**After** = the current `models/` and `results/`.", "",
         "**Verdict rule:** take the best baseline's score p on n decisions and its 95% margin "
         "m = 1.96·√(p(1−p)/n). A model **beats** the baseline if its score is above p + m, **loses** if it is below "
         "p − m, and otherwise shows **no edge**.", ""]

    def dir_table(rows: list[dict], title: str, note: str) -> None:
        L.extend([f"## {title}", "", note, "",
                  "| Program | Model | Old | New | Best baseline (±95%) | Old verdict | New verdict | Changed? |",
                  "|---|---|---|---|---|---|---|---|"])
        for r in rows:
            r.setdefault("baseline", '"always up"')
            L.append(f"| {r['program']}{' (' + r['set'] + ')' if r.get('set') == 'companies' else ''} | {r['model']} | "
                     f"{pct(r['old'])} | {pct(r['new'])} | {r['baseline']} {pct(r['p'])} ± "
                     f"{r['m']:.1%} | {r['v_old']} | {r['v_new']} | {changed(r['v_old'], r['v_new'])} |")
        L.append("")

    dir_table([r for r in test if r["model"] == "news_reaction"], "1. The news analyst (the model the new data feeds)",
              "Test years 2020–2026, direction of the next 20 trading days, one decision every 5 trading days.")
    dir_table(test, "2. Every model, test years (2020–2026)",
              "The Devil's Advocate predicts when the majority is wrong, so its accuracy is naturally low; the "
              "verdict is shown for completeness.")
    dir_table(val, "3. Every model, validation years (2016–2019)",
              "Leave-one-year-out on the validation slice, the years the new data newly covers. The baseline is "
              "\"always up\" (or \"always down\" if that is commoner) on the same rows. n counts every row (all "
              "companies for the main council).")

    L.extend(["## 4. Money for the example user (S$500, max loss S$50), test years", "",
              "Average over 20 decision calendars; brackets show the worst to best calendar. With only 20 calendars "
              "(and no standard deviation saved) the range is shown in place of a ±95% margin.", "",
              "| Program | Measure | Council old | Council new (range) | Best baseline (range) | Old | New | Changed? |",
              "|---|---|---|---|---|---|---|---|"])
    for r in money:
        f = (lambda x: f"S${x:,.0f}") if r["metric"].startswith("S$") else (lambda x: f"{x:.1f}")
        L.append(f"| {r['program']} | {r['metric']} | {f(r['old'])} | {f(r['new'])} ({f(r['range'][0])}–{f(r['range'][1])}) | "
                 f"{r['baseline']}: {f(r['base'])} ({f(r['base_range'][0])}–{f(r['base_range'][1])}) | {r['w_old']} | "
                 f"{r['w_new']} | {changed(r['w_old'], r['w_new'])} |")
    L.append("")

    flips = [r for r in test + val if r["v_old"] != r["v_new"]]
    mflips = [r for r in money if r["w_old"] != r["w_new"]]
    moved = [r for r in test + val if abs(r["new"] - r["old"]) >= 0.005]
    L.extend(["## 5. Summary counts", "",
              f"- Direction results compared: {len(test)} test-year, {len(val)} validation-year.",
              f"- Verdicts that changed: {len(flips)} " + ("(" + "; ".join(
                  f"{r['program']} {r['model']} ({'validation' if 'set' not in r else 'test'}): {r['v_old']} → {r['v_new']}" for r in flips) + ")" if flips else "(none)") + ".",
              f"- Scores that moved by 0.5 points or more: {len(moved)}.",
              f"- Money results where the council's side of the baseline changed: {len(mflips)} " + ("(" + "; ".join(
                  f"{r['program']} {r['metric']}" for r in mflips) + ")" if mflips else "(none)") + ".",
              f"- Test-year models that beat their best baseline after the update: "
              f"{sum(r['v_new'] == 'beats' for r in test)} of {len(test)}.", "",
              "## 6. What this means", "", "**No conclusion changes.** Filling the news gap gave the news analyst about 840 more training days for "
              "the Dow (2016–2019) and gave the validation years world news for the first time, but it still never "
              "beats its best baseline anywhere. Most of its scores did not move at all, because on most stocks it "
              "still learns to say \"up\" every time, which ties \"always up\". Where it did move, it mostly got "
              "worse: Caterpillar fell 9 points on the test years (60.5% to 51.5%, now significantly below "
              "\"always up\"), and Caterpillar, Microsoft and Merck fell below \"always up\" on the validation "
              "years. The one improvement, IBM (47.7% to 57.9% on the test years), only lifts it from losing to "
              "tying. The council's decisions did not change: its tuned rule buys at every decision with the "
              "direction check off, and the risk models that set the amount and the stop do not read news, so every "
              "money result (S$500 growth and purchases that broke the S$50 limit) is identical for all 13 councils. "
              "The only 3 test-year results that beat a baseline (Boeing's ML Forecaster, Devil's Advocate and "
              "council) were already there and do not use news. The margins did not tighten either: the test years "
              "are still 2020–2026 with 342 decisions per council (10,051 for the companies), so the ±95% margin "
              "stays about ±5 points. The extra data added training years, not test days. Our honest reading is "
              "that daily world headlines carry no usable signal for 20-day direction in this setup, and the "
              "council's value remains in managing risk, not predicting direction.", ""])
    OUT.write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {OUT}: {len(test)} test rows, {len(val)} validation rows, {len(money)} money rows, "
          f"{len(flips)} verdict flips, {len(mflips)} money flips")


if __name__ == "__main__":
    main()
