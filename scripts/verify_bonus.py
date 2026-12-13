"""Verification for the bonus features: evidence-based assistant and what-if simulator.

Runs a fixed set of questions and scenarios, compares every answer with an
independent recomputation from the trained bundle, prints PASS/FAIL, and exits
with a non-zero code if anything disagrees.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.assistant import MiningAssistant  # noqa: E402
from src.whatif import PRESETS, WhatIfSimulator  # noqa: E402

CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    CHECKS.append((name, bool(condition), detail))
    mark = "PASS" if condition else "FAIL"
    print(f"[{mark}] {name}" + (f"  ({detail})" if detail else ""))


def main() -> int:
    bundle = joblib.load(ROOT / "models" / "bundle.joblib")
    history = pd.read_csv(ROOT / "data" / "processed" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "processed" / "test.csv")
    tuning = pd.read_csv(ROOT / "models" / "tuning.csv")
    assistant = MiningAssistant(bundle, history, tuning)

    print("\n== Assistant: answers must match the stored results ==")
    ans = assistant.answer("How many ratings are in the dataset?")
    eda = bundle["metrics"]["eda"]
    check("dataset size", f"{eda['n_ratings']:,}" in ans.text and str(eda["users"]) in ans.text,
          f"{eda['n_ratings']:,} ratings, {eda['users']} users")

    ans = assistant.answer("Which model has the best NDCG@10?")
    comp = pd.read_csv(ROOT / "models" / "model_comparison.csv")
    best = comp.loc[comp["ndcg@10"].idxmax()]
    check("best NDCG model", best["model"] in ans.text
          and f"{best['ndcg@10']:.4f}" in ans.text,
          f"{best['model']} {best['ndcg@10']:.4f}")

    ans = assistant.answer("Recommend 5 movies for user 1")
    expected = bundle["hybrid"].recommend(1, 5)["movieId"].astype(int).tolist()
    titles = bundle["movie_table"].set_index("movieId")["title"]
    expected_titles = [titles[m] for m in expected]
    got = ans.table["Title"].tolist() if ans.table is not None else []
    check("recommend 5 matches hybrid.recommend", got == expected_titles, f"{got}")

    ans = assistant.answer("Why is Shawshank Redemption recommended for user 1?")
    check("why: ranks Shawshank #1 with anchors",
          ans.intent == "why" and "ranks #1" in ans.text
          and ans.table is not None and len(ans.table) > 0,
          ans.text[:80])

    ans = assistant.answer("What segment is user 1 in?")
    cluster = int(bundle["clusters"].loc[1])
    segment = bundle["cluster_names"][cluster]
    check("segment of user 1", segment in ans.text, segment)

    ans = assistant.answer("How many movies are modelled?")
    modelled = bundle["metrics"]["catalogue"]["modelled_items"]
    check("modelled catalogue", f"{modelled:,}" in ans.text, f"{modelled:,}")

    ans = assistant.answer("Who directed Inception?")
    check("unknown question is refused, not invented",
          ans.intent == "unknown" and "will not guess" in ans.text)

    ans = assistant.answer("How does cold start perform?")
    bins = bundle["metrics"]["cold_start"]
    check("cold start bins from metrics",
          ans.table is not None and len(ans.table) == len(bins)
          and f"{bins[0]['ndcg']:.3f}" in ans.text,
          f"low {bins[0]['ndcg']:.3f} -> high {bins[-1]['ndcg']:.3f}")

    ans = assistant.answer("What does coverage mean?")
    check("coverage definition",
          ans.intent == "definition" and ans.text.startswith("COVERAGE")
          and "52.1%" in ans.text, ans.text[:90])

    ans = assistant.answer("How was the hybrid tuned?")
    hybrid_rows = tuning[tuning["model"] == "Hybrid"].dropna(subset=["ndcg@10"])
    top = hybrid_rows.loc[hybrid_rows["ndcg@10"].idxmax()]
    check("tuning text computed from tuning.csv",
          f"{top['ndcg@10']:.4f}" in ans.text and top["param"] in ans.text,
          f"{top['param']} {top['ndcg@10']:.4f}")

    print("\n== What-if: simulator must reproduce the model and react sensibly ==")
    sim = WhatIfSimulator(bundle, history, test)
    identity = sim.simulate(1, lam=bundle["hybrid"].lam, genre_weights={}, strength=1.0)
    hybrid_top = bundle["hybrid"].recommend(1, 10)["movieId"].astype(int).tolist()
    check("identity: defaults reproduce the hybrid ranking",
          identity.summary["overlap"] == 10
          and identity.base["movieId"].astype(int).tolist() == hybrid_top,
          f"overlap {identity.summary['overlap']}/10")

    rated = set(history.loc[history["userId"] == 1, "movieId"].astype(int))
    check("no already-rated movie is recommended",
          not rated & set(identity.modified["movieId"].astype(int)))

    for name, preset in PRESETS.items():
        result = sim.simulate(1, lam=preset["lam"], genre_weights=preset["genres"],
                              strength=preset["strength"])
        print(f"\n  scenario: {name}")
        print(f"    {result.interpretation[:220]}...")
        if name == "Ignore popularity":
            check("removing popularity lowers mean popularity",
                  result.summary["mean_pop_mod"] < result.summary["mean_pop_base"]
                  and result.summary["overlap"] < 10,
                  f"{result.summary['mean_pop_base']:.0f} -> "
                  f"{result.summary['mean_pop_mod']:.0f}, overlap {result.summary['overlap']}")
        if name in {"Action over romance", "Sci-Fi night"}:
            focus = "Action" if name.startswith("Action") else "Sci-Fi"
            shares = result.genre_share.set_index("Genre")
            grew = shares.loc[focus, "What-if share"] > shares.loc[focus, "Baseline share"]
            check(f"{focus} emphasis raises {focus} share",
                  grew, f"{shares.loc[focus, 'Baseline share']:.0%} -> "
                        f"{shares.loc[focus, 'What-if share']:.0%}")
        check(f"{name}: disclaimer present",
              "do not establish causation" in result.interpretation)

    failed = [name for name, ok, _ in CHECKS if not ok]
    print(f"\n{len(CHECKS) - len(failed)}/{len(CHECKS)} checks passed")
    if failed:
        print("FAILED:", "; ".join(failed))
        return 1
    print("All bonus checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
