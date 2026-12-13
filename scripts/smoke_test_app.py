"""Headless smoke test for the Streamlit app (no browser needed).

Run:  python scripts/smoke_test_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    radios = at.radio
    assert len(radios) >= 2
    print("default mode:", radios[0].value, "| algorithm:", radios[1].value)
    assert len(at.dataframe) >= 1, "recommendation table missing"
    print("recommendation rows (hybrid):", len(at.dataframe[0].value))

    for algo in ["Item-based CF", "User-based CF", "SVD matrix factorization", "Genre content"]:
        at.radio[1].set_value(algo).run()
        assert not at.exception, at.exception
        assert len(at.dataframe) >= 1
        print(f"{algo}: {len(at.dataframe[0].value)} rows OK")

    at.radio[0].set_value("New user (cold start)").run()
    assert not at.exception, at.exception
    at.multiselect[0].set_value([260, 296, 1]).run()
    assert not at.exception, at.exception
    for slider in at.slider[:-1]:
        slider.set_value(5.0)
    at.run()
    assert not at.exception, at.exception
    assert len(at.dataframe) >= 1
    recs = at.dataframe[0].value
    print("cold start rows:", len(recs), "| genres:", recs["Genres"].iloc[0])
    assert recs["Why"].str.len().min() > 0

    print("SMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
