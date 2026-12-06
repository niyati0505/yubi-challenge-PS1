"""Tests for FastAPI REST endpoints and CLI demo execution."""

from pathlib import Path

from fastapi.testclient import TestClient

from bond_engine.api import app
from bond_engine.cli import run_demo

client = TestClient(app)

SAMPLE_TS = {
    "isin": "IN0020230085",
    "face_value": "100",
    "issue_date": "2023-08-14",
    "maturity_date": "2028-08-14",
    "coupon_type": "fixed",
    "coupon_rate": "0.0718",
    "frequency": "semi",
    "day_count": "ACT/365F",
    "holiday_calendar": "INDIA_RBI_NSE",
}


def test_health_and_ui() -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}

    ui = client.get("/")
    assert ui.status_code == 200
    assert "Yubi High-Precision Bond Pricing Engine" in ui.text


def test_schedule_price_yield_roundtrip() -> None:
    s_res = client.post("/schedule", json=SAMPLE_TS)
    assert s_res.status_code == 200
    assert len(s_res.json()["periods"]) == 10

    p_res = client.post(
        "/price",
        json={"term_sheet": SAMPLE_TS, "ytm": "0.0705", "settlement_date": "2025-04-16"},
    )
    assert p_res.status_code == 200
    clean = p_res.json()["clean_price"]

    y_res = client.post(
        "/yield",
        json={"term_sheet": SAMPLE_TS, "price": str(clean), "is_clean": True, "settlement_date": "2025-04-16"},
    )
    assert y_res.status_code == 200
    assert abs(y_res.json()["ytm"] - 0.0705) < 1e-9


def test_elasticity_and_batch_endpoints() -> None:
    e_res = client.post(
        "/elasticity",
        json={
            "space": "price",
            "observations": [
                {"value": 96.0, "quantity": 1150000},
                {"value": 98.0, "quantity": 1060000},
                {"value": 100.0, "quantity": 1000000},
                {"value": 102.0, "quantity": 945000},
                {"value": 104.0, "quantity": 890000},
            ],
        },
    )
    assert e_res.status_code == 200
    assert e_res.json()["status"] == "ok"
    assert e_res.json()["elasticity"] < -1.0

    b_res = client.post(
        "/batch",
        json={
            "bonds": [SAMPLE_TS, SAMPLE_TS],
            "yields": [0.0705, 0.0750],
            "settlement_date": "2025-04-16",
        },
    )
    assert b_res.status_code == 200
    assert b_res.json()["count"] == 2
    assert b_res.json()["results"][0]["clean_price"] > b_res.json()["results"][1]["clean_price"]


def test_error_handling_and_cli_demo(tmp_path: Path) -> None:
    bad = client.post(
        "/price",
        json={"term_sheet": SAMPLE_TS, "ytm": "0.07", "settlement_date": "2029-01-01"},
    )
    assert bad.status_code == 422

    run_demo(tmp_path)
    assert (tmp_path / "pricing_summary.json").exists()
    assert (tmp_path / "sample_schedule.csv").exists()
    assert (tmp_path / "elasticity_report.json").exists()
    assert (tmp_path / "batch_summary.json").exists()
