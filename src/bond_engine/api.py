"""FastAPI REST service and static HTML UI for the bond pricing engine."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from bond_engine.batch import price_batch
from bond_engine.elasticity import (
    DemandObservation,
    convert_yield_demand_to_price,
    estimate_elasticity,
)
from bond_engine.pricer import callable_yields, price_from_yield, yield_from_price
from bond_engine.schedule import generate_schedule
from bond_engine.term_sheet import BondTermSheet
from bond_engine.types import BondEngineError

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(
    title="Yubi High-Precision Bond Pricing Engine",
    version="1.0.0",
    description="Deterministic Decimal + NumPy vectorized bond pricing and elasticity engine.",
)


@app.exception_handler(BondEngineError)
async def _domain_error_handler(_: Request, exc: BondEngineError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"error": type(exc).__name__, "detail": str(exc)})


class PriceRequest(BaseModel):
    term_sheet: BondTermSheet
    ytm: Decimal
    settlement_date: date | None = None
    valuation_date: date | None = None
    compounding_freq: int | None = None


class YieldRequest(BaseModel):
    term_sheet: BondTermSheet
    price: Decimal
    is_clean: bool = True
    settlement_date: date | None = None
    valuation_date: date | None = None
    compounding_freq: int | None = None


class DemandPointIn(BaseModel):
    value: float
    quantity: float


class ElasticityRequest(BaseModel):
    observations: list[DemandPointIn]
    space: Literal["price", "yield"] = "price"
    term_sheet: BondTermSheet | None = None
    settlement_date: date | None = None
    current_price: float | None = None


class BatchRequest(BaseModel):
    bonds: list[BondTermSheet]
    yields: list[float] = Field(min_length=0)
    settlement_date: date | None = None
    valuation_date: date | None = None


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.post("/schedule")
def post_schedule(ts: BondTermSheet) -> dict[str, object]:
    rows = generate_schedule(ts)
    return {
        "isin": ts.isin,
        "cache_key": ts.deterministic_key(),
        "periods": [
            {
                "period_index": r.period_index,
                "accrual_start": r.accrual_start.isoformat(),
                "accrual_end": r.accrual_end.isoformat(),
                "payment_date": r.payment_date.isoformat(),
                "year_fraction": float(r.year_fraction),
                "coupon_rate": float(r.coupon_rate),
                "coupon_amount": float(r.coupon_amount),
                "principal_amount": float(r.principal_amount),
                "total_cash_flow": float(r.total_cash_flow),
                "outstanding_notional": float(r.outstanding_notional),
            }
            for r in rows
        ],
    }


@app.post("/price")
def post_price(req: PriceRequest) -> dict[str, object]:
    res = price_from_yield(
        req.term_sheet,
        req.ytm,
        valuation_date=req.valuation_date,
        settlement_date=req.settlement_date,
        compounding_freq=req.compounding_freq,
    )
    return {
        "isin": res.isin,
        "settlement_date": res.settlement_date.isoformat(),
        "yield_to_maturity": float(res.yield_to_maturity),
        "clean_price": float(res.clean_price),
        "dirty_price": float(res.dirty_price),
        "accrued_interest": float(res.accrued_interest),
        "macaulay_duration": float(res.macaulay_duration),
        "modified_duration": float(res.modified_duration),
        "convexity": float(res.convexity),
        "dv01": float(res.dv01),
        "is_ex_coupon": res.is_ex_coupon,
    }


@app.post("/yield")
def post_yield(req: YieldRequest) -> dict[str, object]:
    ytm = yield_from_price(
        req.term_sheet,
        req.price,
        is_clean=req.is_clean,
        valuation_date=req.valuation_date,
        settlement_date=req.settlement_date,
        compounding_freq=req.compounding_freq,
    )
    cy = callable_yields(
        req.term_sheet,
        req.price,
        valuation_date=req.valuation_date,
        settlement_date=req.settlement_date,
        compounding_freq=req.compounding_freq,
    )
    return {
        "isin": req.term_sheet.isin,
        "ytm": float(ytm),
        "ytc": float(cy.ytc) if cy.ytc is not None else None,
        "ytp": float(cy.ytp) if cy.ytp is not None else None,
        "ytw": float(cy.ytw),
    }


@app.post("/elasticity")
def post_elasticity(req: ElasticityRequest) -> dict[str, object]:
    obs = [DemandObservation(value=o.value, quantity=o.quantity) for o in req.observations]
    if req.space == "yield":
        if req.term_sheet is None or req.settlement_date is None:
            return JSONResponse(  # type: ignore[return-value]
                status_code=422,
                content={"error": "InvalidRequest", "detail": "yield-space elasticity requires term_sheet and settlement_date"},
            )
        obs = convert_yield_demand_to_price(
            obs, req.term_sheet, settlement_date=req.settlement_date
        )
    rep = estimate_elasticity(obs, current_price=req.current_price)
    return {
        "status": rep.status,
        "reasons": list(rep.reasons),
        "n_observations": rep.n_observations,
        "elasticity": rep.elasticity,
        "ci_low": rep.ci_low,
        "ci_high": rep.ci_high,
        "arc_elasticity": rep.arc_elasticity,
        "r_squared": rep.r_squared,
        "regime": rep.regime,
        "current_price": rep.current_price,
        "revenue_maximizing_price": rep.revenue_maximizing_price,
        "elasticity_at_rev_max": rep.elasticity_at_rev_max,
        "proceeds_sensitivity_1pct": rep.proceeds_sensitivity_1pct,
        "price_points": [{"price": o.value, "quantity": o.quantity} for o in obs],
    }


@app.post("/batch")
def post_batch(req: BatchRequest) -> dict[str, object]:
    res = price_batch(
        req.bonds,
        req.yields,
        settlement_date=req.settlement_date,
        valuation_date=req.valuation_date,
    )
    return {
        "count": len(res.isins),
        "output_hash": res.output_hash(),
        "results": [
            {
                "isin": res.isins[i],
                "clean_price": float(res.clean_prices[i]),
                "dirty_price": float(res.dirty_prices[i]),
                "accrued_interest": float(res.accrued_interests[i]),
                "modified_duration": float(res.modified_durations[i]),
                "convexity": float(res.convexities[i]),
                "dv01": float(res.dv01s[i]),
            }
            for i in range(len(res.isins))
        ],
    }
