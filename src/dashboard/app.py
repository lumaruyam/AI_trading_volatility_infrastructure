"""
Volatility Infrastructure Dashboard — Streamlit app.

Loads data from the storage layer (StorageReader) and renders six panels:
  1. Vol Surface Heatmap
  2. IV Term Structure / Smile
  3. Greeks by Position
  4. Scenario PnL
  5. ATR Straddle Status          ← calls src/strategy/straddle.py
  6. UAM Gauge                    ← calls src/risk/uam.py

Run with:  streamlit run src/dashboard/app.py

No live IBKR connection required — all data comes from persisted Parquet
partitions written by the analytics pipeline.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from datetime import date
from pathlib import Path
from typing import Optional

from src.dashboard.plots import (
    build_straddle_summary,
    plot_greeks_by_position,
    plot_iv_term_structure,
    plot_scenario_pnl,
    plot_straddle_status,
    plot_uam_gauge,
    plot_vol_surface_heatmap,
)
from src.risk.models import PositionRisk, UAMResult
from src.risk.uam import compute_uam
from src.storage.reader import StorageReader


# ---------------------------------------------------------------------------
# Straddle position persistence
# ---------------------------------------------------------------------------

def save_straddle_position(
    position,
    storage_root: str,
    portfolio_id: str,
) -> None:
    """
    Persist a StraddlePosition (dataclass or dict) as JSON.
    Written to <storage_root>/positions/<portfolio_id>.json.
    Call this after open_straddle() or roll_straddle() so the dashboard
    can load and display the current position.
    """
    path = Path(storage_root) / "positions" / f"{portfolio_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = dataclasses.asdict(position) if dataclasses.is_dataclass(position) else dict(position)
    path.write_text(json.dumps(data, indent=2, default=str))


def load_straddle_position(
    storage_root: str,
    portfolio_id: str,
) -> Optional[dict]:
    """
    Load the persisted StraddlePosition dict from JSON.
    Returns None if no position file exists yet.
    The returned dict matches the shape expected by build_straddle_summary()
    and plot_straddle_status() in plots.py.
    """
    path = Path(storage_root) / "positions" / f"{portfolio_id}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


# ---------------------------------------------------------------------------
# UAM computation from stored analytics
# ---------------------------------------------------------------------------

def build_position_risks(
    pricing_rows: list[dict],
    snapshot_rows: list[dict],
    position_rows: list[dict],
    portfolio_id: str,
    multiplier: float = 10.0,
    underlying: str = "",
) -> list[PositionRisk]:
    """
    Assemble PositionRisk objects from pre-computed storage rows.

    pricing_rows  — from reader.read_pricing_results(): delta, gamma, vega, model_price …
    snapshot_rows — from reader.read_snapshots(): reference_spot, maturity_years …
    position_rows — from reader.read_positions(): contract_key → quantity mapping
                    (falls back to qty=1.0 per contract when table is empty)
    """
    # Reference spot: use the most recent snapshot that has a positive value.
    # Accept both "reference_spot" (analytics format) and "mid" (raw snapshot format).
    spot = 0.0
    for row in sorted(snapshot_rows, key=lambda r: float(r.get("snapshot_ts") or 0)):
        rs = row.get("reference_spot") or row.get("mid")
        if rs is not None and float(rs) > 0:
            spot = float(rs)
    if spot == 0.0:
        return []

    qty_map: dict[str, float] = {
        r["contract_key"]: float(r.get("quantity", 1.0))
        for r in position_rows
        if r.get("contract_key")
    }
    mat_map: dict[str, float] = {}
    for row in snapshot_rows:
        k = row.get("instrument_key") or row.get("contract_key")
        if k and row.get("maturity_years") is not None:
            mat_map[str(k)] = float(row["maturity_years"])

    risks: list[PositionRisk] = []
    for row in pricing_rows:
        if underlying and row.get("underlying") != underlying:
            continue
        key = str(row.get("contract_key") or "")
        if not key:
            continue

        qty = qty_map.get(key, 1.0)
        mat = mat_map.get(key, 1.0)
        fwd = float(row.get("forward_used") or spot)
        sigma = float(row.get("sigma_used") or 0.0)
        delta = float(row.get("delta") or 0.0)
        gamma = float(row.get("gamma") or 0.0)
        vega = float(row.get("vega_per_point") or 0.0)
        theta = float(row.get("theta_per_day") or 0.0)
        price = float(row.get("model_price") or 0.0)

        # Use stored dollar Greeks when available; fall back to formula
        d_gamma = float(row.get("dollar_gamma") or gamma * spot ** 2 * qty * multiplier)
        d_vega = float(row.get("dollar_vega") or vega * qty * multiplier)

        risks.append(PositionRisk(
            portfolio_id=portfolio_id,
            contract_key=key,
            underlying_symbol=str(row.get("underlying") or underlying),
            quantity=qty,
            multiplier=multiplier,
            snapshot_ts=float(row.get("snapshot_ts") or 0.0),
            spot=spot,
            forward=fwd,
            implied_vol=sigma,
            maturity_years=mat,
            model_price=price,
            market_value=price * qty * multiplier,
            delta=delta,
            gamma=gamma,
            vega_per_point=vega,
            theta_per_day=theta,
            dollar_delta=delta * spot * qty * multiplier,
            dollar_gamma=d_gamma,
            dollar_vega=d_vega,
        ))
    return risks


def compute_uam_from_storage(
    reader: StorageReader,
    trade_date: str,
    underlying: str,
    portfolio_id: str,
    uam_config: dict,
    multiplier: float = 10.0,
) -> Optional[UAMResult]:
    """
    Load pricing results + snapshots from storage, build PositionRisk objects,
    and call compute_uam() from src/risk/uam.py.
    Returns None when no pricing data is available for the date.
    """
    pricing_rows = reader.read_pricing_results(trade_date, underlying)
    snapshot_rows = reader.read_snapshots(trade_date, underlying)
    try:
        position_rows = reader.read_positions(trade_date, portfolio_id)
    except AttributeError:
        position_rows = []

    risks = build_position_risks(
        pricing_rows, snapshot_rows, position_rows,
        portfolio_id=portfolio_id,
        multiplier=multiplier,
        underlying=underlying,
    )
    if not risks:
        return None

    snapshot_ts = max(r.snapshot_ts for r in risks)
    return compute_uam(risks, uam_config, portfolio_id=portfolio_id,
                       snapshot_ts=snapshot_ts)


# ---------------------------------------------------------------------------
# Dashboard data loader
# ---------------------------------------------------------------------------

def load_dashboard_data(
    reader: StorageReader,
    trade_date: str,
    underlying: str,
    portfolio_id: str = "STRADDLE_PAPER",
    uam_config: Optional[dict] = None,
    multiplier: float = 10.0,
) -> dict:
    """
    Load all data required for the dashboard from the storage layer.
    Returns a dict; each key feeds one panel.
    No IBKR session or live connection needed.

    Straddle position is read from <storage_root>/positions/<portfolio_id>.json.
    UAM result is computed from stored pricing_results + market_state_snapshots.
    """
    surface_grid = reader.read_surface_grid(trade_date, underlying)
    iv_points = reader.read_iv_points(trade_date, underlying)
    snapshots = reader.read_snapshots(trade_date, underlying)
    surface_params = reader.read_surface_parameters(trade_date, underlying)
    forward_curve = reader.read_forward_curve(trade_date, underlying)
    pricing_results = reader.read_pricing_results(trade_date, underlying)
    scenario_results = reader.read_scenario_results(trade_date, underlying)

    straddle_position = load_straddle_position(
        str(reader.storage_root), portfolio_id
    )
    uam_result = compute_uam_from_storage(
        reader, trade_date, underlying,
        portfolio_id=portfolio_id,
        uam_config=uam_config or {},
        multiplier=multiplier,
    )

    return {
        "trade_date": trade_date,
        "underlying": underlying,
        "surface_grid": surface_grid,
        "iv_points": iv_points,
        "snapshots": snapshots,
        "surface_params": surface_params,
        "forward_curve": forward_curve,
        "pricing_results": pricing_results,
        "position_risks": [],       # built on demand in the Greeks tab
        "scenario_results": scenario_results,
        "straddle_position": straddle_position,
        "uam_result": uam_result,
    }


def make_sample_uam_result(portfolio_id: str = "STRADDLE_PAPER") -> dict:
    """Return a zero-value UAM dict for the no-data fallback display."""
    return {
        "portfolio_id": portfolio_id,
        "uam_ratio": 0.0,
        "margin_requirement": 0.0,
        "portfolio_gross_value": 0.0,
        "worst_case_pnl": 0.0,
        "scenario_pnls": {
            "up_vol_up": 0.0, "up_vol_dn": 0.0,
            "dn_vol_up": 0.0, "dn_vol_dn": 0.0,
        },
    }


def available_dates(reader: StorageReader) -> list[str]:
    """List trade dates for which surface_grid data exists."""
    return reader.list_partitions("analytics", "surface_grid")


def default_trade_date(reader: StorageReader) -> str:
    """Return the most recent available date, or today."""
    dates = available_dates(reader)
    return dates[-1] if dates else date.today().isoformat()


# ---------------------------------------------------------------------------
# Streamlit app entry point
# ---------------------------------------------------------------------------

def main() -> None:
    import streamlit as st

    st.set_page_config(
        page_title="Vol Infra Dashboard",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.title("Volatility Infrastructure Dashboard")

    # ------------------------------------------------------------------ #
    # Sidebar — storage root + controls                                   #
    # ------------------------------------------------------------------ #
    st.sidebar.header("Data Source")
    storage_root = st.sidebar.text_input(
        "Storage root", value="data", key="storage_root"
    )
    portfolio_id = st.sidebar.text_input(
        "Portfolio ID", value="STRADDLE_PAPER", key="portfolio_id"
    )
    config: dict = {}
    try:
        reader = StorageReader(storage_root, config)
        dates = available_dates(reader)
        default_date = dates[-1] if dates else date.today().isoformat()
    except Exception:
        reader = None
        dates = []
        default_date = date.today().isoformat()

    if dates:
        trade_date = st.sidebar.selectbox(
            "Trade date", options=list(reversed(dates)),
            index=0, key="trade_date"
        )
    else:
        trade_date = st.sidebar.text_input(
            "Trade date (YYYY-MM-DD)", value=default_date, key="trade_date_text"
        )
        st.sidebar.warning("No data found. Run `python3 scripts/seed_dashboard_data.py --days 5`")
    underlying = st.sidebar.text_input("Underlying", value="ESTX50")

    st.sidebar.markdown("---")
    st.sidebar.subheader("UAM Config")
    spot_shock = st.sidebar.slider("Spot shock %", 1, 20, 5) / 100
    vol_shock = st.sidebar.slider("Vol shock (pts)", 5, 40, 20) / 100
    uam_config = {"spot_shock_pct": spot_shock, "vol_shock_abs": vol_shock}

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Dashboard reads from persisted Parquet partitions. "
        "No live IBKR connection required."
    )
    if st.sidebar.button("Refresh"):
        st.rerun()

    # ------------------------------------------------------------------ #
    # Load data                                                           #
    # ------------------------------------------------------------------ #
    data: dict = {
        "trade_date": trade_date,
        "underlying": underlying,
        "surface_grid": [],
        "iv_points": [],
        "snapshots": [],
        "surface_params": [],
        "forward_curve": [],
        "pricing_results": [],
        "position_risks": [],
        "scenario_results": [],
        "straddle_position": None,
        "uam_result": None,
    }

    if reader is not None:
        try:
            data = load_dashboard_data(
                reader, trade_date, underlying,
                portfolio_id=portfolio_id,
                uam_config=uam_config,
            )
        except Exception as exc:
            st.error(f"Failed to load data from {storage_root}: {exc}")

    # ------------------------------------------------------------------ #
    # Tabs                                                                #
    # ------------------------------------------------------------------ #
    tab_surface, tab_smile, tab_greeks, tab_scenario, tab_straddle, tab_uam = st.tabs([
        "Vol Surface", "IV Smile", "Greeks", "Scenario PnL",
        "Straddle Status", "UAM Gauge",
    ])

    with tab_surface:
        st.subheader(f"Implied Vol Surface — {underlying} {trade_date}")
        fig = plot_vol_surface_heatmap(data["surface_grid"], underlying, trade_date)
        st.pyplot(fig)

    with tab_smile:
        st.subheader(f"IV Term Structure — {underlying} {trade_date}")
        fig = plot_iv_term_structure(data["iv_points"], underlying, trade_date)
        st.pyplot(fig)

    with tab_greeks:
        st.subheader("Dollar Greeks by Position")
        # Build position risks on demand if pricing data is available
        position_risks = data.get("position_risks") or []
        if not position_risks and data.get("pricing_results"):
            position_risks = build_position_risks(
                data["pricing_results"],
                data["snapshots"],
                [],
                portfolio_id=portfolio_id,
                underlying=underlying,
            )
        # plot_greeks_by_position expects dicts; convert PositionRisk dataclasses
        risk_dicts = [
            dataclasses.asdict(r) if dataclasses.is_dataclass(r) else r
            for r in position_risks
        ]
        fig = plot_greeks_by_position(risk_dicts, underlying)
        st.pyplot(fig)

    with tab_scenario:
        st.subheader("Scenario PnL")
        fig = plot_scenario_pnl(
            data["scenario_results"],
            title=f"Scenario PnL — {underlying} {trade_date}",
        )
        st.pyplot(fig)

    with tab_straddle:
        st.subheader("ATR Straddle Position Status")
        pos = data.get("straddle_position")
        if pos is None:
            st.info(
                "No straddle position file found at "
                f"`{storage_root}/positions/{portfolio_id}.json`. "
                "Run the strategy to open an initial position — it will be saved here."
            )
        else:
            summary = build_straddle_summary(pos, trade_date)
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("DTE", f"{summary['dte']} days")
            col2.metric("Total PnL", f"€{summary['total_pnl']:+,.0f}")
            col3.metric("Status", summary["status"])
            col4.metric("Strike", f"{summary['strike']:,.0f}")
            fig = plot_straddle_status(pos, trade_date)
            st.pyplot(fig)

    with tab_uam:
        st.subheader("UAM — Utilisation des Actifs Margés")
        uam = data.get("uam_result")
        if uam is None:
            st.info(
                "No pricing results found for this date — UAM cannot be computed. "
                "Run the EOD analytics pipeline first."
            )
            uam = make_sample_uam_result(portfolio_id)

        if isinstance(uam, dict):
            ratio = uam.get("uam_ratio", 0.0)
        else:
            ratio = getattr(uam, "uam_ratio", 0.0)

        colour = "normal" if ratio < 0.5 else ("off" if ratio < 1.0 else "inverse")
        st.metric("UAM Ratio", f"{ratio:.4f}", delta_color=colour)
        fig = plot_uam_gauge(uam)
        st.pyplot(fig)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
# Streamlit executes this module at top level on every script rerun.
# Guard: only call main() when streamlit's script-run context is active —
# prevents execution on plain `python -c "import app"` and during pytest.
def _running_under_streamlit() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx() is not None
    except Exception:
        return False

if _running_under_streamlit() and "pytest" not in sys.modules:
    main()
