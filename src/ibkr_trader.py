"""Interactive Brokers (IBKR) Paper Trading Execution Engine for Italian Equities (BVME).

Translates `reports/current_portfolio.csv` target weights into executable Borsa Italiana
(`BVME`) orders via `ib_async`, with strict Paper-Account (`DU*`) safety validation,
integer share sizing, cash buffer protection, and limit-order slippage collars.
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import config

logger = logging.getLogger(__name__)


def yahoo_to_ibkr_symbol(yahoo_ticker: str) -> str:
    """Converts a Yahoo Finance `.MI` ticker to its Borsa Italiana (`BVME`) root symbol."""
    return yahoo_ticker.replace(".MI", "").strip().upper()


def round_to_tick_size(price: float) -> float:
    """Rounds a EUR limit price to standard Borsa Italiana tick increments."""
    if price <= 0 or np.isnan(price):
        return 0.0
    if price < 1.0:
        tick = 0.001
    elif price < 5.0:
        tick = 0.005
    elif price < 20.0:
        tick = 0.01
    elif price < 50.0:
        tick = 0.02
    else:
        tick = 0.05
    return round(round(price / tick) * tick, 4)


def load_local_reference_prices(tickers: List[str]) -> Dict[str, float]:
    """Loads the most recent closing price from `data/raw/prices/*.parquet` for each ticker."""
    prices: Dict[str, float] = {}
    for tk in tickers:
        p_file = config.PRICES_DIR / f"{tk}.parquet"
        if p_file.exists():
            try:
                df = pd.read_parquet(p_file)
                col = "Close" if "Close" in df.columns else "Adj Close"
                s = df[col].dropna()
                if not s.empty:
                    prices[tk] = float(s.iloc[-1])
            except Exception:
                pass
    return prices


class IBKRPaperTrader:
    """Manages connection, contract qualification, position diffing, and order routing to IBKR Paper."""

    def __init__(
        self,
        host: str = config.IBKR_HOST,
        port: int = config.IBKR_PORT,
        client_id: int = config.IBKR_CLIENT_ID,
        cash_buffer_pct: float = config.PAPER_CASH_BUFFER_PCT,
        min_trade_eur: float = config.MIN_REBALANCE_TRADE_EUR,
        slippage_bps: float = config.LIMIT_ORDER_SLIPPAGE_BPS,
    ):
        self.host = host
        self.port = port
        self.client_id = client_id
        self.cash_buffer_pct = cash_buffer_pct
        self.min_trade_eur = min_trade_eur
        self.slippage_bps = slippage_bps
        self.ib = None
        self.account_id: Optional[str] = None

        self.orders_dir = config.REPORTS_DIR / "paper_trading"
        self.orders_dir.mkdir(parents=True, exist_ok=True)

    def connect(self, timeout: float = 10.0) -> str:
        """Connects to TWS / IB Gateway and verifies the account is a Paper Trading account (`DU*`)."""
        from ib_async import IB

        self.ib = IB()
        self.ib.connect(self.host, self.port, clientId=self.client_id, timeout=timeout)
        accounts = self.ib.managedAccounts()
        if not accounts:
            self.disconnect()
            raise RuntimeError("Connected to IBKR, but no managed accounts were returned.")

        self.account_id = accounts[0]
        # Safety guardrail: IBKR Paper accounts always start with 'DU' (or 'DF' for advisor paper)
        if not (self.account_id.startswith("DU") or self.account_id.startswith("DF")):
            self.disconnect()
            raise PermissionError(
                f"SAFETY ABORT: Account '{self.account_id}' does NOT appear to be a Paper Trading account "
                "(expected 'DU*' prefix). Refusing to proceed to protect live capital."
            )

        logger.info(f"Connected to IBKR Paper Trading Account: {self.account_id} ({self.host}:{self.port})")
        return self.account_id

    def disconnect(self) -> None:
        """Cleanly disconnects from TWS / IB Gateway."""
        if self.ib is not None and self.ib.isConnected():
            self.ib.disconnect()

    def get_account_summary(self) -> Dict[str, float]:
        """Fetches NetLiquidation, TotalCashValue, and GrossPositionValue in EUR."""
        summary = {"NetLiquidation": 0.0, "TotalCashValue": 0.0, "GrossPositionValue": 0.0}
        for item in self.ib.accountSummary(self.account_id):
            if item.tag in summary and item.currency in ("EUR", "BASE", ""):
                try:
                    summary[item.tag] = float(item.value)
                except ValueError:
                    pass
        return summary

    def get_current_positions(self) -> Dict[str, Tuple[int, float]]:
        """Returns current holdings as `{ibkr_symbol: (shares, avg_cost)}`."""
        positions: Dict[str, Tuple[int, float]] = {}
        for pos in self.ib.positions(self.account_id):
            if pos.contract.secType == "STK" and pos.position != 0:
                sym = pos.contract.symbol.upper()
                positions[sym] = (int(round(pos.position)), float(pos.avgCost))
        return positions

    def qualify_and_price_contracts(self, yahoo_tickers: List[str]) -> Tuple[Dict[str, object], Dict[str, float]]:
        """Qualifies IBKR `Stock(..., 'SMART', 'EUR', primaryExchange='BVME')` contracts and fetches prices."""
        from ib_async import Stock

        contracts_map: Dict[str, object] = {}
        raw_contracts = []
        tk_by_sym: Dict[str, str] = {}

        for tk in yahoo_tickers:
            sym = yahoo_to_ibkr_symbol(tk)
            c = Stock(symbol=sym, exchange="SMART", currency="EUR", primaryExchange="BVME")
            raw_contracts.append(c)
            tk_by_sym[sym] = tk

        qualified = self.ib.qualifyContracts(*raw_contracts)
        for qc in qualified:
            if qc and qc.conId:
                ytk = tk_by_sym.get(qc.symbol.upper(), f"{qc.symbol.upper()}.MI")
                contracts_map[ytk] = qc

        # Request market data snapshots (delayed/frozen fallback enabled if live subscription missing)
        self.ib.reqMarketDataType(3)  # 3 = Delayed, 4 = Delayed-Frozen
        live_prices: Dict[str, float] = {}
        if contracts_map:
            tickers_data = self.ib.reqTickers(*list(contracts_map.values()))
            for t_obj in tickers_data:
                ytk = tk_by_sym.get(t_obj.contract.symbol.upper(), f"{t_obj.contract.symbol.upper()}.MI")
                px = t_obj.marketPrice()
                if px is not None and not np.isnan(px) and px > 0:
                    live_prices[ytk] = float(px)
                elif t_obj.close is not None and not np.isnan(t_obj.close) and t_obj.close > 0:
                    live_prices[ytk] = float(t_obj.close)

        return contracts_map, live_prices

    def compute_rebalance_orders(
        self,
        target_df: pd.DataFrame,
        total_equity_eur: float,
        current_positions: Dict[str, Tuple[int, float]],
        ref_prices: Dict[str, float],
    ) -> pd.DataFrame:
        """Computes exact integer share SELL and BUY orders to reach target equal weights."""
        investable_eur = total_equity_eur * (1.0 - self.cash_buffer_pct)
        target_by_sym: Dict[str, dict] = {}

        for _, row in target_df.iterrows():
            ytk = str(row["ticker"])
            sym = yahoo_to_ibkr_symbol(ytk)
            target_by_sym[sym] = {
                "yahoo_ticker": ytk,
                "ibkr_symbol": sym,
                "company_name": str(row.get("company_name", sym)),
                "target_weight": float(row["weight"]),
            }

        all_syms = sorted(set(target_by_sym.keys()) | set(current_positions.keys()))
        orders = []

        for sym in all_syms:
            cur_shares, avg_cost = current_positions.get(sym, (0, 0.0))
            info = target_by_sym.get(sym, {
                "yahoo_ticker": f"{sym}.MI",
                "ibkr_symbol": sym,
                "company_name": sym,
                "target_weight": 0.0,
            })
            ytk = info["yahoo_ticker"]
            px = ref_prices.get(ytk, avg_cost)
            if not px or px <= 0 or np.isnan(px):
                logger.warning(f"Skipping {ytk}: no valid reference price available.")
                continue

            target_eur = investable_eur * info["target_weight"]
            target_shares = int(target_eur // px) if info["target_weight"] > 0 else 0
            delta_shares = target_shares - cur_shares
            trade_value_eur = abs(delta_shares) * px

            if delta_shares == 0:
                continue
            # Always allow full exit of non-target positions; filter small trims/adds below min_trade_eur
            if info["target_weight"] > 0 and trade_value_eur < self.min_trade_eur:
                continue

            action = "BUY" if delta_shares > 0 else "SELL"
            slip = self.slippage_bps / 10_000.0
            raw_limit = px * (1.0 + slip) if action == "BUY" else px * (1.0 - slip)
            limit_price = round_to_tick_size(raw_limit)

            orders.append({
                "yahoo_ticker": ytk,
                "ibkr_symbol": sym,
                "company_name": info["company_name"],
                "action": action,
                "current_shares": cur_shares,
                "target_shares": target_shares,
                "order_qty": abs(delta_shares),
                "ref_price_eur": round(px, 4),
                "limit_price_eur": limit_price,
                "est_notional_eur": round(trade_value_eur, 2),
                "target_weight_pct": round(info["target_weight"] * 100.0, 2),
            })

        orders_df = pd.DataFrame(orders)
        if not orders_df.empty:
            # Execute SELLs before BUYs so freed EUR cash is available
            orders_df["_sort"] = orders_df["action"].map({"SELL": 0, "BUY": 1})
            orders_df = orders_df.sort_values(["_sort", "est_notional_eur"], ascending=[True, False]).drop(columns=["_sort"]).reset_index(drop=True)
        return orders_df

    def execute_orders(
        self,
        orders_df: pd.DataFrame,
        contracts_map: Dict[str, object],
        order_type: str = "LMT",
        tif: str = "DAY",
    ) -> pd.DataFrame:
        """Submits planned orders to IBKR Paper Trading and logs execution status."""
        from ib_async import LimitOrder, MarketOrder

        if orders_df.empty:
            logger.info("No rebalance orders to submit.")
            return orders_df

        exec_records = []
        for _, row in orders_df.iterrows():
            ytk = row["yahoo_ticker"]
            contract = contracts_map.get(ytk)
            if contract is None:
                logger.warning(f"Contract not qualified on IBKR BVME for {ytk}; skipping order.")
                exec_records.append({**row.to_dict(), "ibkr_status": "SKIPPED_NO_CONTRACT", "order_id": None})
                continue

            if order_type.upper() == "MKT":
                order = MarketOrder(row["action"], int(row["order_qty"]), tif=tif)
            else:
                order = LimitOrder(row["action"], int(row["order_qty"]), float(row["limit_price_eur"]), tif=tif)

            trade = self.ib.placeOrder(contract, order)
            self.ib.sleep(0.25)
            exec_records.append({
                **row.to_dict(),
                "order_type": order_type.upper(),
                "tif": tif,
                "order_id": trade.order.orderId,
                "ibkr_status": trade.orderStatus.status,
            })

        # Wait briefly for immediate fills / acknowledgements
        self.ib.sleep(2.0)
        res_df = pd.DataFrame(exec_records)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = self.orders_dir / f"executed_orders_{ts}.csv"
        res_df.to_csv(out_path, index=False)
        logger.info(f"Execution log saved to {out_path}")
        return res_df
