"""Script 05: Deploy & Rebalance My Strategy on an Interactive Brokers (IBKR) Paper Account.

Modes:
1. Dry-Run (default): Generates exact €100,000 (or live Paper NetLiquidation) rebalance orders
   without placing any trades, saving `reports/paper_trading/planned_orders_latest.csv`.
2. Execute (`--execute`): Connects to TWS (port 7497) or IB Gateway (port 4002), verifies the
   Paper Trading account (`DU*`), qualifies Borsa Italiana (`BVME`) contracts, and places orders.
3. Status (`--status`): Displays current IBKR Paper account cash, NetLiquidation, and holdings.

Usage:
    python scripts/05_execute_ibkr_paper.py --dry-run
    python scripts/05_execute_ibkr_paper.py --execute [--port 7497] [--order-type LMT]
    python scripts/05_execute_ibkr_paper.py --status [--port 7497]
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import pandas as pd

import config
from src.ibkr_trader import (
    IBKRPaperTrader,
    load_local_reference_prices,
    yahoo_to_ibkr_symbol,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")


def main():
    parser = argparse.ArgumentParser(description="Execute or simulate My Strategy on IBKR Paper Trading.")
    parser.add_argument("--execute", action="store_true", help="Actually submit orders to IBKR Paper Trading.")
    parser.add_argument("--dry-run", action="store_true", help="Compute and display rebalance orders without submitting (default).")
    parser.add_argument("--status", action="store_true", help="Print current IBKR Paper account summary and positions.")
    parser.add_argument("--capital", type=float, default=config.PAPER_ACCOUNT_CAPITAL_EUR, help="Fallback starting capital in EUR for offline dry-run (default: 100,000).")
    parser.add_argument("--host", type=str, default=config.IBKR_HOST, help="TWS / IB Gateway host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=config.IBKR_PORT, help="IBKR Paper port: 7497 (TWS) or 4002 (IB Gateway).")
    parser.add_argument("--client-id", type=int, default=config.IBKR_CLIENT_ID, help="IBKR API client ID.")
    parser.add_argument("--order-type", type=str, default="LMT", choices=["LMT", "MKT"], help="Order type (default: LMT with 35 bps collar).")
    args = parser.parse_args()

    portfolio_path = config.REPORTS_DIR / "current_portfolio.csv"
    if not portfolio_path.exists():
        print("Error: reports/current_portfolio.csv not found. Run `python scripts/03_run_strategy.py` first.")
        sys.exit(1)

    target_df = pd.read_csv(portfolio_path)
    target_tickers = target_df["ticker"].tolist()
    trader = IBKRPaperTrader(host=args.host, port=args.port, client_id=args.client_id)

    # Attempt IBKR connection when --status, --execute, or if TWS/Gateway happens to be running
    connected = False
    if args.status or args.execute:
        trader.connect()
        connected = True
    else:
        try:
            trader.connect(timeout=2.0)
            connected = True
        except Exception:
            connected = False

    try:
        if args.status:
            acct = trader.get_account_summary()
            pos = trader.get_current_positions()
            print("\n" + "=" * 80)
            print(f"IBKR PAPER ACCOUNT STATUS ({trader.account_id})")
            print("=" * 80)
            print(f"Net Liquidation Value: €{acct['NetLiquidation']:,.2f}")
            print(f"Total Cash (EUR):      €{acct['TotalCashValue']:,.2f}")
            print(f"Gross Position Value:  €{acct['GrossPositionValue']:,.2f}")
            if pos:
                pos_df = pd.DataFrame([
                    {"Symbol": sym, "Shares": sh, "Avg Cost (€)": round(cost, 4)}
                    for sym, (sh, cost) in sorted(pos.items())
                ])
                print("\nCurrent Open Positions:")
                print(pos_df.to_string(index=False))
            else:
                print("\nNo open equity positions.")
            return

        if connected:
            acct = trader.get_account_summary()
            equity_eur = acct["NetLiquidation"] if acct["NetLiquidation"] > 0 else args.capital
            current_positions = trader.get_current_positions()
            all_ytk = sorted(set(target_tickers) | {f"{sym}.MI" for sym in current_positions})
            contracts_map, live_prices = trader.qualify_and_price_contracts(all_ytk)
            ref_prices = {**load_local_reference_prices(all_ytk), **live_prices}
            mode_label = f"IBKR PAPER LIVE ({trader.account_id})"
        else:
            equity_eur = args.capital
            current_positions = {}
            contracts_map = {}
            ref_prices = load_local_reference_prices(target_tickers)
            mode_label = "OFFLINE DRY-RUN (TWS/IB Gateway not running)"

        orders_df = trader.compute_rebalance_orders(
            target_df=target_df,
            total_equity_eur=equity_eur,
            current_positions=current_positions,
            ref_prices=ref_prices,
        )

        print("\n" + "=" * 95)
        print(f"MY STRATEGY — PAPER TRADING REBALANCE PLAN [{mode_label}]")
        print(f"Portfolio Equity: €{equity_eur:,.2f} | Cash Buffer: {config.PAPER_CASH_BUFFER_PCT:.1%} | Target Stocks: {len(target_df)}")
        print("=" * 95)
        if orders_df.empty:
            print("Portfolio is already aligned with target weights. No orders required.")
            return

        print(orders_df.to_string(index=False))
        total_buy = orders_df.loc[orders_df["action"] == "BUY", "est_notional_eur"].sum()
        total_sell = orders_df.loc[orders_df["action"] == "SELL", "est_notional_eur"].sum()
        print("-" * 95)
        print(f"Planned Orders: {len(orders_df)} | Est. Total SELL: €{total_sell:,.2f} | Est. Total BUY: €{total_buy:,.2f}")

        planned_path = trader.orders_dir / "planned_orders_latest.csv"
        orders_df.to_csv(planned_path, index=False)
        print(f"Saved order plan to: {planned_path}")

        if args.execute:
            print("\nSubmitting orders to IBKR Paper Trading...")
            exec_df = trader.execute_orders(orders_df, contracts_map=contracts_map, order_type=args.order_type)
            print("\nOrder Submission Summary:")
            print(exec_df[["ibkr_symbol", "action", "order_qty", "limit_price_eur", "order_id", "ibkr_status"]].to_string(index=False))
        else:
            print("\n[DRY-RUN] No orders were sent. Run with `--execute` while TWS/IB Gateway Paper is open to submit.")
    finally:
        trader.disconnect()


if __name__ == "__main__":
    main()
