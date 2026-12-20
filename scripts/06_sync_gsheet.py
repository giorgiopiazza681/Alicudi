"""Script 06: Sync Current Strategy Portfolio & Initial Paper Trades to Google Sheets.

Populates the Google Sheet (`config.GSHEET_PAPER_ID`) with:
- Tab `Portfolio`: Col A = Company Name, Col B = Google Ticker (BIT:...), Col C = Yahoo Ticker,
  live GOOGLEFINANCE prices, dynamic cash/equity/P&L formulas, and Next Rebalance Date.
- Tab `Trades & Rebalances`: Initial entry trades with 20 bps simulated commissions.
- Tab `Dividends & Cash`: Dividend & withholding tax ledger.

Usage:
    python scripts/06_sync_gsheet.py [--date 2026-12-20] [--next-rebalance 2027-03-31]
"""

import argparse
import subprocess
import sys
from datetime import date
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import pandas as pd

import config


def run_gsheets(args_list: list) -> None:
    cmd = ["gsheets"] + args_list
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser(description="Sync Alicudi Paper Portfolio to Google Sheets.")
    parser.add_argument("--date", type=str, default=date.today().strftime("%Y-%m-%d"), help="Trade/start date (YYYY-MM-DD).")
    parser.add_argument("--next-rebalance", type=str, default="2027-03-31", help="Next quarterly rebalance date (YYYY-MM-DD).")
    parser.add_argument("--csv-only", action="store_true", help="Generate temporary CSVs without invoking gsheets CLI.")
    args = parser.parse_args()

    sheet_id = config.GSHEET_PAPER_ID
    orders = pd.read_csv(config.REPORTS_DIR / "paper_trading" / "planned_orders_latest.csv")
    port = pd.read_csv(config.REPORTS_DIR / "current_portfolio.csv")
    sector_map = dict(zip(port["ticker"], port["sector"]))

    tmp_dir = config.REPORTS_DIR / "paper_trading"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    port_csv = tmp_dir / "_tmp_gsheet_portfolio.csv"
    trades_csv = tmp_dir / "_tmp_gsheet_trades.csv"

    # Build Portfolio tab (Col A = Company Name, Col B = Google Ticker, Col C = Yahoo Ticker)
    rows = [
        ["Alicudi - My Strategy Paper Portfolio (EUR 100k)", "", "", "", "", "", "", "", "", "", "", "", ""],
        [
            "Starting Capital (EUR)", config.PAPER_ACCOUNT_CAPITAL_EUR,
            "Invested Value (EUR)", "=SUM(H8:H22)",
            "Cash Balance (EUR)", "=B2+SUM('Trades & Rebalances'!H2:H500)+SUM('Dividends & Cash'!E2:E500)",
            "", "", "", "", "", "", ""
        ],
        [
            "Total Equity (EUR)", "=D2+F2",
            "Total PnL (EUR)", "=B3-B2",
            "Total Return %", "=(B3/B2)-1",
            "", "", "", "", "", "", ""
        ],
        [
            "FTSE MIB Index (INDEXBIT:FTSEMIB)", '=GOOGLEFINANCE("INDEXBIT:FTSEMIB")',
            "Simulation Start Date", args.date,
            "Next Rebalance Date", args.next_rebalance,
            "Target Weight / Stock", "=1/15", "", "", "", "", ""
        ],
        ["", "", "", "", "", "", "", "", "", "", "", "", ""],
        ["CURRENT HOLDINGS (15 EQUAL-WEIGHTED ITALIAN SMALL & MID CAPS <= EUR 1.0B)", "", "", "", "", "", "", "", "", "", "", "", ""],
        [
            "Company Name", "Google Ticker", "Yahoo Ticker", "Sector", "Shares",
            "Avg Cost (EUR)", "Live Price (EUR)", "Market Value (EUR)",
            "Unrealized PnL (EUR)", "PnL %", "Current Weight %", "Target Weight %", "Drift vs Target %"
        ],
    ]

    for idx, r in orders.iterrows():
        rn = 8 + idx
        ytk = r["yahoo_ticker"]
        gtik = "BIT:" + r["ibkr_symbol"]
        sec = sector_map.get(ytk, "")
        sh = int(r["target_shares"])
        px = float(r["ref_price_eur"])
        rows.append([
            r["company_name"], gtik, ytk, sec, sh, px,
            f'=IFERROR(GOOGLEFINANCE(B{rn},"price"), F{rn})',
            f"=E{rn}*G{rn}",
            f"=H{rn}-(E{rn}*F{rn})",
            f"=(G{rn}/F{rn})-1",
            f"=H{rn}/$B$3",
            "=1/15",
            f"=K{rn}-L{rn}",
        ])

    rows.append([
        "TOTAL", "", "", "", "=SUM(E8:E22)", "", "", "=SUM(H8:H22)", "=SUM(I8:I22)",
        "=I23/SUMPRODUCT(E8:E22,F8:F22)", "=SUM(K8:K22)", "=SUM(L8:L22)", "=SUM(M8:M22)"
    ])

    pd.DataFrame(rows).to_csv(port_csv, index=False, header=False)

    # Build Trades & Rebalances tab
    trade_rows = []
    for idx, r in orders.iterrows():
        rn = 2 + idx
        trade_rows.append({
            "Date": args.date,
            "Company Name": r["company_name"],
            "Symbol": r["ibkr_symbol"],
            "Yahoo Ticker": r["yahoo_ticker"],
            "Action": r["action"],
            "Shares": int(r["order_qty"]),
            "Exec Price (EUR)": float(r["ref_price_eur"]),
            "Net Cash Impact (EUR)": f'=IF(E{rn}="BUY", -(F{rn}*G{rn})-I{rn}, (F{rn}*G{rn})-I{rn})',
            "Commission 20bps (EUR)": f"=ROUND(F{rn}*G{rn}*0.0020, 2)",
            "Notes": "Initial Paper Portfolio Entry (15 Equal Weight)",
        })
    pd.DataFrame(trade_rows).to_csv(trades_csv, index=False)

    if args.csv_only:
        print(f"Generated CSVs: {port_csv} and {trades_csv}")
        return

    # Push to Google Sheets
    run_gsheets(["mutate", "import-csv", sheet_id, str(port_csv), "--sheet", "Portfolio"])
    run_gsheets(["mutate", "import-csv", sheet_id, str(trades_csv), "--sheet", "Trades & Rebalances"])

    # Format headers and autosize
    run_gsheets(["mutate", "format", sheet_id, "--sheet-id", "0", "--start-row", "0", "--end-row", "1", "--start-col", "0", "--end-col", "13", "--bold", "--bg-color", "#1F4E78", "--fg-color", "#FFFFFF"])
    run_gsheets(["mutate", "format", sheet_id, "--sheet-id", "0", "--start-row", "6", "--end-row", "7", "--start-col", "0", "--end-col", "13", "--bold", "--bg-color", "#1F4E78", "--fg-color", "#FFFFFF"])
    run_gsheets(["mutate", "format", sheet_id, "--sheet-id", "0", "--start-row", "22", "--end-row", "23", "--start-col", "0", "--end-col", "13", "--bold", "--bg-color", "#EAEAEA"])
    run_gsheets(["mutate", "format", sheet_id, "--sheet-id", "230713709", "--start-row", "0", "--end-row", "1", "--start-col", "0", "--end-col", "10", "--bold", "--bg-color", "#1F4E78", "--fg-color", "#FFFFFF"])
    run_gsheets(["mutate", "autosize", sheet_id, "--sheet-id", "0", "--start-col", "0", "--end-col", "13"])
    run_gsheets(["mutate", "autosize", sheet_id, "--sheet-id", "230713709", "--start-col", "0", "--end-col", "10"])

    # Clean up temporary CSVs
    port_csv.unlink(missing_ok=True)
    trades_csv.unlink(missing_ok=True)
    print(f"Google Sheet updated successfully: https://docs.google.com/spreadsheets/d/{sheet_id}/edit")


if __name__ == "__main__":
    main()
