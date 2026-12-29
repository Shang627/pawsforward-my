"""Aggregates collected anonymous A/B/C user-study JSONL responses into a Writeup-ready Markdown table."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
IN_FILE = ROOT / "data" / "processed" / "user_study_responses.jsonl"


def main():
    if not IN_FILE.exists():
        print(f"No responses yet at {IN_FILE}. Paste 1-line JSONs from the Study Survey modal (one per line) and re-run.")
        return
    rows = [json.loads(line) for line in IN_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    df = pd.DataFrame(rows)
    print(f"=== EXPLORATORY USER STUDY SUMMARY (n = {len(df)}) ===")
    for grp, g in df.groupby("group"):
        yes_pct = (g["wouldPay"] == "yes").mean() * 100
        maybe_pct = (g["wouldPay"].isin(["yes", "maybe"])).mean() * 100
        pos_wtp = g.loc[g["maxWtpRm"] > 0, "maxWtpRm"]
        med_wtp = float(pos_wtp.median()) if len(pos_wtp) else 0.0
        share_pct = g["wouldShare"].mean() * 100
        ret_pct = g["wouldReturn"].mean() * 100
        print(f"Group {grp} (n={len(g):2d}) | Likely Pay: {yes_pct:5.1f}% (Yes+Maybe: {maybe_pct:5.1f}%) | Median WTP: RM {med_wtp:4.1f} | Share: {share_pct:5.1f}% | Return: {ret_pct:5.1f}%")


if __name__ == "__main__":
    main()
