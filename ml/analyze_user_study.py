"""
Aggregates collected anonymous A/B/C user-study JSONL responses into a Writeup-ready Markdown table.
Reports BOTH All-Visitor metrics (including RM 0 non-donors!) and Paying-Only medians.
"""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
IN_FILE = ROOT / "data" / "processed" / "user_study_responses.jsonl"


def main():
    if not IN_FILE.exists():
        print(f"No responses yet at {IN_FILE}. Paste 1-line JSONs from Study Survey modal (one per line) and re-run.")
        return
    rows = [json.loads(line) for line in IN_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    df = pd.DataFrame(rows)
    print(f"=== EXPLORATORY A/B/C USER STUDY SUMMARY (n = {len(df)}) ===")
    for grp, g in df.groupby("group"):
        sim_pay_rate = g["completedSimulatedPayment"].mean() * 100
        all_mean_sim_rm = g["simulatedDonateRm"].mean()
        all_med_wtp = g["maxWtpRm"].median()
        all_mean_wtp = g["maxWtpRm"].mean()
        pos_wtp = g.loc[g["maxWtpRm"] > 0, "maxWtpRm"]
        pay_med_wtp = float(pos_wtp.median()) if len(pos_wtp) else 0.0
        own_photo_pct = g["usedOwnPhoto"].mean() * 100
        share_pct = g["wouldShare"].mean() * 100
        ret_pct = g["wouldReturn"].mean() * 100
        print(
            f"Group {grp} (n={len(g):2d}) | Sim-Pay Rate: {sim_pay_rate:5.1f}% | Mean Sim-RM/Visitor: RM {all_mean_sim_rm:5.2f} | "
            f"All-Visitor WTP Med/Mean: RM {all_med_wtp:4.1f}/{all_mean_wtp:4.1f} | Paying Med WTP: RM {pay_med_wtp:4.1f} | "
            f"Own Photo: {own_photo_pct:4.1f}% | Share: {share_pct:4.1f}% | Return: {ret_pct:4.1f}%"
        )


if __name__ == "__main__":
    main()
