# Exploratory Pet-Owner Willingness-to-Pay (WTP) User Study Protocol

Collecting **30–100 real pet-owner responses** (explicitly labeled as an *exploratory simulated-donation study*) is the single highest-ROI way to push our **Impact & Viability (30%)** score into the 27+/30 tier.

## How to Run It (5 Minutes to Launch)
Share these 3 randomized links across pet-owner WeChat groups, Xiaohongshu, Discord, or friends (split ~1/3 each):
- **Group A (Control — Standard Donate Framing)**: `https://shang627.github.io/pawsforward-my/?group=A`
- **Group B (Photo Coach + Card)**: `https://shang627.github.io/pawsforward-my/?group=B`
- **Group C (Full Shelter Twin + Milestones + Card)**: `https://shang627.github.io/pawsforward-my/?group=C`

### Ready-to-Copy Invite Text (Chinese / English)
> 养猫养狗的朋友求帮测一个 1 分钟公益小工具（完全免费、照片不上传服务器、无真实扣款）！点开 https://shang627.github.io/pawsforward-my/?group=C 传一张自家毛孩子的照片，看看 AI 帮它匹配到的马来西亚流浪“双胞胎”，最后点右上角 **Study Survey (30s)** 复制那一行匿名 JSON 发给我就行，非常感谢！

## Aggregating Results Into the Writeup
1. Save all collected 1-line JSON responses into `data/processed/user_study_responses.jsonl` (one JSON per line).
2. Run `python ml/analyze_user_study.py` — it prints the exact A/B/C table (upload rate, simulated payment intent %, median WTP in RM, share intent %, repeat-use intent %) ready to paste straight into Section 4 of `docs/KAGGLE_WRITEUP.md`!
