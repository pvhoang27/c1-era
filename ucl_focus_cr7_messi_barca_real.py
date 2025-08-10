#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
UCL Focused Analysis — Cristiano Ronaldo, Lionel Messi, FC Barcelona, Real Madrid
- Đọc các CSV (tự dò encoding).
- Phân tích chuyên sâu cho CR7, Messi, Barca, Real.
- Lưu toàn bộ bảng & biểu đồ vào 1 thư mục, kèm file ZIP.
- Chỉ dùng matplotlib (không seaborn).
- Giả định các CSV ở cùng thư mục với script.
"""

import os, sys, zipfile, textwrap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OUTPUT_DIR = "ucl_focus_rm_barca_cr7_messi"

CSV_FILES = {
    "AllTimeRankingByClub": "AllTimeRankingByClub.csv",
    "GoalStatsPerGroupRound": "GoalStatsPerGroupRound.csv",
    "PlayerGoalDetails": "PlayerGoalDetails.csv",
    "PlayerGoalTotals": "PlayerGoalTotals.csv",
    "PlayerAppearDetails": "PlayerAppearDetails.csv",
    "PlayerAppearTotals": "PlayerAppearTotals.csv",
}

PLAYERS = ["cristiano ronaldo", "lionel messi"]
CLUBS = ["real madrid", "fc barcelona", "barcelona"]  # thêm biến thể tên

def read_csv_robust(path, **kwargs):
    encodings = ["utf-16", "utf-16-le", "utf-16-be", "utf-8-sig", "utf-8", "latin1"]
    last_err = None
    for enc in encodings:
        try:
            return pd.read_csv(path, encoding=enc, **kwargs)
        except Exception as e:
            last_err = e
    raise last_err

def ensure_out():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

def normalize_cols(df):
    df.columns = [str(c).strip().replace(" ", "_").lower() for c in df.columns]
    return df

def first_col(df, includes=None, equals=None):
    if includes:
        for c in df.columns:
            ok = all(k in c for k in includes)
            if ok: return c
    if equals:
        for c in df.columns:
            if c in equals: return c
    return None

def to_num(s):
    return pd.to_numeric(s, errors="coerce")

def save_line(title, x, y_dict, xlabel, ylabel, fname, rotate_xticks=False, legend=True):
    plt.figure()
    for label, y in y_dict.items():
        plt.plot(x, y, label=str(label))
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if rotate_xticks:
        plt.xticks(rotation=45, ha="right")
    if legend:
        plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, fname), dpi=160)
    plt.close()

def save_bar(title, x, y, xlabel, ylabel, fname, rotate_xticks=False):
    plt.figure()
    plt.bar(x, y)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if rotate_xticks:
        plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, fname), dpi=160)
    plt.close()

def save_hist(title, data, xlabel, ylabel, fname, bins=20):
    plt.figure()
    data = pd.Series(data).dropna()
    plt.hist(data, bins=bins)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, fname), dpi=160)
    plt.close()

def save_scatter(title, x, y, xlabel, ylabel, fname):
    plt.figure()
    plt.scatter(x, y)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, fname), dpi=160)
    plt.close()

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ensure_out()

    # Load
    dfs = {}
    for k, v in CSV_FILES.items():
        path = os.path.join(base_dir, v)
        if not os.path.exists(path):
            print(f"[WARN] missing {v}")
            continue
        try:
            dfs[k] = read_csv_robust(path)
            print(f"[OK] {v}: {dfs[k].shape}")
        except Exception as e:
            print(f"[WARN] read error {v}: {e}")

    # 1) Tổng quan Barca vs Real (AllTimeRankingByClub)
    if "AllTimeRankingByClub" in dfs:
        club = normalize_cols(dfs["AllTimeRankingByClub"].copy())
        for col in ["pts","titles","played","win","draw","loss","goals_for","goals_against","goal_diff"]:
            if col in club.columns: club[col] = to_num(club[col])
        if "club" in club.columns:
            sub = club[club["club"].str.lower().isin(["real madrid cf","real madrid","fc barcelona","barcelona"])].copy()
            sub.to_csv(os.path.join(OUTPUT_DIR, "01_barca_vs_real_alltime.csv"), index=False)
            if {"club","pts"}.issubset(sub.columns):
                save_bar("Điểm (Pts) — Barca vs Real", sub["club"], sub["pts"],
                         "CLB","Điểm","01_barca_real_points.png", rotate_xticks=True)
            if {"club","titles"}.issubset(sub.columns):
                save_bar("Danh hiệu — Barca vs Real", sub["club"], sub["titles"],
                         "CLB","Danh hiệu","01_barca_real_titles.png", rotate_xticks=True)
            if {"club","played","win","goals_for"}.issubset(sub.columns):
                sub = sub[sub["played"]>0].copy()
                sub["win_rate"] = sub["win"]/sub["played"]
                sub["goals_per_game"] = sub["goals_for"]/sub["played"]
                sub[["club","played","win","win_rate","goals_for","goals_per_game"]] \
                    .to_csv(os.path.join(OUTPUT_DIR, "01_barca_real_efficiency.csv"), index=False)

    # 2) Goals theo mùa cho Barca & Real (GoalStatsPerGroupRound nếu có club + season + goals)
    if "GoalStatsPerGroupRound" in dfs:
        ggr = normalize_cols(dfs["GoalStatsPerGroupRound"].copy())
        season_col = first_col(ggr, includes=("season",))
        goals_col = first_col(ggr, includes=("goal","total"))
        club_col = first_col(ggr, equals=("club","team","club_name","team_name"))
        if season_col and goals_col and club_col:
            ggr[goals_col] = to_num(ggr[goals_col])
            ggr["_club_norm"] = ggr[club_col].astype(str).str.lower()
            mask = ggr["_club_norm"].isin(["real madrid","real madrid cf","fc barcelona","barcelona"])
            sub = ggr[mask].copy()
            by = sub.groupby([season_col, "_club_norm"])[goals_col].sum().reset_index()
            piv = by.pivot(index=season_col, columns="_club_norm", values=goals_col).fillna(0).sort_index()
            piv.to_csv(os.path.join(OUTPUT_DIR, "02_goals_by_season_barca_real.csv"))
            ydict = {col: piv[col].values for col in piv.columns}
            save_line("Bàn thắng theo mùa — Barca vs Real",
                      piv.index.astype(str).tolist(), ydict,
                      "Mùa giải","Bàn thắng","02_goals_by_season_barca_real.png",
                      rotate_xticks=True, legend=True)

    # 3) Ronaldo vs Messi — tổng bàn, bàn theo mùa, phút ghi bàn, đối thủ ưa thích
    #    (dựa vào PlayerGoalDetails: mỗi dòng ~ 1 bàn)
    if "PlayerGoalDetails" in dfs:
        pgd = normalize_cols(dfs["PlayerGoalDetails"].copy())
        player_col = first_col(pgd, equals=("player","name","player_name"))
        season_col = first_col(pgd, includes=("season",))
        minute_col = first_col(pgd, equals=("minute","min"))
        opp_col = first_col(pgd, equals=("opponent","opponent_team","against","vs","rival","opponent_club"))
        team_col = first_col(pgd, equals=("club","team","club_name","team_name"))
        if player_col:
            pgd["_p"] = pgd[player_col].astype(str).str.lower()
            sub = pgd[pgd["_p"].isin(PLAYERS)].copy()

            # Tổng bàn
            totals = sub.groupby("_p").size().reset_index(name="goals")
            totals.to_csv(os.path.join(OUTPUT_DIR,"03_total_goals_cr7_vs_messi.csv"), index=False)
            save_bar("Tổng bàn — Ronaldo vs Messi",
                     totals["_p"], totals["goals"], "Cầu thủ","Bàn thắng","03_total_goals_cr7_messi.png", rotate_xticks=True)

            # Bàn theo mùa
            if season_col:
                by_season = sub.groupby([season_col, "_p"]).size().reset_index(name="goals")
                piv = by_season.pivot(index=season_col, columns="_p", values="goals").fillna(0).sort_index()
                piv.to_csv(os.path.join(OUTPUT_DIR,"03_goals_by_season_cr7_vs_messi.csv"))
                ydict = {col: piv[col].values for col in piv.columns}
                save_line("Bàn theo mùa — Ronaldo vs Messi",
                          piv.index.astype(str).tolist(), ydict,
                          "Mùa giải","Bàn thắng","03_goals_by_season_cr7_messi.png", rotate_xticks=True)

            # Phân bố phút ghi bàn
            if minute_col:
                def parse_minute(x):
                    if pd.isna(x): return np.nan
                    s = str(x)
                    if "+" in s: s = s.split("+")[0]
                    return pd.to_numeric(s, errors="coerce")
                sub["_min"] = sub[minute_col].apply(parse_minute)
                for who in sub["_p"].unique():
                    series = sub[sub["_p"]==who]["_min"].dropna()
                    save_hist(f"Phân bố phút ghi bàn — {who.title()}", series, "Phút","Số bàn",
                              f"03_minute_distribution_{who.replace(' ','_')}.png", bins=30)

            # Đối thủ ưa thích (nếu có cột opponent)
            if opp_col:
                fav = sub.groupby(["_p", opp_col]).size().reset_index(name="goals")\
                         .sort_values(["_p","goals"], ascending=[True, False])
                fav.to_csv(os.path.join(OUTPUT_DIR,"03_favourite_opponents_cr7_messi.csv"), index=False)
                for who in sub["_p"].unique():
                    top = fav[fav["_p"]==who].head(15)
                    save_bar(f"Đối thủ ưa thích — {who.title()}", top[opp_col], top["goals"],
                             "Đối thủ","Bàn","03_fav_opponents_%s.png" % who.replace(" ","_"), rotate_xticks=True)

            # Bàn theo CLB của cầu thủ (nếu có cột team_col)
            if team_col:
                club_goals = sub.groupby(["_p", team_col]).size().reset_index(name="goals")\
                                .sort_values(["_p","goals"], ascending=[True, False])
                club_goals.to_csv(os.path.join(OUTPUT_DIR,"03_goals_by_player_club.csv"), index=False)

    # 4) Appearances & Hiệu suất cơ bản của CR7/Messi (nếu có PlayerAppearDetails/Totals)
    if "PlayerAppearTotals" in dfs:
        pat = normalize_cols(dfs["PlayerAppearTotals"].copy())
        player_col = first_col(pat, equals=("player","name","player_name"))
        apps_col = first_col(pat, includes=("appear",))
        goals_col = first_col(pat, includes=("goal","total"))
        if player_col and apps_col:
            pat["_p"] = pat[player_col].astype(str).str.lower()
            sub = pat[pat["_p"].isin(PLAYERS)].copy()
            if apps_col in sub.columns:
                sub[apps_col] = to_num(sub[apps_col])
            if goals_col and goals_col in sub.columns:
                sub[goals_col] = to_num(sub[goals_col])
            sub.to_csv(os.path.join(OUTPUT_DIR,"04_player_totals_cr7_messi.csv"), index=False)

    # 5) Group vs Knock-out cho Barca/Real (nếu có round/stage)
    if "GoalStatsPerGroupRound" in dfs:
        ggr = normalize_cols(dfs["GoalStatsPerGroupRound"].copy())
        season_col = first_col(ggr, includes=("season",))
        round_col = first_col(ggr, includes=("round","stage"))
        goals_col = first_col(ggr, includes=("goal","total"))
        club_col = first_col(ggr, equals=("club","team","club_name","team_name"))
        if goals_col: ggr[goals_col] = to_num(ggr[goals_col])
        if club_col and round_col:
            def stage_tag(v):
                if pd.isna(v): return np.nan
                s = str(v).lower()
                if "group" in s: return "Group"
                if any(k in s for k in ["round_of","quarter","semi","final","knock","playoff"]): return "Knockout"
                return "Other"
            ggr["_stage"] = ggr[round_col].apply(stage_tag)
            ggr["_club_norm"] = ggr[club_col].astype(str).str.lower()
            mask = ggr["_club_norm"].isin(["real madrid","real madrid cf","fc barcelona","barcelona"])
            sub = ggr[mask].copy()
            agg = sub.groupby(["_club_norm","_stage"])[goals_col].sum().reset_index()
            piv = agg.pivot(index="_club_norm", columns="_stage", values=goals_col).fillna(0)
            piv.to_csv(os.path.join(OUTPUT_DIR,"05_barca_real_group_vs_knockout_goals.csv"))
            # Vẽ 2 chart riêng: Group và Knockout
            for stg in ["Group","Knockout"]:
                if stg in piv.columns:
                    save_bar(f"{stg} goals — Barca vs Real", piv.index, piv[stg],
                             "CLB","Bàn thắng", f"05_{stg.lower()}_goals_barca_real.png", rotate_xticks=True)

    # README
    readme = textwrap.dedent("""
    # UCL Focus — Ronaldo, Messi, Barcelona, Real Madrid

    Outputs:
    - 01_barca_vs_real_alltime.csv / png: Pts, Titles, Efficiency (from AllTimeRankingByClub)
    - 02_goals_by_season_barca_real.*: Goals per season (from GoalStatsPerGroupRound)
    - 03_total_goals_cr7_vs_messi.*: Total, by-season, minute distribution, favourite opponents (from PlayerGoalDetails)
    - 04_player_totals_cr7_messi.csv: Appearances/goals totals if available (from PlayerAppearTotals)
    - 05_barca_real_group_vs_knockout_goals.*: Goals in Group vs Knockout (from GoalStatsPerGroupRound)

    Ghi chú: Một số output phụ thuộc cột có sẵn trong dữ liệu.
    """).strip()
    with open(os.path.join(OUTPUT_DIR, "README.txt"), "w", encoding="utf-8") as f:
        f.write(readme)

    # ZIP
    zip_path = os.path.join(os.getcwd(), "ucl_focus_rm_barca_cr7_messi.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(OUTPUT_DIR):
            for fn in files:
                full = os.path.join(root, fn)
                arcname = os.path.relpath(full, OUTPUT_DIR)
                zf.write(full, arcname)
    print(f"[DONE] Saved to {OUTPUT_DIR}")
    print(f"[DONE] ZIP: {zip_path}")

if __name__ == "__main__":
    sys.exit(main())
