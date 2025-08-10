#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
UEFA Champions League Dataset — EDA & Visualization Toolkit
- Đọc toàn bộ CSV (tự dò encoding UTF-16/UTF-8/Latin1).
- Tạo bảng/tệp ảnh phân tích và lưu vào một thư mục duy nhất.
- Không dùng seaborn. Chỉ dùng matplotlib (mặc định).
- Giả định: các file CSV nằm CÙNG THƯ MỤC với file code này.
"""

import os
import sys
import textwrap
import zipfile
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ------------------------ Cấu hình ------------------------
OUTPUT_DIR = "ucl_results"   # thư mục chứa kết quả
# Danh sách file CSV (cùng thư mục với script)
CSV_FILES = {
    "AllTimeRankingByClub": "AllTimeRankingByClub.csv",
    "AllTimeRankingByCountry": "AllTimeRankingByCountry.csv",
    "CoachesAppearDetails": "CoachesAppearDetails.csv",
    "CoachesAppearTotals": "CoachesAppearTotals.csv",
    "GoalStatsPerGroupRound": "GoalStatsPerGroupRound.csv",
    "PlayerAppearDetails": "PlayerAppearDetails.csv",
    "PlayerAppearTotals": "PlayerAppearTotals.csv",
    "PlayerGoalDetails": "PlayerGoalDetails.csv",
    "PlayerGoalTotals": "PlayerGoalTotals.csv",
    "TopGoalScorer": "TopGoalScorer.csv",
}

# ------------------------ Tiện ích ------------------------
def read_csv_robust(path, **kwargs):
    """
    Đọc CSV thử lần lượt các encoding thường gặp.
    """
    encodings = ["utf-16", "utf-16-le", "utf-16-be", "utf-8-sig", "utf-8", "latin1"]
    last_err = None
    for enc in encodings:
        try:
            return pd.read_csv(path, encoding=enc, **kwargs)
        except Exception as e:
            last_err = e
    raise last_err

def ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

def save_bar_plot(title, x, y, xlabel, ylabel, fname, rotate_xticks=False):
    plt.figure()
    plt.bar(x, y)  # không set màu theo yêu cầu
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if rotate_xticks:
        plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, fname)
    plt.savefig(out, dpi=160)
    plt.close()

def save_line_plot(title, x, y, xlabel, ylabel, fname):
    plt.figure()
    plt.plot(x, y)  # không set màu theo yêu cầu
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, fname)
    plt.savefig(out, dpi=160)
    plt.close()

def save_hist_plot(title, data, xlabel, ylabel, fname, bins=20):
    plt.figure()
    data = pd.Series(data).dropna()
    plt.hist(data, bins=bins)  # không set màu theo yêu cầu
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, fname)
    plt.savefig(out, dpi=160)
    plt.close()

# ------------------------ Pipeline ------------------------
def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ensure_output_dir()

    # 1) Load tất cả datasets
    dfs = {}
    for name, fname in CSV_FILES.items():
        fpath = os.path.join(base_dir, fname)
        if not os.path.exists(fpath):
            print(f"[WARN] Không tìm thấy file: {fname}")
            continue
        try:
            df = read_csv_robust(fpath)
            dfs[name] = df
            print(f"[OK] Đã đọc {fname}: {df.shape[0]} rows, {df.shape[1]} cols")
        except Exception as e:
            print(f"[WARN] Lỗi đọc {fname}: {e}")

    # 2) Ghi snapshot schema
    schema_rows = []
    for name, df in dfs.items():
        schema_rows.append({
            "dataset": name,
            "rows": len(df),
            "cols": df.shape[1],
            "columns_preview": ", ".join(map(str, df.columns[:10])) + ("..." if len(df.columns) > 10 else "")
        })
    schema_df = pd.DataFrame(schema_rows).sort_values("dataset").reset_index(drop=True)
    schema_df.to_csv(os.path.join(OUTPUT_DIR, "00_schema_snapshot.csv"), index=False)

    # 3) Phân tích chi tiết
    # A) AllTimeRankingByClub — Top theo Pts & Titles
    if "AllTimeRankingByClub" in dfs:
        club = dfs["AllTimeRankingByClub"].copy()
        club.columns = [c.strip().replace(" ", "_").lower() for c in club.columns]
        for col in ["pts", "titles", "played", "win", "draw", "loss", "goals_for", "goals_against", "goal_diff"]:
            if col in club.columns:
                club[col] = pd.to_numeric(club[col], errors="coerce")
        if "club" in club.columns and "pts" in club.columns:
            top_by_pts = club.sort_values("pts", ascending=False).head(20)
            top_by_pts.to_csv(os.path.join(OUTPUT_DIR, "01_top20_clubs_by_points.csv"), index=False)
            save_bar_plot("Top 20 CLB theo điểm (Pts)", top_by_pts["club"], top_by_pts["pts"],
                          "CLB", "Điểm", "01_top20_clubs_by_points.png", rotate_xticks=True)
        if "club" in club.columns and "titles" in club.columns:
            top_by_titles = club.sort_values("titles", ascending=False).head(20)
            top_by_titles.to_csv(os.path.join(OUTPUT_DIR, "02_top20_clubs_by_titles.csv"), index=False)
            save_bar_plot("Top 20 CLB theo số danh hiệu", top_by_titles["club"], top_by_titles["titles"],
                          "CLB", "Danh hiệu", "02_top20_clubs_by_titles.png", rotate_xticks=True)

    # B) AllTimeRankingByCountry — Quốc gia theo danh hiệu
    if "AllTimeRankingByCountry" in dfs:
        ctry = dfs["AllTimeRankingByCountry"].copy()
        ctry.columns = [c.strip().replace(" ", "_").lower() for c in ctry.columns]
        c_col = None
        t_col = None
        for c in ctry.columns:
            if c in ("country", "nation", "country_name"):
                c_col = c
            if "title" in c:
                t_col = c
        if c_col and t_col:
            ctry[t_col] = pd.to_numeric(ctry[t_col], errors="coerce")
            top_ctry = ctry.sort_values(t_col, ascending=False).head(20)
            top_ctry.to_csv(os.path.join(OUTPUT_DIR, "03_top20_countries_by_titles.csv"), index=False)
            save_bar_plot("Top 20 quốc gia theo số danh hiệu", top_ctry[c_col], top_ctry[t_col],
                          "Quốc gia", "Danh hiệu", "03_top20_countries_by_titles.png", rotate_xticks=True)

    # C) TopGoalScorer — Top 20 ghi bàn
    if "TopGoalScorer" in dfs:
        tgs = dfs["TopGoalScorer"].copy()
        tgs.columns = [c.strip().replace(" ", "_").lower() for c in tgs.columns]
        name_col = None
        goals_col = None
        for c in tgs.columns:
            if "player" in c or "name" in c:
                name_col = c
            if ("goal" in c and "total" in c) or c == "goals":
                goals_col = c
        if name_col and goals_col:
            tgs[goals_col] = pd.to_numeric(tgs[goals_col], errors="coerce")
            top20 = tgs.sort_values(goals_col, ascending=False).head(20)
            top20.to_csv(os.path.join(OUTPUT_DIR, "04_top20_goal_scorers.csv"), index=False)
            save_bar_plot("Top 20 cầu thủ ghi bàn", top20[name_col], top20[goals_col],
                          "Cầu thủ", "Bàn thắng", "04_top20_goal_scorers.png", rotate_xticks=True)

    # D) PlayerAppearTotals — Top 20 ra sân
    if "PlayerAppearTotals" in dfs:
        pat = dfs["PlayerAppearTotals"].copy()
        pat.columns = [c.strip().replace(" ", "_").lower() for c in pat.columns]
        name_col = None
        apps_col = None
        for c in pat.columns:
            if "player" in c or "name" in c:
                name_col = c
            if "appear" in c and ("total" in c or c.endswith("s") or "count" in c):
                apps_col = c
        if name_col and apps_col:
            pat[apps_col] = pd.to_numeric(pat[apps_col], errors="coerce")
            top20_apps = pat.sort_values(apps_col, ascending=False).head(20)
            top20_apps.to_csv(os.path.join(OUTPUT_DIR, "05_top20_player_appearances.csv"), index=False)
            save_bar_plot("Top 20 cầu thủ ra sân nhiều nhất", top20_apps[name_col], top20_apps[apps_col],
                          "Cầu thủ", "Số lần ra sân", "05_top20_player_appearances.png", rotate_xticks=True)

    # E) CoachesAppearTotals — Top 20 HLV ra sân
    if "CoachesAppearTotals" in dfs:
        cat = dfs["CoachesAppearTotals"].copy()
        cat.columns = [c.strip().replace(" ", "_").lower() for c in cat.columns]
        name_col = None
        apps_col = None
        for c in cat.columns:
            if "coach" in c or "manager" in c or "name" in c:
                name_col = c
            if "appear" in c and ("total" in c or c.endswith("s") or "count" in c):
                apps_col = c
        if name_col and apps_col:
            cat[apps_col] = pd.to_numeric(cat[apps_col], errors="coerce")
            top20_capps = cat.sort_values(apps_col, ascending=False).head(20)
            top20_capps.to_csv(os.path.join(OUTPUT_DIR, "06_top20_coach_appearances.csv"), index=False)
            save_bar_plot("Top 20 HLV chỉ đạo nhiều nhất", top20_capps[name_col], top20_capps[apps_col],
                          "HLV", "Số trận", "06_top20_coach_appearances.png", rotate_xticks=True)

    # F) PlayerGoalDetails — Phân bố phút ghi bàn
    if "PlayerGoalDetails" in dfs:
        pgd = dfs["PlayerGoalDetails"].copy()
        pgd.columns = [c.strip().replace(" ", "_").lower() for c in pgd.columns]
        minute_col = None
        for c in pgd.columns:
            if "minute" in c or c == "min":
                minute_col = c
                break
        if minute_col:
            def parse_minute(x):
                if pd.isna(x):
                    return np.nan
                s = str(x)
                if "+" in s:
                    base = s.split("+")[0]
                else:
                    base = s
                return pd.to_numeric(base, errors="coerce")
            pgd["_minute_base"] = pgd[minute_col].apply(parse_minute)
            save_hist_plot("Phân bố phút ghi bàn", pgd["_minute_base"], "Phút", "Số bàn",
                           "07_goal_minute_distribution.png", bins=30)
            bins = list(range(0, 121, 5))
            counts, edges = np.histogram(pgd["_minute_base"].dropna(), bins=bins)
            minute_dist = pd.DataFrame({"bin_left": edges[:-1], "bin_right": edges[1:], "count": counts})
            minute_dist.to_csv(os.path.join(OUTPUT_DIR, "07_goal_minute_distribution_5min_bins.csv"), index=False)

    # G) GoalStatsPerGroupRound — Tổng số bàn theo mùa
    if "GoalStatsPerGroupRound" in dfs:
        ggr = dfs["GoalStatsPerGroupRound"].copy()
        ggr.columns = [c.strip().replace(" ", "_").lower() for c in ggr.columns]
        season_col = None
        goals_col = None
        for c in ggr.columns:
            if "season" in c:
                season_col = c
            if "goal" in c and ("total" in c or c == "goals"):
                goals_col = c
        if season_col and goals_col:
            ggr[goals_col] = pd.to_numeric(ggr[goals_col], errors="coerce")
            goals_by_season = (ggr.groupby(season_col, dropna=False)[goals_col]
                                  .sum().reset_index().sort_values(season_col))
            goals_by_season.to_csv(os.path.join(OUTPUT_DIR, "08_goals_by_season.csv"), index=False)
            save_line_plot("Tổng số bàn thắng theo mùa", goals_by_season[season_col], goals_by_season[goals_col],
                           "Mùa giải", "Bàn thắng", "08_goals_by_season.png")

    # H) Hiệu suất CLB — Win rate vs Goals per game
    if "AllTimeRankingByClub" in dfs:
        club = dfs["AllTimeRankingByClub"].copy()
        club.columns = [c.strip().replace(" ", "_").lower() for c in club.columns]
        needed = ["club", "played", "win", "goals_for"]
        if all(col in club.columns for col in needed):
            for c in ["played", "win", "goals_for"]:
                club[c] = pd.to_numeric(c, errors="coerce") if isinstance(c, str) else c
            club["played"] = pd.to_numeric(club["played"], errors="coerce")
            club["win"] = pd.to_numeric(club["win"], errors="coerce")
            club["goals_for"] = pd.to_numeric(club["goals_for"], errors="coerce")
            club = club[club["played"] > 0].copy()
            club["win_rate"] = club["win"] / club["played"]
            club["goals_per_game"] = club["goals_for"] / club["played"]
            outcols = ["club", "played", "win", "win_rate", "goals_for", "goals_per_game"]
            club[outcols].to_csv(os.path.join(OUTPUT_DIR, "09_club_efficiency.csv"), index=False)
            # Vẽ scatter
            plt.figure()
            plt.scatter(club["goals_per_game"], club["win_rate"])  # không set màu
            plt.title("Hiệu suất CLB: Tỷ lệ thắng vs Bàn/trận")
            plt.xlabel("Bàn thắng / trận")
            plt.ylabel("Tỷ lệ thắng")
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, "09_club_efficiency_scatter.png"), dpi=160)
            plt.close()

    # I) Bảng danh hiệu theo quốc gia
    if "AllTimeRankingByCountry" in dfs:
        ctry = dfs["AllTimeRankingByCountry"].copy()
        ctry.columns = [c.strip().replace(" ", "_").lower() for c in ctry.columns]
        c_col = None
        t_col = None
        for c in ctry.columns:
            if c in ("country", "nation", "country_name"):
                c_col = c
            if "title" in c:
                t_col = c
        if c_col and t_col:
            ctry[t_col] = pd.to_numeric(ctry[t_col], errors="coerce")
            ctry = ctry.sort_values(t_col, ascending=False)
            ctry[[c_col, t_col]].to_csv(os.path.join(OUTPUT_DIR, "10_country_titles_table.csv"), index=False)

    # 4) Ghi README
    readme = textwrap.dedent("""
    # UCL Results — What's inside

    This folder contains:
    - 00_schema_snapshot.csv — quick overview of datasets (rows/cols/columns preview)
    - 01_top20_clubs_by_points.* — chart + CSV of top clubs by points
    - 02_top20_clubs_by_titles.* — chart + CSV of top clubs by titles
    - 03_top20_countries_by_titles.* — chart + CSV of top countries by titles
    - 04_top20_goal_scorers.* — chart + CSV of top scorers
    - 05_top20_player_appearances.* — chart + CSV of most player appearances
    - 06_top20_coach_appearances.* — chart + CSV of most coach appearances
    - 07_goal_minute_distribution.* — histogram + 5-minute binned CSV
    - 08_goals_by_season.* — line chart + CSV
    - 09_club_efficiency.* — scatter + CSV (win rate vs goals per game)
    - 10_country_titles_table.csv — country titles table if available

    You can safely delete/regenerate this folder by re-running the script.
    """).strip()
    with open(os.path.join(OUTPUT_DIR, "README.txt"), "w", encoding="utf-8") as f:
        f.write(readme)

    # 5) Nén ZIP cho tiện chia sẻ
    zip_path = os.path.join(os.getcwd(), "ucl_results.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(OUTPUT_DIR):
            for fn in files:
                full = os.path.join(root, fn)
                arcname = os.path.relpath(full, OUTPUT_DIR)
                zf.write(full, arcname)
    print(f"[DONE] Đã lưu toàn bộ kết quả vào: {OUTPUT_DIR}")
    print(f"[DONE] Gói ZIP: {zip_path}")

if __name__ == "__main__":
    sys.exit(main())
