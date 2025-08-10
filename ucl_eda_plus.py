#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
UEFA Champions League Dataset — EDA & Visualization (Extended)
- Đọc toàn bộ CSV (tự dò encoding UTF-16/UTF-8/Latin1).
- Tạo nhiều phân tích nâng cao: thời gian, vòng bảng vs knock-out, phút vàng, xu hướng top scorers,
  hiệu suất HLV, heatmap quốc gia, head-to-head (nếu có dữ liệu).
- Lưu tất cả vào 1 thư mục duy nhất và nén ZIP.
- Không dùng seaborn; chỉ matplotlib mặc định.
- Giả định các CSV ở cùng thư mục với file code này.
"""

import os
import sys
import textwrap
import zipfile
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ------------------------ Cấu hình ------------------------
OUTPUT_DIR = "ucl_results_plus"   # thư mục chứa kết quả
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
    plt.bar(x, y)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if rotate_xticks:
        plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, fname), dpi=160)
    plt.close()

def save_line_plot(title, x, y, xlabel, ylabel, fname, rotate_xticks=False):
    plt.figure()
    plt.plot(x, y)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if rotate_xticks:
        plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, fname), dpi=160)
    plt.close()

def save_hist_plot(title, data, xlabel, ylabel, fname, bins=20):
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

def save_heatmap(matrix, xlabels, ylabels, title, fname):
    plt.figure()
    plt.imshow(matrix, aspect='auto')  # default colormap
    plt.title(title)
    plt.xticks(ticks=np.arange(len(xlabels)), labels=xlabels, rotation=45, ha="right")
    plt.yticks(ticks=np.arange(len(ylabels)), labels=ylabels)
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, fname), dpi=160)
    plt.close()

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

def to_num(series):
    return pd.to_numeric(series, errors="coerce")

# ------------------------ Phân tích lõi (từ script cũ) ------------------------
def base_analyses(dfs):
    # Snapshot schema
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

    # All-time ranking by club
    if "AllTimeRankingByClub" in dfs:
        club = normalize_cols(dfs["AllTimeRankingByClub"].copy())
        for col in ["pts","titles","played","win","draw","loss","goals_for","goals_against","goal_diff"]:
            if col in club.columns: club[col] = to_num(club[col])
        if set(["club","pts"]).issubset(club.columns):
            top_by_pts = club.sort_values("pts", ascending=False).head(20)
            top_by_pts.to_csv(os.path.join(OUTPUT_DIR, "01_top20_clubs_by_points.csv"), index=False)
            save_bar_plot("Top 20 CLB theo điểm (Pts)", top_by_pts["club"], top_by_pts["pts"],
                          "CLB","Điểm","01_top20_clubs_by_points.png", rotate_xticks=True)
        if set(["club","titles"]).issubset(club.columns):
            top_by_titles = club.sort_values("titles", ascending=False).head(20)
            top_by_titles.to_csv(os.path.join(OUTPUT_DIR, "02_top20_clubs_by_titles.csv"), index=False)
            save_bar_plot("Top 20 CLB theo số danh hiệu", top_by_titles["club"], top_by_titles["titles"],
                          "CLB","Danh hiệu","02_top20_clubs_by_titles.png", rotate_xticks=True)

    # All-time ranking by country
    if "AllTimeRankingByCountry" in dfs:
        ctry = normalize_cols(dfs["AllTimeRankingByCountry"].copy())
        c_col = first_col(ctry, equals=("country","nation","country_name"))
        t_col = first_col(ctry, includes=("title",))
        if c_col and t_col:
            ctry[t_col] = to_num(ctry[t_col])
            top_ctry = ctry.sort_values(t_col, ascending=False).head(20)
            top_ctry.to_csv(os.path.join(OUTPUT_DIR, "03_top20_countries_by_titles.csv"), index=False)
            save_bar_plot("Top 20 quốc gia theo số danh hiệu", top_ctry[c_col], top_ctry[t_col],
                          "Quốc gia","Danh hiệu","03_top20_countries_by_titles.png", rotate_xticks=True)

    # Top goal scorers
    if "TopGoalScorer" in dfs:
        tgs = normalize_cols(dfs["TopGoalScorer"].copy())
        name_col = first_col(tgs, equals=("player","name","player_name","footballer"))
        goals_col = first_col(tgs, includes=("goal","total"))
        if name_col and goals_col:
            tgs[goals_col] = to_num(tgs[goals_col])
            top20 = tgs.sort_values(goals_col, ascending=False).head(20)
            top20.to_csv(os.path.join(OUTPUT_DIR, "04_top20_goal_scorers.csv"), index=False)
            save_bar_plot("Top 20 cầu thủ ghi bàn", top20[name_col], top20[goals_col],
                          "Cầu thủ","Bàn thắng","04_top20_goal_scorers.png", rotate_xticks=True)

    # Player appearances
    if "PlayerAppearTotals" in dfs:
        pat = normalize_cols(dfs["PlayerAppearTotals"].copy())
        name_col = first_col(pat, equals=("player","name","player_name"))
        apps_col = first_col(pat, includes=("appear",))
        if name_col and apps_col:
            pat[apps_col] = to_num(pat[apps_col])
            top20_apps = pat.sort_values(apps_col, ascending=False).head(20)
            top20_apps.to_csv(os.path.join(OUTPUT_DIR, "05_top20_player_appearances.csv"), index=False)
            save_bar_plot("Top 20 cầu thủ ra sân nhiều nhất", top20_apps[name_col], top20_apps[apps_col],
                          "Cầu thủ","Số lần ra sân","05_top20_player_appearances.png", rotate_xticks=True)

    # Coaches appearances
    if "CoachesAppearTotals" in dfs:
        cat = normalize_cols(dfs["CoachesAppearTotals"].copy())
        name_col = first_col(cat, equals=("coach","manager","name"))
        apps_col = first_col(cat, includes=("appear",))
        if name_col and apps_col:
            cat[apps_col] = to_num(cat[apps_col])
            top20_capps = cat.sort_values(apps_col, ascending=False).head(20)
            top20_capps.to_csv(os.path.join(OUTPUT_DIR, "06_top20_coach_appearances.csv"), index=False)
            save_bar_plot("Top 20 HLV chỉ đạo nhiều nhất", top20_capps[name_col], top20_capps[apps_col],
                          "HLV","Số trận","06_top20_coach_appearances.png", rotate_xticks=True)

    # Goal minute distribution
    if "PlayerGoalDetails" in dfs:
        pgd = normalize_cols(dfs["PlayerGoalDetails"].copy())
        minute_col = first_col(pgd, equals=("minute","min"))
        if minute_col:
            def parse_minute(x):
                if pd.isna(x): return np.nan
                s = str(x)
                if "+" in s: s = s.split("+")[0]
                return pd.to_numeric(s, errors="coerce")
            pgd["_minute_base"] = pgd[minute_col].apply(parse_minute)
            save_hist_plot("Phân bố phút ghi bàn", pgd["_minute_base"], "Phút","Số bàn",
                           "07_goal_minute_distribution.png", bins=30)
            bins = list(range(0, 121, 5))
            counts, edges = np.histogram(pgd["_minute_base"].dropna(), bins=bins)
            minute_dist = pd.DataFrame({"bin_left": edges[:-1], "bin_right": edges[1:], "count": counts})
            minute_dist.to_csv(os.path.join(OUTPUT_DIR, "07_goal_minute_distribution_5min_bins.csv"), index=False)

    # Goals by season
    if "GoalStatsPerGroupRound" in dfs:
        ggr = normalize_cols(dfs["GoalStatsPerGroupRound"].copy())
        season_col = first_col(ggr, includes=("season",))
        goals_col = first_col(ggr, includes=("goal","total"))
        if season_col and goals_col:
            ggr[goals_col] = to_num(ggr[goals_col])
            goals_by_season = ggr.groupby(season_col, dropna=False)[goals_col].sum().reset_index().sort_values(season_col)
            goals_by_season.to_csv(os.path.join(OUTPUT_DIR, "08_goals_by_season.csv"), index=False)
            save_line_plot("Tổng số bàn thắng theo mùa", goals_by_season[season_col], goals_by_season[goals_col],
                           "Mùa giải","Bàn thắng","08_goals_by_season.png", rotate_xticks=True)

    # Club efficiency scatter
    if "AllTimeRankingByClub" in dfs:
        club = normalize_cols(dfs["AllTimeRankingByClub"].copy())
        needed = ["club","played","win","goals_for"]
        if all(n in club.columns for n in needed):
            for c in ["played","win","goals_for"]:
                club[c] = to_num(club[c])
            club = club[club["played"]>0].copy()
            club["win_rate"] = club["win"] / club["played"]
            club["goals_per_game"] = club["goals_for"] / club["played"]
            club[["club","played","win","win_rate","goals_for","goals_per_game"]]\
                .to_csv(os.path.join(OUTPUT_DIR,"09_club_efficiency.csv"), index=False)
            save_scatter("Hiệu suất CLB: Tỷ lệ thắng vs Bàn/trận",
                         club["goals_per_game"], club["win_rate"],
                         "Bàn thắng / trận","Tỷ lệ thắng","09_club_efficiency_scatter.png")

    # Country titles table
    if "AllTimeRankingByCountry" in dfs:
        ctry = normalize_cols(dfs["AllTimeRankingByCountry"].copy())
        c_col = first_col(ctry, equals=("country","nation","country_name"))
        t_col = first_col(ctry, includes=("title",))
        if c_col and t_col:
            ctry[t_col] = to_num(ctry[t_col])
            ctry.sort_values(t_col, ascending=False)[[c_col,t_col]]\
                .to_csv(os.path.join(OUTPUT_DIR, "10_country_titles_table.csv"), index=False)

# ------------------------ Phân tích mở rộng ------------------------
def extended_analyses(dfs):
    # 1) Phút vàng ghi bàn (0-15, 16-30, ... , 90+)
    if "PlayerGoalDetails" in dfs:
        pgd = normalize_cols(dfs["PlayerGoalDetails"].copy())
        minute_col = first_col(pgd, equals=("minute","min"))
        if minute_col:
            def parse_minute(x):
                if pd.isna(x): return np.nan
                s = str(x)
                if "+" in s: s = s.split("+")[0]
                return pd.to_numeric(s, errors="coerce")
            mins = pgd[minute_col].apply(parse_minute).dropna()
            bins = [0,15,30,45,60,75,90,120]
            labels = ["0-15","16-30","31-45","46-60","61-75","76-90","90+"]
            cat = pd.cut(mins, bins=bins, labels=labels, right=True, include_lowest=True)
            dist = cat.value_counts().reindex(labels).fillna(0).astype(int).reset_index()
            dist.columns = ["minute_bin","goals"]
            dist.to_csv(os.path.join(OUTPUT_DIR,"11_goal_golden_minutes_bins.csv"), index=False)
            save_bar_plot("Phút vàng ghi bàn", dist["minute_bin"], dist["goals"],
                          "Khoảng phút","Số bàn","11_goal_golden_minutes_bins.png", rotate_xticks=False)

    # 2) Xu hướng ghi bàn của Top 5 cầu thủ theo mùa (dùng PlayerGoalDetails)
    if "PlayerGoalDetails" in dfs:
        pgd = normalize_cols(dfs["PlayerGoalDetails"].copy())
        season_col = first_col(pgd, includes=("season",))
        player_col = first_col(pgd, equals=("player","name","player_name"))
        if season_col and player_col:
            # Mỗi dòng ~ 1 bàn => count theo (season, player)
            goals_season_player = (pgd.groupby([season_col, player_col]).size()
                                     .reset_index(name="goals"))
            # chọn top 5 theo tổng bàn
            top5_players = (goals_season_player.groupby(player_col)["goals"].sum()
                                .sort_values(ascending=False).head(5).index.tolist())
            trend = goals_season_player[goals_season_player[player_col].isin(top5_players)]
            trend_pivot = trend.pivot(index=season_col, columns=player_col, values="goals").fillna(0).sort_index()
            trend_pivot.to_csv(os.path.join(OUTPUT_DIR,"12_top5_scorers_trend_by_season.csv"))
            # vẽ line cho từng cầu thủ trên cùng trục
            plt.figure()
            for col in trend_pivot.columns:
                plt.plot(trend_pivot.index.astype(str), trend_pivot[col], label=str(col))
            plt.title("Xu hướng ghi bàn theo mùa của Top 5 cầu thủ")
            plt.xlabel("Mùa giải")
            plt.ylabel("Bàn thắng")
            plt.xticks(rotation=45, ha="right")
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR,"12_top5_scorers_trend_by_season.png"), dpi=160)
            plt.close()

    # 3) So sánh Vòng bảng vs Knock-out (nếu có cột round/stage)
    #    Thống kê bàn thắng và số trận theo mùa & theo CLB (nếu có club)
    if "GoalStatsPerGroupRound" in dfs:
        ggr = normalize_cols(dfs["GoalStatsPerGroupRound"].copy())
        season_col = first_col(ggr, includes=("season",))
        round_col = first_col(ggr, includes=("round","stage"))
        goals_col = first_col(ggr, includes=("goal","total"))
        match_col = first_col(ggr, includes=("match","played","games"))
        club_col = first_col(ggr, equals=("club","team"))
        if goals_col: ggr[goals_col] = to_num(ggr[goals_col])
        if match_col and match_col in ggr.columns: ggr[match_col] = to_num(ggr[match_col])
        # Tag group vs ko theo round/stage
        def tag_stage(v):
            if pd.isna(v): return np.nan
            s = str(v).lower()
            if any(k in s for k in ["group"]): return "Group"
            if any(k in s for k in ["round_of","quarter","semi","final","knock","playoff"]): return "Knockout"
            return "Other"
        if round_col:
            ggr["_stage"] = ggr[round_col].apply(tag_stage)
            # By season
            if season_col and goals_col:
                by_season_stage = ggr.groupby([season_col,"_stage"])[goals_col].sum().reset_index()
                by_season_stage.to_csv(os.path.join(OUTPUT_DIR,"13_goals_by_season_and_stage.csv"), index=False)
                for stg in ["Group","Knockout","Other"]:
                    sub = by_season_stage[by_season_stage["_stage"]==stg].sort_values(season_col)
                    if len(sub):
                        save_line_plot(f"Tổng bàn — {stg} theo mùa", sub[season_col], sub[goals_col],
                                       "Mùa giải","Bàn thắng", f"13_goals_by_season_{stg.lower()}.png", rotate_xticks=True)
            # By club (average per season if both cols exist)
            if club_col and goals_col:
                club_stage = ggr.groupby([club_col,"_stage"])[goals_col].sum().reset_index()
                club_stage_pivot = club_stage.pivot(index=club_col, columns="_stage", values=goals_col).fillna(0)
                club_stage_pivot.to_csv(os.path.join(OUTPUT_DIR,"13_club_goals_group_vs_knockout.csv"))
                # Top 15 clubs by knockout goals
                if "Knockout" in club_stage_pivot.columns:
                    top_knock = club_stage_pivot.sort_values("Knockout", ascending=False).head(15)
                    save_bar_plot("Top CLB theo số bàn ở Knock-out",
                                  top_knock.index, top_knock["Knockout"],
                                  "CLB","Bàn thắng KO","13_top_clubs_knockout_goals.png", rotate_xticks=True)

    # 4) Hiệu suất HLV — tỉ lệ thắng (nếu CoachesAppearDetails có cột kết quả)
    if "CoachesAppearDetails" in dfs:
        cad = normalize_cols(dfs["CoachesAppearDetails"].copy())
        coach_col = first_col(cad, equals=("coach","manager","name"))
        result_col = first_col(cad, equals=("result","outcome"))
        win_flag_col = first_col(cad, includes=("win",)) if result_col is None else None
        # Ưu tiên cột 'result' dạng W/D/L
        if coach_col and (result_col or win_flag_col):
            if result_col:
                def is_win(v):
                    if pd.isna(v): return np.nan
                    s = str(v).strip().lower()
                    return 1 if s in ("w","win","won","victory") else (0 if s in ("l","loss","lost","defeat") else np.nan)
                cad["_win"] = cad[result_col].apply(is_win)
            else:
                cad["_win"] = to_num(cad[win_flag_col])
            coach_win = cad.groupby(coach_col)["_win"].mean().dropna().reset_index()
            coach_win.columns = [coach_col,"win_rate"]
            coach_cnt = cad.groupby(coach_col)["_win"].count().reset_index(name="matches")
            coach_stats = pd.merge(coach_win, coach_cnt, on=coach_col)
            # Lọc HLV có >= 20 trận để bớt nhiễu
            coach_stats = coach_stats[coach_stats["matches"]>=20].sort_values("win_rate", ascending=False)
            coach_stats.to_csv(os.path.join(OUTPUT_DIR,"14_coach_win_rate.csv"), index=False)
            top15 = coach_stats.head(15)
            save_bar_plot("Top HLV theo tỷ lệ thắng (>=20 trận)", top15[coach_col], top15["win_rate"],
                          "HLV","Tỷ lệ thắng","14_top_coach_win_rate.png", rotate_xticks=True)

    # 5) Heatmap Quốc gia × Danh hiệu/Điểm (nếu có)
    if "AllTimeRankingByCountry" in dfs:
        ctry = normalize_cols(dfs["AllTimeRankingByCountry"].copy())
        c_col = first_col(ctry, equals=("country","nation","country_name"))
        metric = first_col(ctry, includes=("title",)) or first_col(ctry, includes=("pts","point"))
        if c_col and metric:
            ctry[metric] = to_num(ctry[metric])
            top = ctry.sort_values(metric, ascending=False).head(20)[[c_col, metric]]
            # heatmap 1 cột thì hơi phí, nên ta pivot giả (một hàng duy nhất). Thay vào đó, vẽ bar + ma trận hàng=quốc gia
            save_bar_plot("Top 20 quốc gia theo thước đo", top[c_col], top[metric],
                          "Quốc gia","Giá trị","15_country_metric_bar.png", rotate_xticks=True)
            # Heatmap: quốc gia (y) × 1 metric (x)
            mat = top[[metric]].values  # shape (n,1)
            save_heatmap(mat, [metric], list(top[c_col]), "Heatmap quốc gia × metric", "15_country_metric_heatmap.png")

    # 6) Head-to-Head (nếu có cột home/away hoặc team1/team2 trong PlayerGoalDetails hay CoachesAppearDetails)
    def h2h_from_df(df, cols):
        a,b = cols
        sub = df.dropna(subset=[a,b]).copy()
        pairs = (sub.groupby([a,b]).size().reset_index(name="count"))
        # để không trùng A-B & B-A, ta chuẩn hóa cặp theo tuple sorted
        pairs["_key"] = pairs.apply(lambda r: tuple(sorted([str(r[a]), str(r[b])])), axis=1)
        agg = pairs.groupby("_key")["count"].sum().reset_index()
        agg[[a,b]] = pd.DataFrame(agg["_key"].tolist(), index=agg.index)
        return agg[[a,b,"count"]].sort_values("count", ascending=False)

    used = False
    # Thử trên PlayerGoalDetails
    if "PlayerGoalDetails" in dfs:
        pgd = normalize_cols(dfs["PlayerGoalDetails"].copy())
        for cols in [("home_team","away_team"), ("home","away"), ("team1","team2"), ("club1","club2")]:
            if all(c in pgd.columns for c in cols):
                h2h = h2h_from_df(pgd, cols)
                h2h.to_csv(os.path.join(OUTPUT_DIR, "16_head_to_head_pairs.csv"), index=False)
                save_bar_plot("Top 20 cặp đối đầu nhiều nhất",
                              h2h.head(20)[cols[0]]+" vs "+h2h.head(20)[cols[1]],
                              h2h.head(20)["count"], "Cặp CLB","Số lần gặp","16_head_to_head_top20.png", rotate_xticks=True)
                used = True
                break
    # Nếu chưa được, thử CoachesAppearDetails
    if (not used) and "CoachesAppearDetails" in dfs:
        cad = normalize_cols(dfs["CoachesAppearDetails"].copy())
        for cols in [("home_team","away_team"), ("home","away"), ("team1","team2"), ("club1","club2")]:
            if all(c in cad.columns for c in cols):
                h2h = h2h_from_df(cad, cols)
                h2h.to_csv(os.path.join(OUTPUT_DIR, "16_head_to_head_pairs.csv"), index=False)
                save_bar_plot("Top 20 cặp đối đầu nhiều nhất",
                              h2h.head(20)[cols[0]]+" vs "+h2h.head(20)[cols[1]],
                              h2h.head(20)["count"], "Cặp CLB","Số lần gặp","16_head_to_head_top20.png", rotate_xticks=True)
                break

# ------------------------ Main ------------------------
def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ensure_output_dir()

    # Load datasets
    dfs = {}
    for name, fname in CSV_FILES.items():
        path = os.path.join(base_dir, fname)
        if not os.path.exists(path):
            print(f"[WARN] Không tìm thấy file: {fname}")
            continue
        try:
            df = read_csv_robust(path)
            dfs[name] = df
            print(f"[OK] {fname}: {df.shape[0]} rows, {df.shape[1]} cols")
        except Exception as e:
            print(f"[WARN] Lỗi đọc {fname}: {e}")

    # Base + Extended analyses
    base_analyses(dfs)
    extended_analyses(dfs)

    # README
    readme = textwrap.dedent("""
    # UCL Results (Extended) — What's inside

    Cơ bản:
    - 00_schema_snapshot.csv
    - 01_top20_clubs_by_points.*
    - 02_top20_clubs_by_titles.*
    - 03_top20_countries_by_titles.*
    - 04_top20_goal_scorers.*
    - 05_top20_player_appearances.*
    - 06_top20_coach_appearances.*
    - 07_goal_minute_distribution.*  (+ bins 5 phút)
    - 08_goals_by_season.*
    - 09_club_efficiency.*
    - 10_country_titles_table.csv

    Mở rộng:
    - 11_goal_golden_minutes_bins.* — Phút vàng ghi bàn (0-15 ... 90+)
    - 12_top5_scorers_trend_by_season.* — Xu hướng bàn của Top 5 cầu thủ theo mùa
    - 13_goals_by_season_and_stage.* — So sánh Group vs Knockout theo mùa + theo CLB (nếu có)
    - 14_coach_win_rate.* — Tỷ lệ thắng của HLV (>=20 trận, nếu có result)
    - 15_country_metric_*.* — Bar + Heatmap theo metric (titles/points)
    - 16_head_to_head_*.* — Cặp đối đầu nhiều nhất (nếu có cột home/away)

    Lưu ý: Một số biểu đồ/bảng chỉ sinh ra nếu tìm thấy các cột phù hợp trong dữ liệu của bạn.
    """).strip()
    with open(os.path.join(OUTPUT_DIR, "README.txt"), "w", encoding="utf-8") as f:
        f.write(readme)

    # Zip
    zip_path = os.path.join(os.getcwd(), "ucl_results_plus.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(OUTPUT_DIR):
            for fn in files:
                full = os.path.join(root, fn)
                arcname = os.path.relpath(full, OUTPUT_DIR)
                zf.write(full, arcname)
    print(f"[DONE] Kết quả: {OUTPUT_DIR}")
    print(f"[DONE] ZIP: {zip_path}")

if __name__ == "__main__":
    sys.exit(main())
