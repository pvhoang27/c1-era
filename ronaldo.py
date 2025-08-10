#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
UCL — Cristiano Ronaldo Focused EDA
- Đọc các CSV (tự dò encoding UTF-16/UTF-8/Latin1).
- Phân tích chuyên sâu cho Cristiano Ronaldo:
  * Tổng bàn, bàn theo mùa
  * Phân bố phút ghi bàn + "phút vàng"
  * Đối thủ ưa thích (gặp và ghi nhiều bàn nhất)
  * Bàn theo CLB (khi anh ấy khoác áo)
  * So sánh Group vs Knock-out (nếu có cột round/stage)
  * Xuất hiện & hiệu suất cơ bản (nếu có bảng appearances)
- Lưu tất cả bảng/ảnh vào 1 thư mục + nén zip.
- Chỉ dùng matplotlib (không seaborn).
- Giả định các CSV ở cùng thư mục với file code này.
"""

import os, sys, zipfile, textwrap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ======================== CẤU HÌNH ========================
OUTPUT_DIR = "ucl_cristiano_ronaldo"
PLAYER_NAME = "cristiano ronaldo"   # có thể đổi sang "lionel messi" nếu muốn

CSV_FILES = {
    "AllTimeRankingByClub": "AllTimeRankingByClub.csv",
    "GoalStatsPerGroupRound": "GoalStatsPerGroupRound.csv",
    "PlayerGoalDetails": "PlayerGoalDetails.csv",
    "PlayerGoalTotals": "PlayerGoalTotals.csv",
    "PlayerAppearDetails": "PlayerAppearDetails.csv",
    "PlayerAppearTotals": "PlayerAppearTotals.csv",
}

# ======================== TIỆN ÍCH ========================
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

def norm_cols(df):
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

def save_bar(title, x, y, xlabel, ylabel, fname, rotate=False):
    plt.figure()
    plt.bar(x, y)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if rotate:
        plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, fname), dpi=160)
    plt.close()

def save_line(title, x, series_dict, xlabel, ylabel, fname, rotate=False, legend=True):
    plt.figure()
    for label, y in series_dict.items():
        plt.plot(x, y, label=str(label))
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if rotate:
        plt.xticks(rotation=45, ha="right")
    if legend:
        plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, fname), dpi=160)
    plt.close()

def save_hist(title, data, xlabel, ylabel, fname, bins=30):
    plt.figure()
    data = pd.Series(data).dropna()
    plt.hist(data, bins=bins)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, fname), dpi=160)
    plt.close()

# ======================== PHÂN TÍCH ========================
def analyze_ronaldo(dfs):
    # ----- Snapshot schema -----
    schema_rows = []
    for name, df in dfs.items():
        schema_rows.append({
            "dataset": name,
            "rows": len(df),
            "cols": df.shape[1],
            "columns_preview": ", ".join(map(str, df.columns[:10])) + ("..." if len(df.columns) > 10 else "")
        })
    pd.DataFrame(schema_rows).to_csv(os.path.join(OUTPUT_DIR, "00_schema_snapshot.csv"), index=False)

    # ----- 1) PlayerGoalDetails: gốc cho goals -----
    if "PlayerGoalDetails" in dfs:
        pgd = norm_cols(dfs["PlayerGoalDetails"].copy())
        player_col = first_col(pgd, equals=("player","name","player_name"))
        season_col = first_col(pgd, includes=("season",))
        minute_col = first_col(pgd, equals=("minute","min"))
        opp_col = first_col(pgd, equals=("opponent","opponent_team","against","vs","rival","opponent_club"))
        team_col = first_col(pgd, equals=("club","team","club_name","team_name"))

        if player_col is not None:
            pgd["_p"] = pgd[player_col].astype(str).str.lower()
            me = pgd[pgd["_p"] == PLAYER_NAME].copy()

            # 1.1 Tổng bàn
            total_goals = len(me)
            pd.DataFrame([{"player": PLAYER_NAME.title(), "total_goals": total_goals}]) \
              .to_csv(os.path.join(OUTPUT_DIR, "01_total_goals.csv"), index=False)

            # 1.2 Bàn theo mùa
            if season_col:
                g_by_season = me.groupby(season_col).size().reset_index(name="goals").sort_values(season_col)
                g_by_season.to_csv(os.path.join(OUTPUT_DIR, "01_goals_by_season.csv"), index=False)
                save_bar("Cristiano Ronaldo — Bàn theo mùa", g_by_season[season_col], g_by_season["goals"],
                         "Mùa giải", "Bàn thắng", "01_goals_by_season.png", rotate=True)

            # 1.3 Phân bố phút ghi bàn
            if minute_col:
                def parse_minute(x):
                    if pd.isna(x): return np.nan
                    s = str(x)
                    if "+" in s: s = s.split("+")[0]
                    return pd.to_numeric(s, errors="coerce")
                me["_min"] = me[minute_col].apply(parse_minute)
                save_hist("Cristiano Ronaldo — Phân bố phút ghi bàn", me["_min"],
                          "Phút", "Số bàn", "01_minute_distribution.png", bins=30)

                # "Phút vàng" (0-15,16-30,...,90+)
                bins = [0,15,30,45,60,75,90,120]
                labels = ["0-15","16-30","31-45","46-60","61-75","76-90","90+"]
                cats = pd.cut(me["_min"].dropna(), bins=bins, labels=labels, right=True, include_lowest=True)
                golden = cats.value_counts().reindex(labels).fillna(0).astype(int).reset_index()
                golden.columns = ["minute_bin","goals"]
                golden.to_csv(os.path.join(OUTPUT_DIR, "01_golden_minutes.csv"), index=False)
                save_bar("Cristiano Ronaldo — Phút vàng ghi bàn", golden["minute_bin"], golden["goals"],
                         "Khoảng phút", "Số bàn", "01_golden_minutes.png")

            # 1.4 Đối thủ ưa thích (ghi bàn nhiều nhất)
            if opp_col:
                fav = me.groupby(opp_col).size().reset_index(name="goals") \
                        .sort_values("goals", ascending=False)
                fav.to_csv(os.path.join(OUTPUT_DIR, "01_favourite_opponents.csv"), index=False)
                top15 = fav.head(15)
                save_bar("Cristiano Ronaldo — Đối thủ ưa thích (Top 15)", top15[opp_col], top15["goals"],
                         "Đối thủ", "Bàn thắng", "01_fav_opponents_top15.png", rotate=True)

            # 1.5 Bàn theo CLB mà CR7 khoác áo
            if team_col:
                by_club = me.groupby(team_col).size().reset_index(name="goals") \
                            .sort_values("goals", ascending=False)
                by_club.to_csv(os.path.join(OUTPUT_DIR, "01_goals_by_his_club.csv"), index=False)
                save_bar("Cristiano Ronaldo — Bàn theo CLB (anh từng khoác áo)", by_club[team_col], by_club["goals"],
                         "CLB", "Bàn thắng", "01_goals_by_his_club.png", rotate=True)

    # ----- 2) Group vs Knock-out (GoalStatsPerGroupRound) -----
    if "GoalStatsPerGroupRound" in dfs and "PlayerGoalDetails" in dfs:
        # cố gắng suy ra đóng góp của CR7 theo stage nếu cột team + round có
        ggr = norm_cols(dfs["GoalStatsPerGroupRound"].copy())
        pgd = norm_cols(dfs["PlayerGoalDetails"].copy())

        round_col = first_col(ggr, includes=("round","stage"))
        goals_col = first_col(ggr, includes=("goal","total"))
        season_col_ggr = first_col(ggr, includes=("season",))
        club_col_ggr = first_col(ggr, equals=("club","team","club_name","team_name"))

        player_col_pgd = first_col(pgd, equals=("player","name","player_name"))
        season_col_pgd = first_col(pgd, includes=("season",))
        team_col_pgd = first_col(pgd, equals=("club","team","club_name","team_name"))

        # tag stage
        def stage_tag(v):
            if pd.isna(v): return np.nan
            s = str(v).lower()
            if "group" in s: return "Group"
            if any(k in s for k in ["round_of","quarter","semi","final","knock","playoff"]): return "Knockout"
            return "Other"

        if (round_col and season_col_ggr and club_col_ggr and
            player_col_pgd and season_col_pgd and team_col_pgd):

            pgd["_p"] = pgd[player_col_pgd].astype(str).str.lower()
            me = pgd[pgd["_p"] == PLAYER_NAME].copy()

            # Tổng bàn CR7 theo (mùa, CLB) => dùng để tham chiếu vào GGR
            me["_season"] = me[season_col_pgd]
            me["_club"] = me[team_col_pgd].astype(str).str.lower()
            cr7_season_club_goals = me.groupby(["_season","_club"]).size().reset_index(name="goals")

            # Từ GGR lấy goals theo (mùa, CLB, stage)
            ggr["_stage"] = ggr[round_col].apply(stage_tag)
            ggr["_club"] = ggr[club_col_ggr].astype(str).str.lower()
            if goals_col in ggr.columns:
                ggr[goals_col] = to_num(ggr[goals_col])
            ggr_agg = ggr.groupby([season_col_ggr, "_club", "_stage"])[goals_col].sum().reset_index()
            ggr_agg.columns = ["season","club","stage","club_goals"]

            # Join để xem mùa nào/CLB nào CR7 có bàn và CLB đó ghi bao nhiêu ở Group/KO
            merged = pd.merge(cr7_season_club_goals, ggr_agg, left_on=["_season","_club"],
                              right_on=["season","club"], how="left")
            merged.to_csv(os.path.join(OUTPUT_DIR, "02_cr7_season_club_vs_stage.csv"), index=False)

            # Tổng hợp theo stage (số bàn CR7 ở mùa/CLB mà stage có ghi nhận)
            stage_sum = merged.groupby("stage")["goals"].sum().reset_index().sort_values("goals", ascending=False)
            stage_sum.to_csv(os.path.join(OUTPUT_DIR, "02_cr7_goals_group_vs_knockout.csv"), index=False)
            if len(stage_sum):
                save_bar("Cristiano Ronaldo — Bàn theo Group/Knockout (ước lượng theo mùa/CLB)",
                         stage_sum["stage"], stage_sum["goals"],
                         "Stage", "Bàn thắng", "02_cr7_group_vs_knockout.png")

    # ----- 3) PlayerAppearTotals (nếu có) -----
    if "PlayerAppearTotals" in dfs:
        pat = norm_cols(dfs["PlayerAppearTotals"].copy())
        player_col = first_col(pat, equals=("player","name","player_name"))
        apps_col = first_col(pat, includes=("appear",))
        goals_col = first_col(pat, includes=("goal","total"))
        if player_col:
            pat["_p"] = pat[player_col].astype(str).str.lower()
            me = pat[pat["_p"] == PLAYER_NAME].copy()
            if apps_col and apps_col in me.columns:
                me[apps_col] = to_num(me[apps_col])
            if goals_col and goals_col in me.columns:
                me[goals_col] = to_num(me[goals_col])
            if not me.empty:
                me.to_csv(os.path.join(OUTPUT_DIR, "03_cr7_appear_totals_raw.csv"), index=False)
                # Nếu có cả goals & appearances => hiệu suất
                if apps_col and goals_col and apps_col in me.columns and goals_col in me.columns:
                    try:
                        total_apps = to_num(me[apps_col]).sum()
                        total_goals = to_num(me[goals_col]).sum()
                        gpg = float(total_goals) / float(total_apps) if total_apps and total_apps > 0 else np.nan
                        pd.DataFrame([{
                            "player": PLAYER_NAME.title(),
                            "total_appearances": total_apps,
                            "total_goals": total_goals,
                            "goals_per_appearance": gpg
                        }]).to_csv(os.path.join(OUTPUT_DIR, "03_cr7_efficiency.csv"), index=False)
                    except Exception:
                        pass

# ======================== MAIN ========================
def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ensure_out()

    # Đọc dữ liệu
    dfs = {}
    for k, v in CSV_FILES.items():
        path = os.path.join(base_dir, v)
        if not os.path.exists(path):
            print(f"[WARN] Không tìm thấy file: {v}")
            continue
        try:
            dfs[k] = read_csv_robust(path)
            print(f"[OK] {v}: {dfs[k].shape}")
        except Exception as e:
            print(f"[WARN] Lỗi đọc {v}: {e}")

    # Phân tích
    analyze_ronaldo(dfs)

    # README
    readme = textwrap.dedent(f"""
    # UCL — Cristiano Ronaldo Focused EDA

    Output trong thư mục `{OUTPUT_DIR}`:
    - 00_schema_snapshot.csv — tổng quan các dataset đã đọc.
    - 01_total_goals.csv — tổng số bàn của Cristiano Ronaldo.
    - 01_goals_by_season.* — bàn theo mùa (CSV + PNG).
    - 01_minute_distribution.png — histogram phút ghi bàn.
    - 01_golden_minutes.* — "phút vàng" (0-15,16-30,...,90+).
    - 01_favourite_opponents.* — đối thủ bị ghi bàn nhiều nhất (nếu có cột đối thủ).
    - 01_goals_by_his_club.* — số bàn khi CR7 khoác các CLB khác nhau (nếu có).
    - 02_cr7_season_club_vs_stage.csv — join mùa/CLB của CR7 với thống kê stage của CLB (nếu có).
    - 02_cr7_goals_group_vs_knockout.* — tổng hợp Group vs Knockout (ước lượng từ dữ liệu).
    - 03_cr7_appear_totals_raw.csv — thống kê appearances (nếu có).
    - 03_cr7_efficiency.csv — hiệu suất g/bàn trên mỗi lần ra sân (nếu có).

    Ghi chú: Một số file chỉ sinh nếu cột tương ứng có trong dữ liệu của bạn.
    """).strip()
    with open(os.path.join(OUTPUT_DIR, "README.txt"), "w", encoding="utf-8") as f:
        f.write(readme)

    # ZIP
    zip_path = os.path.join(os.getcwd(), f"{OUTPUT_DIR}.zip")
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
