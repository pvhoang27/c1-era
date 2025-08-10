import pandas as pd
import matplotlib.pyplot as plt
import os
import re

# Tạo thư mục để lưu kết quả
output_folder = 'ket_qua_phan_tich'
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# --- 1. Tải và làm sạch dữ liệu ---

# Tải tất cả các file CSV
try:
    df_club_rank = pd.read_csv('AllTimeRankingByClub.csv')
    df_country_rank = pd.read_csv('AllTimeRankingByCountry.csv')
    df_coach_appear_total = pd.read_csv('CoachesAppearTotals.csv')
    df_player_appear_total = pd.read_csv('PlayerAppearTotals.csv')
    df_player_goal_total = pd.read_csv('PlayerGoalTotals.csv')
    df_goal_stats = pd.read_csv('GoalStatsPerGroupRound.csv')
    df_top_scorer_raw = pd.read_csv('TopGoalScorer.csv', header=None)
except FileNotFoundError as e:
    print(f"Lỗi: Không tìm thấy tệp {e.filename}. Vui lòng đảm bảo tất cả các tệp CSV đều có trong thư mục dự án.")
    # Thoát nếu không có file
    exit()


# Xử lý tệp TopGoalScorer.csv có cấu trúc đặc biệt
def parse_top_scorer(df_raw):
    data = []
    current_year = ""
    for i in range(0, len(df_raw), 5):
        # Sử dụng .iloc để truy cập an toàn và chuyển đổi sang chuỗi
        block = df_raw.iloc[i:i+5, 6].astype(str).tolist()
        try:
            year = block[0]
            player = block[1].strip()
            club = block[2].strip()
            goals_str = block[3]
            appearances_str = block[4]

            # Dùng regex để trích xuất số một cách an toàn
            goals = int(re.search(r'\d+', goals_str).group()) if re.search(r'\d+', goals_str) else 0
            appearances = int(re.search(r'\d+', appearances_str).group()) if re.search(r'\d+', appearances_str) else 0

            # Xử lý trường hợp năm bị lặp lại (dành cho đồng vua phá lưới)
            if "nan" not in year and year:
                 current_year = year

            data.append([current_year, player, club, goals, appearances])
        except (IndexError, AttributeError, ValueError) as e:
            # Bỏ qua các khối dữ liệu không hợp lệ một cách lặng lẽ
            continue
    df_cleaned = pd.DataFrame(data, columns=['Year', 'Player', 'Club', 'Goals', 'Appearances'])
    # Xóa các dòng mà tên cầu thủ là 'nan' (chuỗi)
    df_cleaned = df_cleaned[df_cleaned['Player'] != 'nan']
    return df_cleaned

df_top_scorer = parse_top_scorer(df_top_scorer_raw)
# Lưu tệp đã làm sạch vào thư mục kết quả
df_top_scorer.to_csv(os.path.join(output_folder, 'TopGoalScorer_cleaned.csv'), index=False)


# --- 2. Phân tích và Trực quan hóa ---

# Biểu đồ 1: Top 10 CLB theo điểm số
top_10_clubs = df_club_rank.nlargest(10, 'Pts')
plt.figure(figsize=(12, 8))
plt.barh(top_10_clubs['Club'], top_10_clubs['Pts'], color='skyblue')
plt.xlabel('Điểm số (Pts)')
plt.ylabel('Câu lạc bộ')
plt.title('Top 10 Câu lạc bộ thành công nhất UEFA Champions League (Theo điểm)')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(os.path.join(output_folder, 'top_10_clubs_by_points.png'))
plt.close()
top_10_clubs.to_csv(os.path.join(output_folder, 'top_10_clubs.csv'), index=False)

# Biểu đồ 2: Top 10 Quốc gia theo số danh hiệu
top_10_countries = df_country_rank.nlargest(10, 'Titles')
plt.figure(figsize=(12, 8))
plt.barh(top_10_countries['Country'], top_10_countries['Titles'], color='gold')
plt.xlabel('Số danh hiệu (Titles)')
plt.ylabel('Quốc gia')
plt.title('Top 10 Quốc gia có nhiều danh hiệu UEFA Champions League nhất')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(os.path.join(output_folder, 'top_10_countries_by_titles.png'))
plt.close()
top_10_countries.to_csv(os.path.join(output_folder, 'top_10_countries.csv'), index=False)


# Biểu đồ 3: Top 10 HLV ra sân nhiều nhất
top_10_coaches = df_coach_appear_total.nlargest(10, 'Appearance')
plt.figure(figsize=(12, 8))
plt.barh(top_10_coaches['Coach'], top_10_coaches['Appearance'], color='coral')
plt.xlabel('Số lần ra sân (Appearances)')
plt.ylabel('Huấn luyện viên')
plt.title('Top 10 Huấn luyện viên có số lần xuất hiện nhiều nhất')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(os.path.join(output_folder, 'top_10_coaches_by_appearance.png'))
plt.close()
top_10_coaches.to_csv(os.path.join(output_folder, 'top_10_coaches.csv'), index=False)


# Biểu đồ 4: Top 10 Cầu thủ ra sân nhiều nhất
top_10_players_appear = df_player_appear_total.nlargest(10, 'Appearances')
plt.figure(figsize=(12, 8))
plt.barh(top_10_players_appear['Player'], top_10_players_appear['Appearances'], color='lightgreen')
plt.xlabel('Số lần ra sân (Appearances)')
plt.ylabel('Cầu thủ')
plt.title('Top 10 Cầu thủ ra sân nhiều nhất')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(os.path.join(output_folder, 'top_10_players_by_appearance.png'))
plt.close()
top_10_players_appear.to_csv(os.path.join(output_folder, 'top_10_players_appearance.csv'), index=False)


# Biểu đồ 5: Top 10 Cầu thủ ghi bàn nhiều nhất
top_10_players_goals = df_player_goal_total.nlargest(10, 'Goals')
plt.figure(figsize=(12, 8))
plt.barh(top_10_players_goals['Player'], top_10_players_goals['Goals'], color='dodgerblue')
plt.xlabel('Số bàn thắng (Goals)')
plt.ylabel('Cầu thủ')
plt.title('Top 10 Cầu thủ ghi bàn nhiều nhất')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(os.path.join(output_folder, 'top_10_players_by_goals.png'))
plt.close()
top_10_players_goals.to_csv(os.path.join(output_folder, 'top_10_players_goals.csv'), index=False)


# Biểu đồ 6: Xu hướng bàn thắng qua các mùa giải
# Lọc bỏ các hàng không mong muốn và tạo bản sao để tránh SettingWithCopyWarning
df_goal_stats_filtered = df_goal_stats[~df_goal_stats['Season'].str.contains("Stage", na=False)].copy()
# Trích xuất năm bắt đầu mùa giải để sắp xếp
df_goal_stats_filtered['Year_Start'] = df_goal_stats_filtered['Season'].apply(lambda x: int(x.split('/')[0]))
df_goal_stats_filtered = df_goal_stats_filtered.sort_values('Year_Start')

plt.figure(figsize=(15, 7))
plt.plot(df_goal_stats_filtered['Season'], df_goal_stats_filtered['Gls'], marker='o', linestyle='-')
plt.xlabel('Mùa giải')
plt.ylabel('Tổng số bàn thắng (Gls)')
plt.title('Tổng số bàn thắng tại Champions League qua các mùa giải')
plt.xticks(rotation=90)
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(output_folder, 'goals_trend_over_seasons.png'))
plt.close()

# Biểu đồ 7: Cầu thủ đoạt Vua phá lưới nhiều nhất
top_scorer_counts = df_top_scorer['Player'].value_counts().nlargest(10)
plt.figure(figsize=(12, 8))
top_scorer_counts.sort_values().plot(kind='barh', color='purple')
plt.xlabel('Số lần giành Vua phá lưới')
plt.ylabel('Cầu thủ')
plt.title('Những cầu thủ giành danh hiệu Vua phá lưới nhiều nhất')
plt.tight_layout()
plt.savefig(os.path.join(output_folder, 'most_times_top_scorer.png'))
plt.close()
top_scorer_counts.to_csv(os.path.join(output_folder, 'most_times_top_scorer.csv'))

print(f"Phân tích hoàn tất. Tất cả kết quả và biểu đồ đã được lưu trong thư mục '{output_folder}'.")