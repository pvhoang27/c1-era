import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import re

# --- BƯỚC 1: ĐỌC VÀ LÀM SẠCH DỮ LIỆU ---

print("Bắt đầu quá trình...")

# Tạo thư mục để lưu kết quả phân tích
output_folder = 'analysis_results'
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# Tải các bộ dữ liệu với đúng bảng mã đã được xác định là 'latin1'
try:
    print("➡️ Đang tải các tệp dữ liệu chính...")
    df_club_rank = pd.read_csv("AllTimeRankingByClub.csv", encoding='latin1')
    df_country_rank = pd.read_csv("AllTimeRankingByCountry.csv", encoding='latin1')
    df_coach_appear = pd.read_csv("CoachesAppearTotals.csv", encoding='latin1')
    df_player_appear = pd.read_csv("PlayerAppearTotals.csv", encoding='latin1')
    df_player_goals = pd.read_csv("PlayerGoalTotals.csv", encoding='latin1')
    df_goal_stats = pd.read_csv("GoalStatsPerGroupRound.csv", encoding='latin1')
    
    # Đọc tệp TopGoalScorer.csv gốc để làm sạch
    print("➡️ Đang đọc và làm sạch tệp TopGoalScorer.csv...")
    df_top_scorer_raw = pd.read_csv("TopGoalScorer.csv", encoding='latin1')

    # Xử lý làm sạch dữ liệu từ tệp TopGoalScorer.csv
    years, players, clubs, goals, appearances = [], [], [], [], []
    current_year = None
    for i in range(0, len(df_top_scorer_raw), 5):
        chunk = df_top_scorer_raw.iloc[i:i+5]
        if chunk.empty or len(chunk) < 5: continue
        
        year_info = chunk.iloc[0]['0']
        if isinstance(year_info, str) and re.match(r'\d{4}/\d{2}', year_info.strip()):
            current_year = year_info.strip()

        player_info = str(chunk.iloc[1]['0']).strip()
        club_info = str(chunk.iloc[2]['0']).strip()
        goals_info = str(chunk.iloc[3]['0'])
        
        goals_val, appearances_val = None, None
        
        # Cố gắng trích xuất bàn thắng và số lần ra sân
        goals_match = re.search(r'(\d+)\s*goals', goals_info)
        if goals_match:
            goals_val = goals_match.group(1)
        
        appearances_info = str(chunk.iloc[4]['0'])
        appearances_match = re.search(r'(\d+)\s*appearances', appearances_info)
        if appearances_match:
            appearances_val = appearances_match.group(1)

        # Xử lý các trường hợp đặc biệt
        if "goals (" in goals_info and "appearances" in goals_info:
             match = re.search(r'(\d+)\s*goals\s*\((\d+)\s*appearances', goals_info)
             if match:
                 goals_val, appearances_val = match.groups()

        if player_info and player_info != 'nan':
            years.append(current_year)
            players.append(player_info)
            clubs.append(club_info)
            goals.append(goals_val)
            appearances.append(appearances_val)

    # Tạo DataFrame đã được làm sạch
    df_top_scorer = pd.DataFrame({
        'Year': years, 'Player': players, 'Club': clubs,
        'Goals': pd.to_numeric(goals), 'Appearances': pd.to_numeric(appearances)
    })
    
    print("✅ Dọn dẹp và tải dữ liệu thành công! Bắt đầu phân tích...")

    # --- BƯỚC 2: PHÂN TÍCH VÀ VẼ BIỂU ĐỒ ---

    # --- Phân tích 1: Top 10 Câu Lạc Bộ theo Danh hiệu ---
    plt.figure(figsize=(12, 8))
    sns.barplot(x='Titles', y='Club', data=df_club_rank.nlargest(10, 'Titles'), palette='viridis')
    plt.title('Top 10 Câu Lạc Bộ Theo Số Lượng Danh Hiệu', fontsize=16)
    plt.xlabel('Số Lượng Danh Hiệu', fontsize=12)
    plt.ylabel('Câu Lạc Bộ', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, 'top_10_clubs_by_titles.png'))
    plt.close()

    # --- Phân tích 2: Top 10 Quốc Gia theo Danh hiệu ---
    plt.figure(figsize=(12, 8))
    sns.barplot(x='Titles', y='Country', data=df_country_rank.nlargest(10, 'Titles'), palette='plasma')
    plt.title('Top 10 Quốc Gia Theo Số Lượng Danh Hiệu', fontsize=16)
    plt.xlabel('Số Lượng Danh Hiệu', fontsize=12)
    plt.ylabel('Quốc Gia', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, 'top_10_countries_by_titles.png'))
    plt.close()

    # --- Phân tích 3: Top 10 Huấn Luyện Viên theo Số lần xuất hiện ---
    plt.figure(figsize=(12, 8))
    sns.barplot(x='Appearance', y='Coach', data=df_coach_appear.nlargest(10, 'Appearance'), palette='magma')
    plt.title('Top 10 Huấn Luyện Viên Theo Số Lần Dẫn Dắt', fontsize=16)
    plt.xlabel('Số Lần Dẫn Dắt', fontsize=12)
    plt.ylabel('Huấn Luyện Viên', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, 'top_10_coaches_by_appearances.png'))
    plt.close()

    # --- Phân tích 4: Top 10 Cầu Thủ theo Số lần ra sân ---
    plt.figure(figsize=(12, 8))
    sns.barplot(x='Appearances', y='Player', data=df_player_appear.nlargest(10, 'Appearances'), palette='cividis')
    plt.title('Top 10 Cầu Thủ Theo Số Lần Ra Sân', fontsize=16)
    plt.xlabel('Số Lần Ra Sân', fontsize=12)
    plt.ylabel('Cầu Thủ', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, 'top_10_players_by_appearances.png'))
    plt.close()

    # --- Phân tích 5: Top 10 Cầu Thủ theo Số bàn thắng ---
    plt.figure(figsize=(12, 8))
    sns.barplot(x='Goals', y='Player', data=df_player_goals.nlargest(10, 'Goals'), palette='inferno')
    plt.title('Top 10 Cầu Thủ Ghi Nhiều Bàn Thắng Nhất', fontsize=16)
    plt.xlabel('Số Bàn Thắng', fontsize=12)
    plt.ylabel('Cầu Thủ', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, 'top_10_players_by_goals.png'))
    plt.close()

    # --- Phân tích 6: Xu hướng bàn thắng trung bình mỗi trận ---
    df_goal_stats_cleaned = df_goal_stats[pd.to_numeric(df_goal_stats['Av'], errors='coerce').notna()].copy()
    df_goal_stats_cleaned['Av'] = pd.to_numeric(df_goal_stats_cleaned['Av'])
    plt.figure(figsize=(15, 8))
    sns.lineplot(x='Season', y='Av', data=df_goal_stats_cleaned, marker='o', color='royalblue')
    plt.title('Bàn Thắng Trung Bình Mỗi Trận Qua Các Mùa Giải', fontsize=16)
    plt.xlabel('Mùa Giải', fontsize=12)
    plt.ylabel('Bàn Thắng Trung Bình', fontsize=12)
    plt.xticks(rotation=45)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, 'average_goals_per_season.png'))
    plt.close()

    # --- Phân tích 7: Cầu thủ đoạt nhiều danh hiệu Vua phá lưới nhất ---
    top_scorer_counts = df_top_scorer['Player'].value_counts().nlargest(10)
    plt.figure(figsize=(12, 8))
    sns.barplot(y=top_scorer_counts.index, x=top_scorer_counts.values, palette='rocket')
    plt.title('Những Cầu Thủ Giành Nhiều Danh Hiệu Vua Phá Lưới Nhất', fontsize=16)
    plt.xlabel('Số Lần Giành Danh Hiệu', fontsize=12)
    plt.ylabel('Cầu Thủ', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, 'most_top_scorer_awards.png'))
    plt.close()

    print(f"🎉 Phân tích đã hoàn thành. Tất cả các biểu đồ đã được lưu vào thư mục '{output_folder}'.")

except FileNotFoundError as e:
    print(f"LỖI: KHÔNG TÌM THẤY TỆP. Hãy đảm bảo các tệp CSV gốc nằm trong cùng thư mục với tệp script.")
    print(f"Chi tiết tệp bị thiếu: {e}")
except Exception as e:
    print(f"Đã xảy ra một lỗi không mong muốn: {e}")