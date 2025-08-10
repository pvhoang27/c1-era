# UCL — Cristiano Ronaldo Focused EDA

Output trong thư mục `ucl_cristiano_ronaldo`:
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