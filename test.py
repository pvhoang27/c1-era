import pandas as pd

# Danh sách các bảng mã phổ biến cần thử
encodings_to_try = ['utf-8', 'utf-8-sig', 'latin1', 'cp1252', 'utf-16']

# Tên tệp tin gây ra lỗi
file_to_check = "AllTimeRankingByClub.csv"

print(f"--- Bắt đầu kiểm tra tệp: {file_to_check} ---")

# Vòng lặp để thử từng bảng mã
for enc in encodings_to_try:
    try:
        print(f"Đang thử với bảng mã: '{enc}'...", end='')
        # Thử đọc chỉ một dòng đầu tiên để kiểm tra
        pd.read_csv(file_to_check, encoding=enc, nrows=1)
        print(f" THÀNH CÔNG! Bảng mã '{enc}' hoạt động tốt.")
        # Nếu thành công, chúng ta có thể dừng lại
        break 
    except Exception as e:
        # Nếu có lỗi, in ra thông báo lỗi
        print(f" THẤT BẠI. Lỗi: {e}")

print("--- Quá trình kiểm tra đã hoàn tất. ---")