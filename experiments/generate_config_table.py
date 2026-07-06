import os
import matplotlib.pyplot as plt

# Table data
data = [
    ["Mạng xã hội (SNAP)", "Epinions, Slashdot, Signed Slashdot", "Mạng thế giới thực"],
    ["Số đỉnh / Số cạnh con", "150 đỉnh / 1,467; 680; 400 cạnh", "BFS trích xuất"],
    ["Số đỉnh / Số cạnh lớn", "75,879 / 508,837; 82,168 / 948,464", "Mạng đầy đủ"],
    ["Số chiến dịch (k)", "3", "Android, iOS, Custom"],
    ["Trọng số ưu tiên (lambda)", "[1.5, 1.0, 0.7]", "Độ quan trọng chiến dịch"],
    ["Ngân sách hạt giống (B)", "[5, 10, 15, 20, 25, 30]", "Số hạt giống tối đa"],
    ["Số lần mô phỏng MC", "50", "Đánh giá kỳ vọng"],
    ["Số lần chạy độc lập", "5", "Trung bình sai số"],
    ["Hệ số nhiễu (epsilon)", "0.3", "Nhiễu xấp xỉ hàm"],
    ["Mô hình nhiễu", "MaxG (Phần tử lớn), MeanG (Trung bình)", "Mô phỏng thực tế"],
    ["k-Submodular (Đề xuất)", "Lazy Evaluation, Hàng đợi ưu tiên", "Thuật toán Greedy toàn cục"],
    ["Selfish MO (Baseline)", "Xoay vòng Greedy độc lập", "Tham lam cục bộ"],
    ["NSGA-II (Baseline)", "Kích thước quần thể = 20, Thế hệ = 12", "Thuật toán tiến hóa"],
    ["Degree / Random", "Bậc ra lớn nhất / Lựa chọn ngẫu nhiên", "Heuristic chuẩn"]
]

columns = ["Tham số / Thuật toán", "Cấu hình thực nghiệm", "Ghi chú / Ý nghĩa"]

# Create figure
fig, ax = plt.subplots(figsize=(10, 6.5))
ax.axis('off')

# Design table
table = ax.table(cellText=data, colLabels=columns, loc='center', cellLoc='left')
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1.2, 1.6) # scale rows/columns for breathing room

# Styling
for key, cell in table.get_celld().items():
    cell.set_edgecolor('#cccccc')
    row, col = key
    if row == 0:
        cell.set_text_props(weight='bold', color='white')
        cell.set_facecolor('#1f77b4') # Dark blue header
    else:
        if row % 2 == 0:
            cell.set_facecolor('#f7f9fa') # Zebra striping
        else:
            cell.set_facecolor('white')

plt.title("Bảng Cấu Hình Tham Số Thực Nghiệm Các Phương Pháp (TCIM Benchmarks)", fontsize=14, weight='bold', pad=20)
plt.tight_layout()

# Save image
os.makedirs("results", exist_ok=True)
plot_path = "results/experimental_config_table.png"
plt.savefig(plot_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"Generated table image at: {plot_path}")
