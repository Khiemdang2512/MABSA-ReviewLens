# Tích hợp Mô hình Ngôn ngữ Lớn (VLM) trong Phân tích Cảm xúc Khía cạnh Đa phương thức chứa Yếu tố ẩn (MABSA)

> **Báo cáo cuối kì Học phần: Nhập môn Học máy**  
> **Trường Đại học Quy Nhơn — Khoa Sư phạm**  
> **Sinh viên thực hiện:** Đặng Đan Khiêm — Mã SV: `4651130014` — Lớp: `Sư phạm Tin học K46`  
> **Giảng viên hướng dẫn:** TS. Lê Quang Hùng

---

## 1. Giới thiệu đề tài & Đóng góp chính

Trong thương mại điện tử, người mua thường kết hợp **văn bản đánh giá**, **điểm sao** và **ảnh chụp thực tế** (vỏ hộp móp, cáp sạc sờn, sai màu sắc...). Các phương pháp chỉ dựa trên văn bản thường gặp khó khăn trước **khía cạnh ẩn (Implicit Aspect)** khi người dùng không nêu trực tiếp tên thuộc tính (ví dụ: *"Arrived like this today. Very disappointed with how it was handled."*).

Đề tài thực hiện đầy đủ quy trình thực nghiệm và đóng gói sản phẩm gồm:
1. **Chuẩn hóa dữ liệu đa phương thức thực tế:** Từ 1.465 sản phẩm gốc trong **Amazon Sales Dataset (Kaggle)**, lọc sạch và tải ảnh trực tiếp từ CDN Amazon thu được **1.417 bản ghi đa phương thức hợp lệ** (1.304 `product_id` duy nhất, toàn bộ ảnh `.jpg` xác thực bằng Pillow trong `data/images/`), nhận diện **129 mẫu ẩn (`9,10%`)**.
2. **Thực nghiệm đối sánh định lượng A vs B trên 5 mô hình học máy cổ điển** (phân tầng `80/20`: `1.133` train / `284` test, `random_state=42`):
   - **Điều kiện A (Text-Only):** `TF-IDF` unigram + bigram (`500` chiều).
   - **Điều kiện B (Multimodal Early Fusion):** `TF-IDF (500d)` ghép nối `61` đặc trưng thị giác cấp thấp chuẩn hóa `StandardScaler` (`561` chiều).
   - **Phát hiện Khoảng cách phương thức (Modality Gap):** Chỉ **Gaussian Naïve Bayes** cải thiện khi thêm đặc trưng pixel cấp thấp (`51,76% → 53,17%`, `+1,41%`), trong khi 4 mô hình còn lại đều suy giảm (SVM giảm `-8,45%` Accuracy). Kết quả khẳng định cần chuyển ảnh sang biểu diễn ngữ nghĩa bằng VLM thay vì ghép pixel thô.
3. **Tích hợp nguyên mẫu VLM `Qwen2.5-VL-3B-Instruct` & Ứng dụng web ReviewLens (`app.py`):** Sinh mô tả ảnh khách quan (*Semantic Captioning*), hợp nhất suy luận khía cạnh ẩn ra cấu trúc JSON 5 khóa (`aspect`, `sentiment`, `implicit`, `evidence`, `uncertainty`), và cung cấp giao diện **Streamlit** gồm 4 phân hệ tương tác.

---

## 2. Kết quả thực nghiệm (n = 284 tập kiểm thử)

Số liệu lưu trữ minh bạch tại [`data/experimental_results.json`](data/experimental_results.json):

| Mô hình thuật toán | Acc ĐK A (%) | Acc ĐK B (%) | Δ Accuracy | Macro-F1 A (%) | Macro-F1 B (%) | Δ Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 67,96 | 65,49 | −2,46% | 54,72 | 51,17 | −3,55% |
| **Support Vector Machine (SVM)** | **71,13** | 62,68 | −8,45% | 60,28 | 43,88 | −16,40% |
| Random Forest Classifier | 65,85 | 65,14 | −0,70% | 47,72 | 47,33 | −0,38% |
| **Gaussian Naïve Bayes** | 51,76 | **53,17** | **+1,41%** | 47,87 | **48,88** | **+1,01%** |
| **Multi-Layer Perceptron (MLP)** | 65,85 | 64,44 | −1,41% | **60,53** | 54,36 | −6,17% |

---

## 3. Cấu trúc kho lưu trữ

```text
.
├── app.py                                 # Ứng dụng web ReviewLens (Streamlit 4 phân hệ)
├── colab_script.py                        # Kịch bản chạy trọn vẹn thực nghiệm (Colab / Local)
├── Thuc_nghiem_MABSA_DangDanKhiem.ipynb   # Sổ tay thực nghiệm tương tác Google Colab / Kaggle
├── requirements.txt                       # Danh sách thư viện Python cần thiết
├── src/
│   ├── download_all_images.py             # Chuẩn hóa URL CDN Amazon & tải đa luồng ảnh sản phẩm
│   ├── train_and_evaluate.py              # Tiền xử lý 1.417 mẫu, trích 561d & đối sánh A/B 5 mô hình
│   ├── export_models_for_app.py           # Huấn luyện & đóng gói mô hình (.joblib) cho ReviewLens
│   ├── generate_sample_figure.py          # Vẽ hình minh họa mẫu đa phương thức thực tế
│   └── create_colab_notebook.py           # Sinh lại tệp notebook .ipynb
├── data/
│   ├── amazon.csv                         # Dữ liệu gốc Amazon Sales (Kaggle, 1.465 sản phẩm)
│   ├── amazon_multimodal_processed.csv    # Dữ liệu sau làm sạch & gán nhãn (1.417 mẫu)
│   ├── experimental_results.json          # Kết quả định lượng đối sánh 5 mô hình A/B
│   ├── predictions.csv                    # Tập kiểm thử 284 mẫu phục vụ kiểm thử theo lô CSV
│   └── images/                            # 1.311 tệp ảnh .jpg thực tế của 1.304 mã sản phẩm duy nhất
├── models/                                # Các mô hình đã huấn luyện (.joblib) & metrics_summary.json
├── figures/                               # Biểu đồ EDA, ma trận nhầm lẫn, hiệu năng & giao diện web
└── docs/                                  # Báo cáo tiểu luận & Slides thuyết trình (.pdf, .docx, .pptx)
```

---

## 4. Hướng dẫn cài đặt và chạy thực nghiệm

Repository đã đóng gói sẵn bộ dữ liệu sạch (`data/amazon_multimodal_processed.csv`), **1.311 tệp ảnh thực tế** (`data/images/`), và các mô hình đã huấn luyện (`models/`), sẵn sàng chạy kiểm chứng ngay theo một trong ba cách sau:

### Cách 1: Chạy trực tiếp trên Google Colab (Khuyên dùng)
1. Upload hoặc mở tệp [`Thuc_nghiem_MABSA_DangDanKhiem.ipynb`](Thuc_nghiem_MABSA_DangDanKhiem.ipynb) bằng Google Colab (hoặc clone repo trong cell đầu tiên):
   ```python
   !git clone https://github.com/<tai-khoan-cua-ban>/<ten-repo>.git
   %cd <ten-repo>
   !pip install -r requirements.txt
   ```
2. Bấm **Runtime → Run all** để tái lập toàn bộ pipeline trên tập chuẩn **1.417 mẫu** (`MATCH_REPORT_BENCHMARK = True`), sinh biểu đồ EDA và bảng đối sánh 5 mô hình.
3. *(Tùy chọn chạy VLM `Qwen2.5-VL-3B-Instruct`)*: chọn **Runtime → Change runtime type → T4 GPU**, sau đó sửa `RUN_QWEN_VLM = True` tại mục **9** trong notebook.

---

### Cách 2: Chạy thực nghiệm trên máy cục bộ (Python >= 3.10)

```bash
# 1. Tải mã nguồn & dữ liệu
git clone https://github.com/<tai-khoan-cua-ban>/<ten-repo>.git
cd <ten-repo>

# 2. (Khuyên dùng) Tạo môi trường ảo và cài đặt thư viện
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate
pip install -r requirements.txt
```

Chạy từng bước hoặc chạy kịch bản hợp nhất:
- **Huấn luyện & đối sánh 5 mô hình A/B (1.133 train / 284 test):**
  ```bash
  python src/train_and_evaluate.py
  ```
  *Xuất kết quả ra `data/experimental_results.json`, `data/predictions.csv` và các biểu đồ trong `figures/`.*
- **Đóng gói lại các tệp mô hình `.joblib` cho ứng dụng web:**
  ```bash
  python src/export_models_for_app.py
  ```
- **Hoặc chạy toàn bộ quy trình hợp nhất một lần:**
  ```bash
  python colab_script.py
  ```
- *(Tùy chọn tải lại 1.417 ảnh gốc từ Amazon CDN — bộ ảnh thật đã có sẵn trong `data/images/`):*
  ```bash
  python src/download_all_images.py
  ```

---

### Cách 3: Khởi chạy ứng dụng web ReviewLens (`app.py`)

```bash
streamlit run app.py
```
*(Nếu trên Windows gặp chính sách chặn trực tiếp `streamlit.exe`, dùng lệnh thay thế:)*
```bash
python -m streamlit run app.py
```
Sau khi khởi chạy, mở trình duyệt tại `http://localhost:8501` để trải nghiệm **4 phân hệ**:
1. **Dự đoán Đơn lẻ & Trình diễn:** Thử nghiệm nhập bình luận + ảnh/mô tả ảnh, xem kết quả song song Điều kiện A vs B và giải mã yếu tố ẩn (`IMPLICIT = True`).
2. **Đối sánh Điều kiện A vs B:** Trực quan hóa sự sụt giảm do *Modality Gap* và so sánh Accuracy / Macro-F1.
3. **Đánh giá Số liệu & Bảng kết quả:** Xem Ma trận nhầm lẫn SVM, hiệu suất 5 mô hình và thống kê EDA.
4. **Kiểm thử theo Lô (Batch CSV):** Đánh giá hàng loạt trên `data/predictions.csv` (284 mẫu) hoặc tệp CSV người dùng tải lên.

---

## 5. Tài liệu nộp học phần (`docs/`)
- Báo cáo tiểu luận: [`docs/DangDanKhiem-SPTHK46.pdf`](docs/DangDanKhiem-SPTHK46.pdf) ([`.docx`](docs/DangDanKhiem-SPTHK46.docx))
- Slide thuyết trình: [`docs/DangDanKhiem-SPTHK46-Slides.pdf`](docs/DangDanKhiem-SPTHK46-Slides.pdf) ([`.pptx`](docs/DangDanKhiem-SPTHK46-Slides.pptx))
