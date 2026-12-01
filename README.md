# Day 16 · Đề A · Tìm thêm ảnh có người nhỏ bị bỏ sót

Tìm thêm ảnh chứa người nhỏ mà mô hình phát hiện người (`YOLOv8n`) đã bỏ sót trên kho ảnh giả lập chưa gán nhãn (`pool`), so sánh hiệu quả với chọn ngẫu nhiên (`baseline`), kiểm soát chặt chẽ rò rỉ nhãn theo cụm cảnh và tuân thủ bản quyền từng ảnh.

- **Mã nhóm (`group_id`):** `2A202603065`
- **Thành viên nhóm (2 thành viên):** Đặng Hoàng Gia (`2A202603065` — Trưởng nhóm), Vũ Văn Thắng (`2A202603239`)
- **Trạng thái bài nộp:** `completed` (xem cấu hình đầy đủ tại [`submission.json`](submission.json))
- **Notebook tái lập trên Colab / Kaggle:** [`notebooks/day16_track_a_colab_kaggle.ipynb`](notebooks/day16_track_a_colab_kaggle.ipynb) ([![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yusei1708/k5-l2-day16-track-a-2A202603065/blob/main/notebooks/day16_track_a_colab_kaggle.ipynb))
- **Bảng minh chứng:** [`data_manifest.csv`](data_manifest.csv) (5.000 dòng), [`evidence/selected.csv`](evidence/selected.csv) (100 dòng: 50 `baseline` + 50 `proposed`), [`artifacts/locked_selection.json`](artifacts/locked_selection.json) (khóa SHA-256).

---

## Khung báo cáo nộp bài

### Vấn đề và nghiên cứu

#### 1. Phạm vi bài toán và định nghĩa lỗi mục tiêu
- **Mô hình cần kiểm tra (Target Detector):** `YOLOv8n` (`yolov8n.pt`, trọng số pretrained COCO 80 lớp của Ultralytics `8.4.223`, SHA-256 `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`), chạy ở kích thước đầu vào `imgsz = 640`, ngưỡng tin cậy vận hành `conf >= 0.30`, NMS `iou = 0.70`, lọc lớp `person` (`category_id = 1` trong COCO / `class = 0` trong YOLO).
- **Định nghĩa người nhỏ (`small person`):** Nhãn gốc (GT) lớp `person` không phải vùng đám đông (`iscrowd == 0`) có chiều cao khung bao trên ảnh gốc thỏa mãn $0 < h < 32\text{ px}$.
- **Định nghĩa ca bỏ sót (`target_failure`):** Khớp 1-1 tham lam theo thứ tự độ tin cậy giảm dần (chuẩn COCO) giữa toàn bộ dự đoán `person` (`conf >= 0.30`) và toàn bộ nhãn GT `person` (`iscrowd == 0`) ở ngưỡng $\text{IoU} \ge 0.50$. Một ảnh được xác minh `verified = true` khi và chỉ khi tồn tại **ít nhất một** nhãn người nhỏ ($0 < h < 32\text{ px}$, `iscrowd == 0`) không được ghép khớp với bất kỳ dự đoán nào của `YOLOv8n`.
- **Kho ứng viên & ngân sách kiểm tra:** Tách tập `dev` (1.035 ảnh, 970 cụm cảnh) và kho `pool` (3.965 ảnh, 3.882 cụm cảnh). Chọn $K = 50$ ảnh từ `pool` cho mỗi phương pháp (`baseline` ngẫu nhiên với `seed = 16`, `proposed` tất định với `seed = null`).

#### 2. Giả thuyết khoa học & Tài liệu kỹ thuật tham khảo
Khi resize ảnh gốc (thường `640×480` hoặc lớn hơn) về `640×640` với bước lưới đặc trưng nhỏ nhất ở tầng P3 có `stride = 8`, một người cao $h < 32\text{ px}$ chỉ chiếm dưới $4$ ô đặc trưng và rất dễ bị suy giảm tín hiệu xuống dưới ngưỡng `conf = 0.30` hoặc bị triệt tiêu hoàn toàn. Chúng tôi dựa trên 3 tài liệu kỹ thuật nền tảng:
1. **Eyuboglu et al. (ICLR 2022 Oral)** — *Domino: Discovering Systematic Errors with Cross-Modal Embeddings* (`arXiv:2203.14960`): sử dụng vector nhúng đa phương thức (`CLIP`) để phát hiện các cụm ngữ cảnh/lát cắt dữ liệu dễ gây lỗi có hệ thống.
2. **Akyon, Altinuc & Temizel (IEEE ICIP 2022)** — *Slicing Aided Hyper Inference and Fine-Tuning for Small Object Detection* (`arXiv:2202.06934`): chia ảnh thành các mảnh chồng lấp để phóng đại tương đối các vật thể nhỏ trước khi đưa qua cùng detector, giúp khôi phục các đối tượng nhỏ bị bỏ sót mà không cần huấn luyện lại mô hình.
3. **Lin et al. (ECCV 2014)** — *Microsoft COCO: Common Objects in Context* (`arXiv:1405.0312`): chuẩn mực phân tách nhãn cá thể `iscrowd == 0` với nhãn vùng đám đông `iscrowd == 1` và phân tích đối tượng nhỏ theo kích thước pixel.

#### 3. Thiết kế phương pháp đề xuất (2-Stage Failure Mining — Zero Pool Label Leakage)
Phương pháp của nhóm chỉ dùng **ảnh thô**, **dự đoán của chính `YOLOv8n`**, và **mô hình chấm điểm hiệu chỉnh trên `dev`** (`artifacts/dev_scorer.pkl`), tuyệt đối không chạm vào nhãn `pool` trước khi khóa danh sách:
- **Tầng 1 — Lọc thô đa tín hiệu (`Stage 1`):** Chấm điểm toàn bộ 3.965 ảnh trong `pool` bằng cách kết hợp hai nhánh học từ `dev`:
  1. *Nhánh ngữ cảnh thị giác (`CLIP ViT-B-32`, `laion2b_s34b_b79k`):* PCA 64 chiều + `LogisticRegression` có điều chuẩn L2 để nhận diện ngữ cảnh hay xuất hiện người nhỏ bị sót (sân vận động, bãi biển, công viên, quảng trường...).
  2. *Nhánh tín hiệu dưới ngưỡng (`Sub-threshold YOLOv8n`):* Trích xuất số lượng, giá trị lớn nhất và tổng độ tin cậy của các hộp `person` có `0.05 <= conf < 0.30` ($h < 32\text{ px}$) không trùng với dự đoán `>= 0.30`, cùng thông số vùng biên ($32 \le h < 42\text{ px}$) và log diện tích ảnh.
  - Chọn ra **Top-300** ứng viên tiềm năng nhất từ `pool`.
- **Tầng 2 — Xếp hạng tinh bằng bất đồng tự nhất quán (`SAHI 2×2 Reranking`):** Chạy suy luận cắt mảnh **SAHI 2×2 chồng lấp 20%** bằng **chính `YOLOv8n`** chỉ trên 300 ảnh rút gọn. Đo độ bất đồng giữa phát hiện từ SAHI và phát hiện toàn khung (`conf >= 0.30`) ở vùng $h < 32\text{ px}$ và vùng biên $32 \le h < 42\text{ px}$, tổng hợp với điểm Tầng 1 qua mô hình LogisticRegression hiệu chỉnh trên `dev` để chốt **Top-50** tất định (`seed = null`).

#### 4. Kết quả Ablation trên tập `dev` (5-fold `GroupKFold` theo `group_id`)
Số liệu thực đo từ [`artifacts/dev_ablation_results.json`](artifacts/dev_ablation_results.json) trên 1.035 ảnh `dev` (133 ca dương tính, tỷ lệ nền $12,85\%$):

| Phương pháp thử nghiệm trên `dev` | OOF Precision@50 | Fold-mean Precision@12 | Fold-mean Precision@20 | OOF PR-AUC | OOF ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| `A0` — Ngẫu nhiên (kỳ vọng nền) | 12,9% | 12,9% | 12,9% | 0,129 | 0,500 |
| `A1` — Chỉ `CLIP ViT-B-32` | 62,0% | 63,3% | 57,0% | 0,484 | 0,868 |
| `A2` — Chỉ `Sub-threshold` (`0.05–0.30`) | 80,0% | 75,0% | 66,0% | 0,665 | 0,912 |
| `A3` — Stage 1 kết hợp (`CLIP + Sub-thresh`) | 86,0% | 83,3% | 74,0% | 0,689 | 0,921 |
| **`A4` — 2-Stage Hybrid (`+ SAHI 2×2 Rerank`)** | **90,0%** | **86,7%** | **78,0%** | **0,755** | **0,926** |

![Ablation 5-fold GroupKFold trên tập dev](evidence/figures/dev_ablation.png)

---

### Dữ liệu và quyền sử dụng

- **Nguồn dữ liệu:** Bộ **COCO 2017 `val2017`** (5.000 ảnh, nguồn `http://images.cocodataset.org/zips/val2017.zip`, annotation `annotations_trainval2017.zip`), được chọn vì `YOLOv8n` chỉ huấn luyện trên `train2017` (chưa từng thấy `val2017`), tỷ lệ nền lỗi tự nhiên (~12,5–12,9%) giúp phép so sánh với đối chứng ngẫu nhiên có ý nghĩa thống kê, và mỗi ảnh đều kèm mã giấy phép Flickr rõ ràng.
- **Quy cách chia tập chống rò rỉ cảnh:**
  - Trích vector `CLIP ViT-B-32` cho toàn bộ 5.000 ảnh (không chạm nhãn), tính tương đồng cosine theo từng cặp và gom cụm bằng Union-Find ở ngưỡng $\cos \ge 0.88$, tạo **4.852 cụm cảnh (`scene-0001` đến `scene-4852`)**.
  - Chia ngẫu nhiên theo **cụm `group_id`** (`SPLIT_SEED = 42`): **20% cụm vào `dev`** (1.035 ảnh / 970 cụm) và **80% cụm vào `pool`** (3.965 ảnh / 3.882 cụm). Giao giữa `dev` và `pool` bằng **0** trên cả `sample_id` lẫn `group_id`.
- **Kiểm tra bản quyền & giới hạn chia sẻ (lưu đầy đủ tại [`data_manifest.csv`](data_manifest.csv), kiểm ngày `2026-11-30` bởi `Nhom-2A202603065`):**
  - Tổng cộng **5.000/5.000** ảnh có `rights_status = allowed`, `approved_use = lab`, kèm mã băm SHA-256 nguyên vẹn và `transformations = none`.
  - Phân bố giấy phép: `CC-BY-NC-SA-2.0` (1.431), `CC-BY-NC-ND-2.0` (1.414), `CC-BY-2.0` (857), `CC-BY-NC-2.0` (630), `CC-BY-SA-2.0` (417), `CC-BY-ND-2.0` (246), `No-Known-Copyright-Restrictions` (5).
  - Các ảnh mang giấy phép **NoDerivatives (`CC-BY-ND-2.0`, `CC-BY-NC-ND-2.0` — 1.660 ảnh)** được đánh dấu **`share_allowed = no`**: vẫn được sử dụng để đánh giá định lượng nội bộ trong `pool`, nhưng **tuyệt đối không lưu ảnh gốc lên Git và không sử dụng để vẽ ảnh minh họa có khung bao phái sinh**.
  - Toàn bộ 6 ảnh minh họa trong `evidence/figures/` đều được lọc nghiêm ngặt với `share_allowed = yes` (5 ảnh `CC-BY-2.0` và 1 ảnh `CC-BY-NC-SA-2.0`), có ghi rõ nguồn URL Flickr gốc ngay dưới mỗi ảnh.
- **Giới hạn dữ liệu:** Nhãn COCO 2017 không gán khung từng người đối với một số đám đông ở xa (`iscrowd = 1`) và đôi khi bỏ sót người rất nhỏ ở nền xa (`annotation gap`), dẫn tới một số ca `verified = false` dù mô hình SAHI phát hiện đúng người thật (phân tích chi tiết ở mục Phân tích lỗi).

---

### Cài đặt và chạy lại

#### 1. Phiên bản môi trường thực nghiệm đã ghi nhận
Theo [`artifacts/environment_info.json`](artifacts/environment_info.json), lần chạy thu thập kết quả sử dụng:
- Thiết bị thực thi: `CPU` (`torch 2.14.1+cpu`) — *lưu ý: notebook [`notebooks/day16_track_a_colab_kaggle.ipynb`](notebooks/day16_track_a_colab_kaggle.ipynb) hỗ trợ tự động chọn GPU T4 trên Colab/Kaggle hoặc fallback CPU an toàn*.
- Thư viện: `ultralytics 8.4.223`, `open_clip 4.2.2`, `scikit-learn 1.6.1`, `scipy 1.16.3`, `numpy 2.4.6`, `pillow 11.3.0`, `matplotlib 3.10.0`.
- Thời gian chạy bước chọn & khóa danh sách Top-300 → Top-50 (`03_select_and_lock.py`) trên CPU: `221,67 giây`.

#### 2. Chạy toàn bộ pipeline trên Google Colab / Kaggle (khuyên dùng cho máy yếu)
1. Mở notebook [`notebooks/day16_track_a_colab_kaggle.ipynb`](notebooks/day16_track_a_colab_kaggle.ipynb) qua nút **Open in Colab** (chọn GPU T4) hoặc tải lên Kaggle (GPU T4 x2, Internet ON).
2. Chạy tuần tự toàn bộ các ô (`Run all`) tương ứng 5 lệnh:
   ```bash
   pip install -q -r requirements.txt
   python src/01_prepare_data.py
   python src/02_run_detector_and_dev_ablation.py
   python src/03_select_and_lock.py
   python src/04_verify_and_visualize.py
   ```

#### 3. Bước chạy lại nhanh khi Demo (< 2 giây trên mọi máy)
Khi chấm bài trực tiếp, không cần tải lại bộ COCO hay chạy lại YOLOv8n từ đầu — chỉ cần chạy script demo kiểm chứng khóa SHA-256, đối chiếu `evidence/selected.csv` và kiểm tra toàn bộ 10 tiêu chí nộp bài:
```bash
python3 src/demo_reproduce.py --verify-lock-only
python3 src/05_validate_submission.py
python3 -m unittest discover -s tests -p "test_*.py" -v
```
*(Nếu chạy trong môi trường đã có thư mục cache COCO từ bước 1, chạy `python3 src/demo_reproduce.py` không cần cờ `--verify-lock-only` sẽ tính lại trực tiếp toàn bộ điểm Stage 1 & Stage 2 từ embedding và đối chiếu khớp từng byte với SHA-256 đã khóa).*

---

### Đối chứng và kết quả

#### 1. So sánh chính trên kho ứng viên `pool` ($N = 3.965$ ảnh, đơn vị đếm: `image`, $K = 50$)
- **Điều kiện khóa danh sách trước khi mở nhãn:** Hai danh sách Top-50 được chọn hoàn toàn tách biệt khỏi tệp nhãn gốc và được băm SHA-256 tại [`artifacts/locked_selection.json`](artifacts/locked_selection.json) lúc `2026-11-30T15:17:01Z`:
  - `baseline_sha256`: `0e9ca8e2ff3e7bf9e43496762b3fdcee07e77ec583c2027cdc9ab8523a27ad67`
  - `proposed_sha256`: `e39f50bfea4b3edca38263e54a0f7c5c46eabc273d9eef640f388028c4cb4d40`
- Sau khi xác minh mù toàn bộ `pool` (`496/3.965` ảnh có lỗi mục tiêu, tỷ lệ nền thực tế **$12,51\%$**), kết quả ghi nhận trong [`evidence/selected.csv`](evidence/selected.csv) và [`artifacts/verification_summary.json`](artifacts/verification_summary.json):

| Phương pháp | Thiết lập `seed` | Số ảnh đúng / Tổng chọn | Tỷ lệ phát hiện lỗi | Khoảng tin cậy Wilson 95% | Chênh lệch so với đối chứng | Đường dẫn bằng chứng |
| --- | --- | :---: | ---: | :---: | ---: | --- |
| **`baseline`** (Chọn ngẫu nhiên) | `16` | **8 / 50** | **16,0%** | `[8,3%, 28,5%]` | — | [`evidence/selected.csv`](evidence/selected.csv) |
| **`proposed`** (2-Stage + SAHI 2×2) | `null` | **43 / 50** | **86,0%** | `[73,8%, 93,0%]` | **+70,0 điểm phần trăm** | [`evidence/selected.csv`](evidence/selected.csv) |

- **Kiểm định ý nghĩa thống kê:** Kiểm định chính xác Fisher hai phía (`Fisher's exact test`) cho $p = 1,12 \times 10^{-12} \ll 0,001$, khẳng định phương pháp đề xuất vượt trội rõ rệt so với chọn ngẫu nhiên (gấp **5,38×** tỷ lệ tìm được ca bỏ sót trên cùng ngân sách kiểm tra $K = 50$).
- **Độ chính xác ở các hạng đầu:** Trong Top-10 của `proposed`, có **9/10 ảnh** (`90,0%`) được xác minh `verified = true` (các hạng `#1` đến `#5` và `#7` đến `#10`).

#### 2. Thử thách bổ sung (Bonus): Đường cong `Precision@K` và So sánh SAHI `2×2` vs `3×3`
Số liệu từ [`artifacts/bonus_metrics.json`](artifacts/bonus_metrics.json) trên kho `pool`:

| Ngân sách Top-$K$ | Stage 1 (`CLIP + Sub-thresh`) | Stage 2 (`SAHI 2×2 Rerank`) | Bonus (`SAHI 3×3 Rerank`) |
| :---: | ---: | ---: | ---: |
| $K = 10$ | 90,0% (9/10) | 90,0% (9/10) | 90,0% (9/10) |
| $K = 20$ | 90,0% (18/20) | **95,0% (19/20)** | 85,0% (17/20) |
| $K = 30$ | **93,3% (28/30)** | 90,0% (27/30) | 86,7% (26/30) |
| $K = 50$ | **90,0% (45/50)** | 86,0% (43/50) | 86,0% (43/50) |
| $K = 100$ | 85,0% (85/100) | **86,0% (86/100)** | 85,0% (85/100) |

![So sánh Baseline vs Proposed trên Pool và đường cong Bonus Precision@K](evidence/figures/pool_results_comparison.png)

#### 3. Minh họa trực quan các ca đúng (`verified = true`) — đều có `share_allowed = yes` (`CC-BY-2.0`)

1. **Ca đúng #1 — `coco-val-000000012120` (Proposed Rank `#8`, cụm cảnh `scene-0119`, giấy phép `CC-BY-2.0`):**
   - Trong ảnh trận đấu tennis chuyên nghiệp, `YOLOv8n` toàn khung nhận diện tốt hai tay vợt và người cận cảnh (khung xanh dương), nhưng bỏ sót **8 khán giả nhỏ** ngồi trên khán đài có chiều cao thực từ `18,1 px` đến `30,8 px` (khung đỏ nét đứt). `SAHI 2×2` (khung xanh lá) đã khoanh trúng nhiều khán giả nhỏ trong số đó.
   ![Ca đúng Rank #8 coco-val-000000012120](evidence/figures/tp_01_coco-val-000000012120.png)

2. **Ca đúng #2 — `coco-val-000000065798` (Proposed Rank `#12`, cụm cảnh `scene-0569`, giấy phép `CC-BY-2.0`):**
   - Trong ảnh sân bóng chày buổi tối, các cầu thủ lớn được phát hiện nhưng **8 người nhỏ** (`8,4 px` đến `29,6 px`) ở hàng ghế khán đài/dugout phía sau bị `YOLOv8n` toàn khung bỏ sót; SAHI 2×2 phát hiện lại nhiều người trong vùng này.
   ![Ca đúng Rank #12 coco-val-000000065798](evidence/figures/tp_02_coco-val-000000065798.png)

3. **Ca đúng #3 — `coco-val-000000570756` (Proposed Rank `#16`, cụm cảnh `scene-4764`, giấy phép `CC-BY-2.0`):**
   - Ảnh bãi biển thả diều rộng lớn: `YOLOv8n` bắt được những người ở tiền cảnh, nhưng bỏ sót **9 người nhỏ** đứng xa dọc bờ biển với chiều cao từ `16,3 px` đến `24,3 px`.
   ![Ca đúng Rank #16 coco-val-000000570756](evidence/figures/tp_03_coco-val-000000570756.png)

---

### Phân tích lỗi và bước tiếp theo

Trong 50 ảnh Top-50 của `proposed`, có **7 ca `verified = false`** (`14,0%`). Dựa trên [`artifacts/verification_summary.json`](artifacts/verification_summary.json) và kiểm tra trực quan, 7 ca này phân rã thành 3 nguyên nhân rõ rệt:

| Nhóm lỗi (`fp_error_breakdown`) | Số ca (trên 7 FP) | Cơ chế gây sai & Ví dụ minh họa thực tế |
| --- | :---: | --- |
| `low_iou_or_already_matched_gt` | 3 | Hộp SAHI cắt trượt qua lan can/phần thân hoặc khớp vào GT đã được phát hiện bởi hộp toàn khung hoặc có $\text{IoU} < 0,50$. |
| `near_boundary_height (>=32px)` | 2 | Có người nhỏ bị sót hoặc vùng đám đông `iscrowd = 1`, nhưng các hộp GT cá nhân bị sót lại cao sát biên $32\text{–}42\text{ px}$ nên không đạt ngưỡng $< 32\text{ px}$. |
| `sahi_false_alarm_or_missing_gt` | 2 | SAHI bắt người ở nền rất xa không có nhãn GT trong COCO (lỗi thiếu nhãn gốc) hoặc báo nhầm chi tiết nền. |

#### Minh họa & Giải thích chi tiết 3 ca `verified = false` tiêu biểu

1. **Ca sai #1 (Rank `#6`) — `coco-val-000000163057` (`scene-1367`, `CC-BY-NC-SA-2.0`, nhóm `near_boundary_height` / `iscrowd = 1`):**
   - Ảnh công viên thả diều đông người. Quan sát vùng phóng to cho thấy cả dải người đứng xa được COCO gộp vào **một hộp vùng đám đông `iscrowd = 1` (viền cam nét chấm)**. Theo quy ước xác minh, `iscrowd = 1` không tính là cá thể đơn lẻ $h < 32\text{ px}$, và các người ở tiền cảnh có chiều cao $\ge 32\text{ px}$. Vì vậy dù `SAHI 2×2` khoanh đúng hàng loạt người thật mà `YOLOv8n` toàn khung bỏ sót, kết quả vẫn bị tính là `verified = false`.
   ![Ca sai Rank #6 coco-val-000000163057](evidence/figures/fp_03_coco-val-000000163057.png)

2. **Ca sai #2 (Rank `#26`) — `coco-val-000000151480` (`scene-1256`, `CC-BY-2.0`, nhóm `low_iou_or_already_matched_gt`):**
   - Ảnh sân bóng chày có khán giả đứng sau lan can. Trong vùng phóng to, đường cắt mảnh của `SAHI 2×2` tạo ra cả khung bán thân trên lan can và khung toàn thân chồng lấn với dự đoán `YOLOv8n` hoặc không đạt $\text{IoU} \ge 0,50$ với GT gốc, không có GT đơn lẻ $< 32\text{ px}$ bị bỏ sót thực sự.
   ![Ca sai Rank #26 coco-val-000000151480](evidence/figures/fp_01_coco-val-000000151480.png)

3. **Ca sai #3 (Rank `#31`) — `coco-val-000000274460` (`scene-2317`, `CC-BY-2.0`, nhóm `sahi_false_alarm_or_missing_gt`):**
   - Ảnh bãi biển có người lướt ván. Nhìn kỹ góc trái trên trong ảnh phóng to 4×: trên bờ kè phía trước tòa nhà màu xanh có **nhiều người thật nhỏ** được `SAHI 2×2` (khung xanh lá) phát hiện chính xác, nhưng tập nhãn gốc COCO `val2017` không đánh dấu GT cho các người nền xa đó (**khoảng trống nhãn gốc — annotation gap**), khiến thuật toán kiểm định tự động ghi nhận `verified = false`.
   ![Ca sai Rank #31 coco-val-000000274460](evidence/figures/fp_02_coco-val-000000274460.png)

#### Giới hạn rút ra từ Bonus & Bước tiếp theo
- **Giới hạn đã quan sát:**
  1. Trên `pool` ở mức $K = 50$, `Stage 1` thuần (`45/50 = 90,0%`) đạt tỷ lệ cao hơn nhẹ so với `Stage 2 SAHI 2×2` (`43/50 = 86,0%`), trong khi `SAHI 2×2` vượt trội ở nhóm đầu (`95,0%` tại $K = 20$) và trên `dev` (`90,0%` vs `86,0%`). Nguyên nhân chính là `SAHI 2×2` ưu tiên các ảnh có mật độ bất đồng rất lớn (như `coco-val-000000163057` ở Rank `#6`), vô tình đẩy lên đầu một số ảnh chứa cụm `iscrowd = 1` hoặc người nền xa chưa được gán nhãn trong COCO.
  2. Tăng lưới mảnh lên `SAHI 3×3` vừa tốn thời gian gấp ~2× (`464,08 giây` trên CPU cho 300 ảnh so với `221,67 giây` toàn bộ Tầng 1+2 của `2×2`), vừa làm giảm nhẹ độ chính xác ở $K = 20$ (`85,0%` vs `95,0%`) do tạo thêm khung bán thân bị cắt ngang biên mảnh.
- **Hướng khắc phục tiếp theo:**
  1. Thêm bộ lọc nhận diện cụm đám đông không nhãn (dựa trên mật độ cụm hộp nhỏ liên tiếp của SAHI) và phạt trọng số các hộp SAHI nằm sát biên ngưỡng $h \in [30, 38]\text{ px}$.
  2. Dùng **IoS (Intersection over Smaller area)** thay cho IoU thuần khi gộp các hộp bị cắt qua ranh giới mảnh SAHI để giảm trùng lặp bán thân như ở ca `coco-val-000000151480`.
  3. Mở rộng kiểm chứng sang tập kiểm tra độc lập hoặc thực hiện rà soát lại các ca `annotation gap` để tách lỗi mô hình khỏi lỗi thiếu nhãn dữ liệu.

---

### Demo và đóng góp

#### 1. Đóng góp của nhóm (`2A202603065`)

| Thành viên / Vai trò | Công việc đã thực hiện | Minh chứng chính |
| --- | --- | --- |
| **Đặng Hoàng Gia** (`2A202603065` — Trưởng nhóm) | Thiết kế pipeline 2 tầng (`CLIP + Sub-threshold -> SAHI 2×2`), chống rò rỉ theo cụm cảnh `scene-XXXX`, chạy thực nghiệm & Bonus trên Colab/Kaggle/Python | [`src/01_prepare_data.py`](src/01_prepare_data.py) → [`src/03_select_and_lock.py`](src/03_select_and_lock.py), [`notebooks/day16_track_a_colab_kaggle.ipynb`](notebooks/day16_track_a_colab_kaggle.ipynb) |
| **Vũ Văn Thắng** (`2A202603239`) | Kiểm quyền 5.000 ảnh COCO/Flickr (`share_allowed`), khóa danh sách SHA-256, xác minh mù, trực quan hóa 6 ca TP/FP và viết báo cáo + bộ kiểm chứng 10 tiêu chí | [`data_manifest.csv`](data_manifest.csv), [`evidence/selected.csv`](evidence/selected.csv), [`src/04_verify_and_visualize.py`](src/04_verify_and_visualize.py), [`src/05_validate_submission.py`](src/05_validate_submission.py) |

#### 2. Quy trình Demo khi chấm bài (~1 phút)
1. Chạy `python3 src/demo_reproduce.py --verify-lock-only` để chứng minh chữ ký khóa SHA-256 của `baseline` và `proposed` khớp nguyên vẹn với `evidence/selected.csv`, in bảng kết quả `8/50 (16,0%)` vs `43/50 (86,0%)` (`+70,0 pp`, $p = 1,12 \times 10^{-12}$).
2. Chạy `python3 src/05_validate_submission.py` để xác minh tự động 10/10 tiêu chí (không rò rỉ `dev`/`pool`, không chạm file nhãn ở bước chọn, bản quyền ảnh minh họa hợp lệ).
3. **Giải thích trực tiếp 1 ca sai khi vấn đáp:** Mở ảnh [`evidence/figures/fp_03_coco-val-000000163057.png`](evidence/figures/fp_03_coco-val-000000163057.png) (Rank `#6`) hoặc [`evidence/figures/fp_02_coco-val-000000274460.png`](evidence/figures/fp_02_coco-val-000000274460.png) (Rank `#31`) để chỉ rõ hai giới hạn thực tế của benchmark tự động trên COCO: vùng đông người được gộp thành `iscrowd = 1` (bị loại khỏi điều kiện `target_failure`) và các người nhỏ ở nền xa bị thiếu nhãn gốc trong COCO dù SAHI 2×2 đã phát hiện trúng.
