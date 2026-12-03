# Checklist đối chiếu yêu cầu đồ án

Trang này đối chiếu từng tiêu chí trong đề với notebook/chương tương ứng và trạng thái sau lần chạy, build và deploy hiện tại. Trạng thái “Hoàn thành” có nghĩa là nội dung/code/output đã được kiểm tra trong repository; các giới hạn thực nghiệm vẫn được nêu riêng, không đồng nghĩa phương pháp không có hạn chế.

| Yêu cầu | Vị trí chính | Trạng thái thực tế |
|---|---|---|
| Adult ≥10.000 dòng, ≥10 thuộc tính, có số + phân loại, missing ≥5% | `01_EDA_tabular.ipynb`; `src/data_loading.py` | **Hoàn thành.** Adult có 32.561 dòng, 14 thuộc tính đầu vào gồm 6 số và 8 phân loại; `occupation` và `workclass` có tỷ lệ thiếu trên 5%. |
| D’Agostino–Pearson / Shapiro theo ngưỡng n | `01_EDA_tabular.ipynb` | **Hoàn thành.** Các thuộc tính số được kiểm định theo quy mô mẫu; kết quả phân phối được trình bày và thảo luận. |
| Pearson + Spearman heatmap và cặp có \|r\| > 0.9 | `01_EDA_tabular.ipynb` | **Hoàn thành.** Có heatmap Pearson và Spearman; không phát hiện cặp thuộc tính số có Pearson `|r| > 0.9`. |
| Missingno matrix và Little’s MCAR | `01_EDA_tabular.ipynb`; `src/tabular_analysis.py` | **Hoàn thành, có giới hạn.** Có missing-data visualization và Little’s MCAR approximation; categorical được ordinal-code nên p-value phải diễn giải thận trọng. |
| Nhận xét MCAR/MAR/MNAR | `01_EDA_tabular.ipynb`; `book/report.md` | **Hoàn thành.** Bác bỏ MCAR theo kiểm định được triển khai; MAR được xem là giả thuyết hợp lý từ các liên hệ quan sát được, nhưng không khẳng định đã chứng minh MAR hoặc loại trừ MNAR. |
| Mean/median/mode, KNN 3/5/10, MICE; 10% MCAR; numeric RMSE/NRMSE theo thuộc tính và categorical mode Accuracy | `02_preprocessing_tabular.ipynb`; `src/tabular_analysis.py` | **Hoàn thành.** Numeric benchmark lặp 5 mask; MICE có Macro-NRMSE trung bình 0,9717 ± 0,0209, Mean 0,9815 ± 0,0219. Categorical Mode được đánh giá bằng Accuracy theo thuộc tính. |
| IQR, Z-score, Isolation Forest .01/.05/.1, LOF 10/20/50, DBSCAN, Jaccard, KS | `02_preprocessing_tabular.ipynb`; `src/tabular_analysis.py` | **Hoàn thành.** Có bảng tỷ lệ phát hiện và so sánh mức giao nhau; IQR gắn cờ 42,65% trên mẫu 6.000 dòng. KS được diễn giải như so sánh mô tả trên các mẫu lồng nhau, không phải kiểm định hai mẫu độc lập hoàn hảo. |
| MinMax, Z-score, Robust, Quantile uniform/normal; Levene | `02_preprocessing_tabular.ipynb` | **Hoàn thành.** Các phương pháp scaling được triển khai và so sánh; kết quả Levene được thảo luận theo tính chất affine/phi tuyến, không dùng p-value đơn lẻ để xếp hạng scaler. |
| One-Hot, Ordinal, Target cross-fit, Binary, Frequency; SVD explained-variance mô tả và VIF trên cùng mẫu hàng | `02_preprocessing_tabular.ipynb`; `src/tabular_analysis.py` | **Hoàn thành, có giới hạn.** Có các encoding, SVD explained variance và VIF trên mẫu. One-Hot có VIF vô hạn ở một số cột; Target Encoding có VIF tối đa khoảng 18,061 trong lần chạy hiện tại. |
| ANOVA (numeric), Chi-square (One-Hot categorical), MI (mixed discrete mask), RF/GB importance và nested RFE; 5-fold F1 | `02_preprocessing_tabular.ipynb` | **Hoàn thành.** Feature-selection pipelines được đánh giá bằng 5-fold CV; Gradient Boosting importance đạt F1 0,6433 ± 0,0088 trong các cấu hình đã thử. Nested RFE đạt outer-fold F1 0,6386 ± 0,0338 trên mẫu train tối đa 2.000 dòng. |
| PCA, t-SNE, UMAP | `02_preprocessing_tabular.ipynb` | **Hoàn thành.** Có trực quan hóa giảm chiều; kích thước mẫu và fallback UMAP được ghi trong notebook. |
| Resampling SMOTE/ADASYN/undersampling; test không resample | `02_preprocessing_tabular.ipynb` | **Hoàn thành.** Resampling chỉ áp dụng cho dữ liệu numeric-only trên train; validation chọn Baseline, test giữ phân phối tự nhiên và Baseline đạt F1-macro 0,6918. |
| CIFAR-10 ≥5.000 ảnh, ≥5 lớp | `04_EDA_image.ipynb`; `src/data_loading.py` | **Hoàn thành.** Có 50.000 ảnh train, 10.000 ảnh test và 10 lớp. |
| Pixel histogram/KDE theo RGB; imbalance >3x; brightness/contrast boxplot | `04_EDA_image.ipynb` | **Hoàn thành.** Phân tích pixel, phân phối lớp, độ sáng và độ tương phản được trình bày; tập train cân bằng 5.000 ảnh mỗi lớp. |
| pHash collision/near-duplicate, Hamming search toàn bộ train và train–test, permutation test trên đồ thị cặp; xác minh exact duplicate | `04_EDA_image.ipynb`; `src/image_analysis.py` | **Hoàn thành, có giới hạn.** Không có pixel-identical duplicate theo SHA-256; pHash tạo 107 cạnh train–train và 43 cạnh train–test (40 ảnh test, 0,40%). Ứng viên pHash không được mặc định xem là duplicate đã xác nhận; permutation test được thực hiện trên đồ thị cạnh. |
| Resize ≥3 kích thước; SSIM/PSNR và đường cong | `05_preprocessing_image.ipynb`; `src/image_analysis.py` | **Hoàn thành.** Có so sánh 32×32, 64×64 và 128×128 bằng SSIM/PSNR; kết quả upscale được diễn giải là round-trip resize–reconstruction. |
| RGB/Grayscale/HSV/LAB; PCA-50 explained variance | `05_preprocessing_image.ipynb` | **Hoàn thành.** Có so sánh bốn không gian màu; Grayscale có EVR PCA-50 cao nhất trong thí nghiệm, nhưng LAB được chọn theo validation Macro-F1. |
| 4 normalization + KS statistic với paired-permutation p-value và BH | `05_preprocessing_image.ipynb` | **Hoàn thành, có giới hạn.** Có paired-permutation p-value và hiệu chỉnh BH; phụ thuộc không gian giữa pixel trong cùng ảnh được nêu khi diễn giải. |
| ≥5 augmentation + t-SNE original/augmented | `05_preprocessing_image.ipynb` | **Hoàn thành.** Có các phép augmentation và trực quan hóa embedding; ablation dùng augmentation trên train và có duplicate-original control. |
| IncrementalPCA fit toàn bộ train theo batch, scree 90/95/99%, 2D PCA và t-SNE trên mẫu trực quan | `05_preprocessing_image.ipynb` | **Hoàn thành.** IncrementalPCA fit trên toàn bộ 50.000 ảnh train; cần 99, 217 và 659 components để đạt 90%, 95% và 99% phương sai. Visualization PCA/t-SNE dùng mẫu con có seed. |
| Sobel/Prewitt/Canny, ≥2 settings, edge density, ANOVA + η², Levene, Kruskal và BH | `05_preprocessing_image.ipynb`; `src/image_analysis.py` | **Hoàn thành, có giới hạn.** Có đủ detector và kiểm định; Canny có η² lớn nhất, nhưng Levene cho thấy phương sai không đồng nhất nên ANOVA được đọc cùng Kruskal–Wallis. |
| Ablation Logistic Regression; chọn biểu diễn trên validation, test một lần; augmentation có duplicate-original control và chỉ xếp hạng mô hình hội tụ | `05_preprocessing_image.ipynb` | **Hoàn thành.** LAB được chọn trên validation (Macro-F1 0,3996); test đạt Accuracy 0,4028 và Macro-F1 0,3998. Phân tích độ nhạy loại 40 ảnh test candidate cho kết quả gần như không đổi. |
| Mỗi kỹ thuật có lý thuyết, code, phân tích | Tất cả notebook và `book/report.md` | **Đã hoàn thiện trong bốn notebook và báo cáo.** Nội dung gồm giải thích phương pháp, triển khai, output và thảo luận; sinh viên cần tự đọc và giải thích được khi vấn đáp. |
| README, requirements, Jupyter Book, GitHub Pages | `README.md`, `requirements.txt`, `book/`, `.github/workflows/deploy-book.yml` | **Build/deploy đã xác nhận thành công.** GitHub Actions có job build và deploy xanh; website Pages đã được xuất bản. Cần lưu ý output notebook có dấu vết Python 3.13 trong khi requirements pin mục tiêu Python 3.11. |

## Điều kiện trước khi nộp

- [x] Họ tên, MSSV và lớp đã được điền trong README, trang mở đầu và cấu hình book.
- [x] Bốn notebook có output đã lưu; kiểm tra tự động không phát hiện code cell chưa chạy hoặc output dạng lỗi.
- [x] Kiểm tra điều kiện dataset Adult và CIFAR-10 đã được thực hiện trong pipeline tải dữ liệu.
- [x] Không còn placeholder bị script kiểm tra nhận diện trong README và các trang Markdown của book.
- [x] `jupyter-book build book/` chạy thành công trong GitHub Actions.
- [x] GitHub Pages đã được bật; workflow build và deploy thành công, website có thể truy cập.
- [x] Báo cáo `book/report.md` đã được cập nhật theo output thực nghiệm mới.
- [ ] Kiểm tra lại toàn bộ website ở chế độ ẩn danh và bảo đảm URL ổn định trước khi nộp Moodle.
- [ ] Nếu yêu cầu tái lập đúng bộ phiên bản đã pin, chạy xác nhận bốn notebook trong Python 3.11 với `requirements.txt`; output Colab hiện tại có dấu vết một số cell chạy bằng Python 3.13.
- [ ] Ôn tập và tự giải thích được các phép kiểm định, metric, thuật toán, kết quả và giới hạn thực nghiệm khi vấn đáp.

**Lưu ý về tính tái lập:** GitHub Actions build Jupyter Book với Python 3.11 nhưng cấu hình `execute_notebooks: off`, vì vậy workflow kiểm tra và render output đã lưu, không thực thi lại các thí nghiệm. Thành công của build/deploy không thay thế việc kiểm tra môi trường đã tạo ra output notebook. Các giới hạn về mẫu, kiểm định và phạm vi kết luận được trình bày trong từng notebook và `book/report.md`.
