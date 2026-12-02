# Báo cáo tổng hợp và thảo luận đồ án Tiền xử lý dữ liệu

**Sinh viên:** Phạm Đặng Thiên Quốc  
**MSSV:** 24127524  
**Lớp:** 24KHMT1  
**Học phần:** Khai Thác Dữ Liệu & Ứng Dụng  
**Repository:** [Harryyy603002/data-preprocessing-project](https://github.com/Harryyy603002/data-preprocessing-project)

---

## Tóm tắt

Đồ án khảo sát quy trình tiền xử lý cho hai loại dữ liệu được lựa chọn: dữ liệu bảng **Adult Census Income** ở phần (a) và dữ liệu ảnh **CIFAR-10** ở phần (b). Mục tiêu không chỉ là áp dụng các phép biến đổi mà còn kiểm tra đặc điểm thống kê, so sánh phương pháp bằng các phép đo định lượng, kiểm soát rò rỉ dữ liệu và xác định giới hạn của từng kết quả.

Với Adult Census Income, tập dữ liệu có 32.561 quan sát và 14 thuộc tính đầu vào. `occupation` và `workclass` là hai thuộc tính thiếu dữ liệu vượt ngưỡng 5% của đề bài. Cả sáu thuộc tính số đều bác bỏ giả thuyết phân phối chuẩn theo D’Agostino–Pearson. Trong benchmark MCAR nhân tạo cho thuộc tính số, MICE/IterativeImputer đạt Macro-NRMSE thấp nhất (0,9717 ± 0,0209), nhưng chỉ nhỉnh hơn Mean một khoảng nhỏ. IQR gắn cờ 42,65% quan sát trong mẫu outlier 6.000 dòng, cho thấy cần đọc detector cùng phân phối zero-inflated thay vì tự động xóa các điểm bị gắn cờ. Trong các cấu hình feature selection được thử nghiệm, Gradient Boosting importance với 20 đặc trưng có F1 5-fold cao nhất (0,6433 ± 0,0088). Ở thí nghiệm mất cân bằng lớp, Baseline được chọn trên validation; trên test nguyên trạng, mô hình đạt Precision 0,7022, Recall 0,3865, F1-macro 0,6918 và AUC-ROC 0,8328.

Với CIFAR-10, tập train có 50.000 ảnh và tập test có 10.000 ảnh, gồm 10 lớp cân bằng tuyệt đối theo số lượng. Không phát hiện bản sao pixel-identical theo SHA-256. Quét pHash trên toàn bộ tập train phát hiện 107 cặp ứng viên (15 cặp Hamming = 0 và 92 cặp Hamming = 2); kiểm tra train–test phát hiện 43 cạnh ứng viên, ảnh hưởng 40 ảnh test (0,40%). IncrementalPCA được fit trên toàn bộ train cho thấy cần 99, 217 và 659 thành phần để đạt lần lượt 90%, 95% và 99% phương sai. Trong Ablation Study bằng Logistic Regression, LAB là cấu hình tốt nhất trên validation (Macro-F1 = 0,3996) và đạt Accuracy 0,4028, Macro-F1 0,3998 trên test. Phân tích độ nhạy sau khi loại 40 ảnh test bị gắn cờ cho kết quả gần như không đổi.

Các kết quả trên chỉ có giá trị trong phạm vi dữ liệu, mẫu, cách chia tập, mô hình và cấu hình đã thực nghiệm. Báo cáo không xem p-value nhỏ là bằng chứng nhân quả, không xem ứng viên pHash là bản sao đã được xác nhận, và không khái quát một cấu hình tốt nhất trong thí nghiệm thành phương pháp tối ưu cho mọi bài toán.

## 1. Mục tiêu, phạm vi và câu hỏi nghiên cứu

### 1.1. Phạm vi lựa chọn

Theo yêu cầu đồ án, mỗi phần chọn một trong hai dạng dữ liệu. Dự án thực hiện:

| Phần | Dạng dữ liệu | Bộ dữ liệu | Bài toán/phạm vi |
|---|---|---|---|
| (a) | Dữ liệu bảng (Tabular) | Adult Census Income | EDA, xử lý missing, outlier, scaling, encoding, lựa chọn đặc trưng và phân tích class imbalance |
| (b) | Ảnh số (Image) | CIFAR-10 | EDA pixel/lớp, phát hiện ảnh trùng/gần trùng, resize, color space, normalization, augmentation, PCA, edge detection và ablation |

Dự án không triển khai nhánh chuỗi thời gian hoặc văn bản vì đây là hai lựa chọn thay thế trong đề, không phải nội dung bắt buộc khi đã chọn Tabular và Image.

### 1.2. Câu hỏi nghiên cứu

1. Đặc điểm phân phối, tương quan và cơ chế thiếu dữ liệu của Adult Census Income ảnh hưởng thế nào đến việc lựa chọn phương pháp imputation, scaling và encoding?
2. Các phương pháp phát hiện ngoại lai trên dữ liệu bảng có nhận diện cùng một nhóm quan sát hay không, và việc lọc ngoại lai làm thay đổi phân phối như thế nào?
3. Những phương pháp feature selection và resampling đã thử nghiệm ảnh hưởng ra sao đến F1, Precision, Recall và AUC-ROC?
4. Resize, không gian màu, normalization và augmentation tác động thế nào đến biểu diễn ảnh CIFAR-10 và hiệu năng của bộ phân loại đơn giản?
5. pHash, PCA, t-SNE, Edge Density và các phép kiểm định thống kê cung cấp bằng chứng gì về cấu trúc của dữ liệu ảnh, và đâu là giới hạn của các bằng chứng đó?

### 1.3. Nguyên tắc thực nghiệm

- Dùng seed cố định (`random_state = 42`) cho các thao tác ngẫu nhiên có thể kiểm soát.
- Tách train/test trước khi fit các bước preprocessing dùng trong mô hình. Các scaler, imputer, encoder và mô hình trong pipeline được fit trên phần train tương ứng.
- Target Encoding dùng cross-fitting trên train; test chỉ được transform bằng encoder đã fit.
- SMOTE, ADASYN và Random Under-sampling chỉ áp dụng cho phần train. Test giữ nguyên phân phối ban đầu.
- Augmentation chỉ áp dụng cho ảnh train. Test dùng ảnh gốc; tập test chính thức chỉ được mở sau khi cấu hình đã được chọn trên validation.
- Các thí nghiệm lấy mẫu phải nêu kích thước mẫu. Kết quả từ mẫu con không được diễn giải như kết quả tính trên toàn bộ dữ liệu.
- P-value được đọc cùng giả định của kiểm định, kích thước mẫu, hiệu chỉnh nhiều phép thử và thiết kế lấy mẫu; không diễn giải p-value như kích thước hiệu ứng hoặc quan hệ nhân quả.

## 2. Dữ liệu và kiểm tra điều kiện đầu vào

### 2.1. Adult Census Income

Nguồn dữ liệu: [Hugging Face — scikit-learn/adult-census-income](https://huggingface.co/datasets/scikit-learn/adult-census-income). Bộ dữ liệu chứa hồ sơ điều tra dân số Hoa Kỳ năm 1994; nhãn `income` gồm `<=50K` và `>50K`. Trong `src/data_loading.py`, dấu `?` ở các thuộc tính phân loại được chuyển thành `NaN`, tên cột được chuẩn hóa và các điều kiện tối thiểu của đề được kiểm tra trước khi phân tích.

| Thuộc tính | Kết quả |
|---|---:|
| Số quan sát | 32.561 |
| Thuộc tính đầu vào | 14 |
| Thuộc tính số | 6 |
| Thuộc tính phân loại | 8 |
| Nhãn `<=50K` | 24.720 (75,92%) |
| Nhãn `>50K` | 7.841 (24,08%) |

Bộ dữ liệu đáp ứng yêu cầu tối thiểu 10.000 dòng, 10 thuộc tính, có cả biến số và biến phân loại, đồng thời có thuộc tính với tỷ lệ thiếu ít nhất 5%.

| Thuộc tính | Số giá trị thiếu | Tỷ lệ thiếu |
|---|---:|---:|
| `occupation` | 1.843 | 5,66% |
| `workclass` | 1.836 | 5,64% |
| `native_country` | 583 | 1,79% |
| Các thuộc tính còn lại | 0 | 0% |

Hai thuộc tính `occupation` và `workclass` đáp ứng ngưỡng missing rate 5% theo đề. `native_country` có tỷ lệ thiếu thấp hơn nhưng vẫn được giữ lại trong các phân tích và pipeline tiếp theo. Có 1.836 dòng thiếu đồng thời cả `occupation` và `workclass`.

Adult có một số đặc điểm cần cân nhắc khi tiền xử lý. `capital_gain` và `capital_loss` có trung vị và cả Q1, Q3 bằng 0 trong thống kê mô tả, trong khi giá trị cực đại lần lượt là 99.999 và 4.356. `fnlwgt` cũng có thang đo lớn hơn đáng kể so với các thuộc tính số khác. Những đặc điểm này ảnh hưởng đến RMSE gộp, phát hiện ngoại lai và việc lựa chọn scaler.

### 2.2. CIFAR-10

Nguồn dữ liệu: [Hugging Face — uoft-cs/cifar10](https://huggingface.co/datasets/uoft-cs/cifar10); thông tin bộ dữ liệu gốc tại [University of Toronto](https://www.cs.toronto.edu/~kriz/cifar.html). CIFAR-10 có ảnh RGB kích thước 32×32, chia thành 50.000 ảnh train và 10.000 ảnh test với 10 nhãn: airplane, automobile, bird, cat, deer, dog, frog, horse, ship và truck. Bộ dữ liệu được giới thiệu trong công trình của Krizhevsky {cite}`krizhevsky2009cifar`.

| Thuộc tính | Kết quả |
|---|---:|
| Ảnh train ban đầu | 50.000 |
| Ảnh test | 10.000 |
| Kích thước ảnh | 32×32×3 (RGB) |
| Số lớp | 10 |
| Ảnh mỗi lớp trong train | 5.000 (10%) |
| Tỷ số số ảnh lớp lớn nhất/lớp nhỏ nhất | 1,0 |

CIFAR-10 đáp ứng yêu cầu ít nhất 5 lớp và ít nhất 5.000 ảnh. Không có mất cân bằng lớp theo tần suất trong train; vì vậy, không cần áp dụng resampling cho nhánh ảnh.

## 3. Kết quả và thảo luận — dữ liệu bảng

### 3.1. Phân phối và tương quan

Do Adult có 32.561 quan sát, cả sáu thuộc tính số đều được kiểm định bằng D’Agostino–Pearson (`scipy.stats.normaltest`), phù hợp với quy tắc sử dụng kiểm định này khi $n>5.000$. Kết quả bác bỏ giả thuyết phân phối chuẩn ở mức ý nghĩa 0,05 cho cả sáu thuộc tính.

| Thuộc tính | Thống kê D’Agostino–Pearson | p-value hiển thị | Kết luận |
|---|---:|---:|---|
| `age` | 1.526,01 | hiển thị 0 | Bác bỏ chuẩn |
| `fnlwgt` | 10.662,51 | hiển thị 0 | Bác bỏ chuẩn |
| `capital_gain` | 55.096,55 | hiển thị 0 | Bác bỏ chuẩn |
| `capital_loss` | 29.331,40 | hiển thị 0 | Bác bỏ chuẩn |
| `hours_per_week` | 2.508,92 | hiển thị 0 | Bác bỏ chuẩn |
| `education_num` | 817,16 | $3,59\times10^{-178}$ | Bác bỏ chuẩn |

Năm p-value được hiển thị là `0.000000e+00` do giới hạn biểu diễn số dấu phẩy động (underflow), không phải xác suất bằng 0 tuyệt đối. Với cỡ mẫu lớn, các kiểm định chuẩn rất nhạy; do đó, kết luận được đọc cùng histogram/KDE, skewness và kurtosis. `capital_gain` có skewness 11,954 và kurtosis 154,799; `capital_loss` có skewness 4,595 và kurtosis 20,377. Hai biến này có phân phối lệch phải mạnh, nhiều giá trị 0 và đuôi dài. `fnlwgt` cũng lệch phải (skewness 1,447; kurtosis 6,219). Những dấu hiệu đó là cơ sở cân nhắc Robust Scaling hoặc Quantile Transform, nhưng kiểm định chuẩn không tự xác định scaler nào tối ưu.

Heatmap Pearson và Spearman được tính trên sáu biến số. Không phát hiện cặp nào có tương quan Pearson vượt ngưỡng minh họa $|r|>0,9$. Điều này chỉ nói rằng không thấy tương quan tuyến tính rất mạnh giữa các biến số được đưa vào ma trận; nó không loại trừ quan hệ phi tuyến, quan hệ giữa các biến phân loại hoặc trùng lặp thông tin giữa `education` và `education_num`. Vì vậy, VIF tiếp tục được kiểm tra sau encoding ở chương tiền xử lý.

### 3.2. Missingness và kiểm định MCAR

Missingno matrix xác nhận missing tập trung ở `occupation`, `workclass` và `native_country`, với tỷ lệ được trình bày ở Mục 2.1. Kiểm định Little được triển khai bằng hàm EM tự cài trong `src/tabular_analysis.py`; các thuộc tính phân loại được ordinal-code để tạo ma trận số đầu vào.

Kết quả của phép **Little’s MCAR approximation** là:

$$p=1,12388\times10^{-66}<0,05.$$

Theo phép xấp xỉ này, giả thuyết MCAR bị bác bỏ. Tuy nhiên, kết quả phải được diễn giải thận trọng: Little’s test nguyên bản được xây dựng cho dữ liệu liên tục đa biến dưới các giả định nhất định, trong khi Adult có các cột thiếu chủ yếu là phân loại. Ordinal coding áp đặt thứ tự và khoảng cách số học không nhất thiết có ý nghĩa giữa các category. Vì thế, p-value trên được xem là bằng chứng khám phá chống lại MCAR, không phải kiểm định Little nguyên bản chính xác cho toàn bộ dữ liệu hỗn hợp.

Để bổ sung, notebook kiểm tra mối liên hệ giữa missingness indicator và **giá trị thực sự quan sát được** của covariate khác. Các hàng mà covariate đang kiểm tra cũng bị thiếu được loại khỏi phép thử; trạng thái thiếu đồng thời không bị mã hóa thành category giả. P-value được điều chỉnh bằng Benjamini–Hochberg (BH).

Một số kết quả nổi bật:

| Missingness indicator | Covariate quan sát | p-value sau BH |
|---|---|---:|
| `occupation` thiếu | `hours_per_week` | $5,45\times10^{-186}$ |
| `workclass` thiếu | `hours_per_week` | $4,96\times10^{-185}$ |
| `occupation` thiếu | `education_num` | $2,04\times10^{-35}$ |
| `workclass` thiếu | `education_num` | $8,08\times10^{-35}$ |
| `native_country` thiếu | `education_num` | $4,87\times10^{-8}$ |
| `native_country` thiếu | `hours_per_week` | 0,0577 |

Mann–Whitney U trên các biến số cung cấp bằng chứng bổ trợ tương tự: nhóm thiếu `occupation`/`workclass` có phân phối `hours_per_week` và `education_num` khác nhóm không thiếu sau hiệu chỉnh BH; với `native_country`, khác biệt về `hours_per_week` không còn ý nghĩa ở mức 0,05 (p-BH ≈ 0,0577). Các kết quả này hỗ trợ giả thuyết rằng missingness có liên hệ với một số biến quan sát được, do đó MAR là một khả năng hợp lý. Chúng **không chứng minh MAR**. MNAR cũng không thể bị loại trừ chỉ từ các biến quan sát.

Một số bảng chéo có tần suất kỳ vọng rất nhỏ. Đáng chú ý, phép thử giữa missingness của `occupation` và giá trị quan sát được của `workclass` có `min_expected_count` khoảng 0,001595. Xấp xỉ Chi-square cho phép thử này không đáng tin cậy như các bảng có tần suất kỳ vọng đủ lớn; p-value phải được đọc cùng cảnh báo đó. Ngoài ra, việc thực hiện nhiều kiểm định liên hệ khiến hiệu chỉnh BH cần thiết nhưng không loại bỏ mọi giới hạn của thiết kế.

### 3.3. Imputation có kiểm soát

Benchmark số dùng các dòng complete-case trên sáu thuộc tính số, giới hạn tối đa 12.000 dòng. Mỗi lần lặp tạo thêm 10% missing theo cơ chế MCAR; năm mask có seed khác nhau và tất cả phương pháp dùng chung mask trong cùng lần lặp. KNN và IterativeImputer được scale trước khi fit. Chất lượng chỉ được tính trên các ô bị che nhân tạo.

RMSE thô được báo cáo để giữ đơn vị gốc, nhưng tiêu chí xếp hạng chính là Macro-NRMSE:

$$\mathrm{NRMSE}_j=\frac{\mathrm{RMSE}_j}{s_j},\qquad
\mathrm{Macro\text{-}NRMSE}=\frac{1}{p}\sum_{j=1}^{p}\mathrm{NRMSE}_j,$$

trong đó $s_j$ là độ lệch chuẩn của thuộc tính $j$ trên dữ liệu đầy đủ. Chuẩn hóa theo từng cột giúp tránh để biến có đơn vị lớn như `fnlwgt` chi phối xếp hạng tổng hợp.

| Phương pháp | RMSE trung bình | Macro-NRMSE trung bình ± độ lệch chuẩn |
|---|---:|---:|
| MICE / IterativeImputer | 43.147,27 | **0,9717 ± 0,0209** |
| Mean | 43.215,05 | 0,9815 ± 0,0219 |
| Median | 43.557,95 | 0,9890 ± 0,0221 |
| Mode (trên biến số) | 54.242,52 | 1,0445 ± 0,0230 |
| KNN ($k=10$) | 47.541,19 | 1,2305 ± 0,1931 |
| KNN ($k=5$) | 49.935,54 | 1,2675 ± 0,1971 |
| KNN ($k=3$) | 52.881,09 | 1,3220 ± 0,2078 |

MICE/IterativeImputer dùng BayesianRidge trong `IterativeImputer` và đạt Macro-NRMSE thấp nhất trong bảy cấu hình được thử. Tuy nhiên, chênh lệch với Mean khá nhỏ (0,0098); thí nghiệm chưa có kiểm định so sánh cặp để kết luận khác biệt có ý nghĩa thống kê. Đây cũng là benchmark trên sáu biến số và missing nhân tạo MCAR, không đại diện đầy đủ cho cơ chế MAR/MNAR của dữ liệu thật.

Biến phân loại được đánh giá riêng bằng `SimpleImputer(strategy="most_frequent")` trên các ô category bị che nhân tạo 10%, lặp năm mask. Accuracy trung bình là **0,5657 ± 0,0036**, nhưng khác biệt lớn giữa thuộc tính:

| Thuộc tính | Accuracy trung bình |
|---|---:|
| `native_country` | 0,9160 |
| `race` | 0,8600 |
| `workclass` | 0,7377 |
| `sex` | 0,6803 |
| `marital_status` | 0,4644 |
| `relationship` | 0,4194 |
| `education` | 0,3279 |
| `occupation` | 0,1333 |

Mode có thể khôi phục khá tốt một số thuộc tính tập trung ở ít category, nhưng kém với `occupation` có nhiều giá trị và phân phối phức tạp. Không nên diễn giải Accuracy trung bình thành chất lượng điền khuyết đồng đều cho mọi biến phân loại.

### 3.4. Phát hiện và đánh giá ngoại lai

Các phương pháp được so sánh trên mẫu 6.000 dòng có đủ sáu thuộc tính số. Nhóm phương pháp gồm IQR, Z-score, Isolation Forest với contamination 0,01/0,05/0,10, LOF với `n_neighbors` 10/20/50 và DBSCAN.

| Phương pháp | Số điểm bị gắn cờ | Tỷ lệ |
|---|---:|---:|
| IQR | 2.559 | 42,65% |
| Isolation Forest (0,10) | 600 | 10,00% |
| Z-score ($|z|>3$) | 481 | 8,02% |
| DBSCAN (noise) | 397 | 6,62% |
| Isolation Forest (0,05) | 300 | 5,00% |
| LOF (10/20/50) | 300 mỗi cấu hình | 5,00% |
| Isolation Forest (0,01) | 60 | 1,00% |

IQR đánh dấu tỷ lệ lớn nhất. Một nguyên nhân là `capital_gain` và `capital_loss` zero-inflated, với $Q_1=Q_3=0$; quy tắc IQR có thể gắn cờ nhiều giá trị dương so với phần lớn quan sát bằng 0. Do đó, 42,65% không có nghĩa rằng toàn bộ các quan sát đó là lỗi hoặc phải bị xóa.

Ma trận Jaccard cho thấy mức giao nhau giữa các detector không đồng nhất. Một số cặp nổi bật là Z-score với Isolation Forest 0,10 có Jaccard khoảng 0,54; Isolation Forest 0,05 với 0,10 khoảng 0,50; LOF(10) với LOF(20) khoảng 0,41; Z-score với Isolation Forest 0,05 khoảng 0,39. Các phương pháp có cùng tỷ lệ flag vẫn có thể nhận diện những quan sát khác nhau; detector vì vậy cung cấp góc nhìn bổ sung chứ không phải các phép đo tương đương.

KS được dùng để mô tả khác biệt phân phối giữa tập trước lọc và tập sau khi loại các quan sát theo IQR. Một số KS statistic là `hours_per_week` 0,1805 (p = $1,02\times10^{-62}$), `capital_gain` 0,0822 (p = $2,71\times10^{-13}$), `education_num` 0,0430 (p = 0,000585), `age` 0,0351 (p = 0,00876). Tuy nhiên, tập sau lọc là tập con của tập ban đầu; hai mẫu không độc lập. Vì vậy, p-value KS này chỉ là chỉ báo mô tả mức thay đổi phân phối, không phải kiểm định hai mẫu độc lập hoàn hảo. Không loại bỏ ngoại lai tự động chỉ dựa trên một detector.

### 3.5. Scaling và kiểm định phương sai

Các phép biến đổi được fit trên train gồm Min-Max [0,1], Z-score, Robust Scaling, Quantile Transform với đầu ra uniform và Quantile Transform với đầu ra normal. Levene được áp dụng theo từng thuộc tính để so sánh phương sai giữa hai nhóm nhãn thu nhập sau biến đổi; p-value được hiệu chỉnh BH.

Trong lần chạy hiện tại, Min-Max [0,1], Z-score và Robust Scaling cho cùng thống kê Levene và p-value trên từng thuộc tính. Đây là hệ quả phù hợp với tính chất affine theo cột của ba phép biến đổi: thay đổi vị trí/thang đo nhưng không làm thay đổi cấu trúc so sánh phương sai giữa hai nhóm mà Levene nhận diện. Với các thuộc tính, p-value BH của các phép biến đổi affine đều nhỏ hơn 0,05 (ví dụ `fnlwgt` khoảng 0,00265 và `hours_per_week` khoảng 0,00373), cho thấy phương sai giữa hai nhóm nhãn vẫn khác nhau.

Quantile Transform là phép biến đổi phi tuyến, làm thay đổi thứ hạng/khoảng cách giữa các giá trị và tạo thống kê Levene khác. Với Quantile-uniform, `education_num` có p-BH khoảng 0,0493, sát ngưỡng 0,05; các thuộc tính khác có bằng chứng khác biệt phương sai mạnh hơn. Quantile-normal cũng cho các thống kê khác với nhóm scaler affine. Levene không phải thước đo tổng quát để xếp hạng scaler và không chứng minh scaler nào có hiệu năng phân loại tốt hơn. Lựa chọn cần xét đồng thời độ lệch, ngoại lai, trực quan hóa phân phối và hiệu năng của pipeline downstream.

### 3.6. Encoding và đa cộng tuyến

Các thuộc tính phân loại được so sánh bằng One-Hot, Ordinal, Target Encoding cross-fit, Binary Encoding và Frequency Encoding. `native_country` có 40 giá trị duy nhất, là biến high-cardinality theo ngưỡng 20 của đề; các biến khác có số category thấp hơn (ví dụ `education` 16, `occupation` 14).

| Phương pháp | Số chiều sau encoding | Số thành phần SVD | Tổng EVR của tối đa 10 thành phần |
|---|---:|---:|---:|
| One-Hot | 93 | 10 | 0,6003 |
| Ordinal | 8 | 7 | 0,9980 |
| Target (cross-fit) | 8 | 7 | 0,9924 |
| Binary | 6 | 5 | 0,9709 |
| Frequency | 8 | 7 | 0,9952 |

EVR ở đây là tổng phương sai giải thích bởi tối đa 10 thành phần SVD fit trên train; đây là chỉ số mô tả khả năng nén của ma trận biểu diễn, không phải tỷ lệ thông tin nhãn thu nhập được giữ lại. Biểu diễn có EVR cao hơn không mặc nhiên tạo bộ phân loại tốt hơn. Target Encoding dùng cross-fitting 5-fold trên train để hạn chế target leakage; test chỉ được transform. One-Hot dùng `handle_unknown='ignore'`; notebook ghi nhận category chưa thấy ở test được mã hóa thành vector all-zero cho cột tương ứng.

VIF được tính trên mẫu chung 3.000 hàng và 96 đặc trưng mã hóa được đưa vào phép tính. Kết quả tổng hợp:

| Encoding | VIF lớn nhất | Số VIF vô hạn | Nhận xét |
|---|---:|---:|---|
| One-Hot | $\infty$ | 2 | Có cột VIF rất lớn/vô hạn; xuất hiện phụ thuộc tuyến tính sau mã hóa |
| Ordinal | 1,584 | 0 | VIF tối đa thấp trong mẫu kiểm tra |
| Target | 18,061 | 0 | Có một số quan hệ tuyến tính đáng chú ý |
| Binary | 1,517 | 0 | VIF tối đa thấp trong mẫu kiểm tra |
| Frequency | 1,949 | 0 | VIF tối đa thấp trong mẫu kiểm tra |

One-Hot có hai VIF vô hạn và một số VIF rất lớn, đặc biệt ở các cột có thông tin liên hệ với `education_num`/`education`; đây là dấu hiệu cần rà lại cấu trúc biểu diễn và các quan hệ phụ thuộc. Do One-Hot có giá trị vô hạn, mean VIF không nên được so sánh trực tiếp với các phương pháp còn lại. VIF thấp của Ordinal/Binary/Frequency cũng không chứng minh chúng mã hóa tốt hơn về mặt dự báo; các mã số có thể không bảo toàn ý nghĩa danh mục.

### 3.7. Feature selection và giảm chiều

Các phép lọc được đánh giá bằng Stratified 5-fold CV và F1 của lớp dương (`scoring="f1"`), không phải Macro-F1. Các cấu hình sử dụng nhóm đầu vào và số lượng đặc trưng khác nhau, vì vậy bảng dưới đây so sánh các pipeline đã thử nghiệm thay vì xếp hạng thuật toán trong điều kiện hoàn toàn đồng nhất.

| Phương pháp/cấu hình | Nhóm đầu vào | Số đặc trưng | Mean 5-fold F1 | Độ lệch chuẩn |
|---|---|---:|---:|---:|
| ANOVA F-test | Số | 6 | 0,5069 | 0,0090 |
| Chi-square | Phân loại | 40 | 0,5872 | 0,0134 |
| Mutual Information | Hỗn hợp đã preprocessing | 40 | 0,6422 | 0,0078 |
| Random Forest importance | Hỗn hợp đã preprocessing | 20 | 0,6334 | 0,0088 |
| Gradient Boosting importance | Hỗn hợp đã preprocessing | 20 | **0,6433** | 0,0088 |

Trong các cấu hình được thử, Gradient Boosting importance với 20 đặc trưng đạt F1 trung bình cao nhất, rất gần Mutual Information với 40 đặc trưng. Random Forest importance cũng cho kết quả tương đối gần. ANOVA và Chi-square ở các số đặc trưng đã chọn cho F1 thấp hơn. Tuy nhiên, không thể kết luận Gradient Boosting luôn tốt nhất vì các phương pháp không dùng cùng nhóm đầu vào và số chiều.

Các đặc trưng quan trọng theo Random Forest gồm `age`, `fnlwgt`, nhóm hôn nhân `Married-civ-spouse`, `hours_per_week`, `education_num` và `capital_gain`. Với Gradient Boosting, `Married-civ-spouse`, `education_num` và `capital_gain` có importance nổi bật. Điều này cho thấy cả yếu tố nhân khẩu học, thời lượng làm việc và vốn tăng/giảm đều đóng góp vào dự đoán trong các mô hình đã thử; importance không phải bằng chứng nhân quả.

RFE được đánh giá bằng nested 5-fold CV để preprocessing và lựa chọn đặc trưng diễn ra bên trong các fold. Trên mẫu train phân tầng tối đa 2.000 dòng, Outer 5-fold F1 đạt **0,6386 ± 0,0338**. Số đặc trưng được chọn theo năm outer fold là `[50, 75, 75, 75, 75]`. Sự khác nhau giữa các fold cho thấy số lượng đặc trưng được lựa chọn phụ thuộc vào phân hoạch dữ liệu. Kết quả này không được thay bằng kết quả RFECV cũ vì quy trình hiện tại đã được thiết kế lại để hạn chế preprocessing leakage.

PCA trên sáu thuộc tính số cho cumulative explained variance lần lượt khoảng 0,2179 (1 PC), 0,3913 (2 PCs), 0,5611 (3 PCs), 0,7186 (4 PCs), 0,8663 (5 PCs) và 1,0 (6 PCs). t-SNE và UMAP được dùng để trực quan hóa mẫu có giới hạn; các hình nhúng chỉ phục vụ khám phá cấu trúc lân cận, không thay thế chỉ số đánh giá mô hình hoặc chứng minh quan hệ nhân quả.

### 3.8. Class imbalance và đánh giá mô hình

Nhãn `>50K` chiếm 24,08%, thấp hơn đáng kể so với `<=50K` (75,92%). Thí nghiệm so sánh Baseline, SMOTE, ADASYN và Random Under-sampling trên các thuộc tính số để tránh nội suy giá trị giả cho mã One-Hot. Dữ liệu train được chia thêm fit-train/validation phân tầng; sampler được chọn dựa trên validation macro-F1. Chỉ phương pháp được chọn mới được fit lại trên toàn bộ train và đánh giá trên test nguyên trạng.

| Phương pháp | Precision (validation) | Recall | F1-macro | AUC-ROC |
|---|---:|---:|---:|---:|
| Baseline | **0,6997** | 0,4048 | **0,6993** | **0,8336** |
| SMOTE | 0,4788 | 0,7482 | 0,6991 | 0,8290 |
| Random Under-sampling | 0,4782 | 0,7442 | 0,6982 | 0,8304 |
| ADASYN | 0,4398 | **0,8096** | 0,6732 | 0,8255 |

Baseline được chọn vì có F1-macro validation cao nhất (0,6993), dù chênh lệch với SMOTE nhỏ. SMOTE và Random Under-sampling tăng Recall nhưng giảm Precision rõ rệt; ADASYN có Recall cao nhất nhưng F1-macro thấp hơn. Do đó, resampling không mặc nhiên cải thiện hiệu năng tổng thể; lựa chọn tùy thuộc chi phí false negative/false positive và metric mục tiêu.

Kết quả đánh giá cuối cùng trên test chưa resample của Baseline:

| Metric | Test |
|---|---:|
| Precision | 0,7022 |
| Recall | 0,3865 |
| F1-macro | 0,6918 |
| AUC-ROC | 0,8328 |

Chỉ Baseline được đánh giá cuối cùng trên test vì đây là cấu hình đã được chọn bằng validation. Các sampler còn lại được so sánh trên validation, không được báo cáo như các kết quả test độc lập. Cách làm này giữ test khỏi quá trình lựa chọn mô hình; đồng thời cần ghi nhận đây là giới hạn khi so sánh test giữa tất cả các sampler theo đúng cùng một protocol.

### 3.9. Tổng hợp nhánh Tabular

Các kết quả cho thấy không có một thao tác tiền xử lý duy nhất tối ưu cho mọi thuộc tính. Với sáu biến số và MCAR nhân tạo, MICE/IterativeImputer đứng đầu theo Macro-NRMSE, nhưng Mean gần tương đương. Với categorical, Mode có Accuracy trung bình vừa phải và thay đổi mạnh theo cột. IQR rất nhạy trên biến zero-inflated; các detector khác tạo ra các tập ngoại lai chỉ giao nhau một phần. Ba phép scaling affine cho kết quả Levene giống nhau, nên Levene không giúp xếp hạng chúng. Encoding làm thay đổi mạnh số chiều và cấu trúc đa cộng tuyến; One-Hot giữ thông tin danh mục trực tiếp nhưng có một số VIF vô hạn, trong khi các encoding gọn hơn cần được đọc cùng giả định về thứ tự/tần suất/mục tiêu.

Về lựa chọn đặc trưng, Gradient Boosting importance và Mutual Information có F1 CV cao nhất trong cấu hình được thử; nested RFE cho ước lượng outer-CV ít thiên lệch hơn so với quy trình chọn đặc trưng không lồng. Với class imbalance, Baseline giữ Precision và F1-macro cao hơn rất nhẹ trên validation; resampling cải thiện Recall nhưng làm tăng false positive. Vì vậy, kết luận hợp lý là chọn phương pháp theo mục tiêu cụ thể và giữ nguyên tập test đến bước đánh giá cuối cùng, không áp dụng một công thức tiền xử lý máy móc cho tất cả biến.

## 4. Kết quả và thảo luận — dữ liệu ảnh

### 4.1. Cân bằng lớp, phân phối pixel và độ sáng/độ tương phản

Mỗi lớp CIFAR-10 có đúng 5.000 ảnh train, tương ứng 10%; tỷ số lớp nhiều nhất/lớp ít nhất bằng 1,0. Không có bằng chứng về mất cân bằng theo tần suất lớp và không cần resampling.

Histogram/KDE được vẽ trên mẫu 300.000 pixel mỗi kênh. Thống kê trên toàn bộ train cho thấy tỷ lệ pixel gần bão hòa (giá trị ≥250) là 2,472% ở R, 2,395% ở G và 2,778% ở B; tỷ lệ pixel bằng 255 lần lượt là 0,941%, 0,959% và 1,009%. Theo lớp, `truck` có tỷ lệ pixel RGB ≥250 trung bình cao nhất (4,660%), tiếp theo `airplane` (4,018%) và `automobile` (3,984%); `deer` thấp nhất (0,919%). Đây là thống kê theo pixel, không trực tiếp đo mức thông tin phân loại của từng kênh.

Độ sáng được đo bằng mean intensity trên ảnh xám; độ tương phản thô được đo bằng standard deviation cường độ xám trong từng ảnh. Bảng sau trình bày trung bình theo lớp:

| Lớp | Mean intensity trung bình | Contrast trung bình |
|---|---:|---:|
| Airplane | **0,5550** | 0,1826 |
| Automobile | 0,4575 | 0,2262 |
| Bird | 0,4861 | 0,1633 |
| Cat | 0,4618 | 0,2055 |
| Deer | 0,4603 | **0,1626** |
| Dog | 0,4687 | 0,2055 |
| Frog | **0,4384** | 0,1706 |
| Horse | 0,4800 | 0,2104 |
| Ship | 0,5200 | 0,2033 |
| Truck | 0,4877 | **0,2395** |

Airplane có mean intensity cao nhất và frog thấp nhất. Truck có contrast trung bình cao nhất, deer thấp nhất. Kích thước hiệu ứng giữa lớp là $\eta^2=0,068$ đối với độ sáng và $\eta^2=0,172$ đối với độ tương phản. Các khác biệt mô tả này không có nghĩa độ sáng/độ tương phản đủ để phân loại 10 lớp độc lập; phân phối giữa các lớp vẫn có thể chồng lấp.

### 4.2. Phát hiện ảnh trùng/gần trùng bằng pHash

pHash 64-bit được tính trên toàn bộ 50.000 ảnh train. SHA-256 được áp dụng trên mảng pixel để xác nhận bản sao pixel-identical; pHash chỉ tạo ứng viên dựa trên cấu trúc cảm nhận. Kết quả:

| Kiểm tra | Kết quả |
|---|---:|
| Ảnh pixel-identical trong train theo SHA-256 | 0 |
| Ảnh bị loại tự động | 0 |
| Nhóm cùng pHash phát hiện | 15 |
| Số ảnh vượt quá phần tử đầu trong các nhóm cùng pHash | 15 (0,030% train) |
| Cặp Hamming = 0 trên toàn train | 15 |
| Cặp Hamming = 2 trên toàn train | 92 |
| Tổng cặp pHash ứng viên Hamming ≤2 | 107 |

Một phép rà soát ban đầu trên mẫu xác định 5.000 ảnh không phát hiện cặp Hamming ≤2; phép quét toàn bộ 50.000 hash sau đó phát hiện 107 cặp. Hai kết quả không mâu thuẫn: phép rà soát mẫu không chứa các cặp này, còn phép quét toàn bộ tập tăng khả năng tìm thấy các cặp hiếm.

Trong lần chạy này, tất cả 50.000 hash đều có đúng 32 bit bằng 1. Do hai hash có cùng popcount, khoảng cách Hamming quan sát được là số chẵn; vì thế ngưỡng Hamming ≤3 tương đương ≤2 trên tập hash hiện tại. Đây là đặc tính của biến thể pHash được cài đặt và bộ dữ liệu này, không phải quy luật áp dụng cho mọi thuật toán hash hoặc dataset.

MAD được dùng để so sánh sai khác pixel của ứng viên với nền 2.000 cặp ngẫu nhiên. MAD nền có minimum 27,23, phân vị 1% là 40,12, phân vị 5% là 46,82 và median 70,36 (thang 0–255). Các tầng MAD chỉ là phân nhóm mô tả dựa trên nền tham chiếu, không phải p-value hoặc mức ý nghĩa thống kê. Phần lớn cặp ứng viên nằm ở vùng MAD thấp, nhưng vẫn có một số cặp có MAD cao hơn; pHash do đó có thể tạo false positive. Chỉ các bản sao pixel-identical được xác nhận bằng SHA-256 mới được loại tự động; các ứng viên pHash khác được giữ lại.

### 4.3. Kiểm tra ứng viên trùng lặp giữa train và test

Không phát hiện cặp pixel-identical train–test theo SHA-256. pHash với Hamming ≤2 phát hiện 43 cạnh ứng viên: 4 cạnh Hamming =0 và 39 cạnh Hamming =2. Các cạnh này tác động tới 40 ảnh test riêng biệt, tương ứng 0,40% tập test. Tất cả 43 cạnh ứng viên được phát hiện đều nối hai ảnh cùng lớp.

| Tập cặp | Số cạnh ứng viên | Cạnh cùng lớp | Tỷ lệ cùng lớp | Null mean cạnh cùng lớp |
|---|---:|---:|---:|---:|
| Train–train | 107 | 107 | 100% | 10,5925 |
| Train–test | 43 | 43 | 100% | 4,2610 |

Permutation test trên đồ thị cạnh bảo toàn số lượng nhãn trong từng split và hoán vị nhãn trên các nút ảnh, với 2.000 lần hoán vị. P-value Monte Carlo cho cả train–train và train–test bằng 0,00049975, là giá trị nhỏ nhất đạt được theo hiệu chỉnh cộng một với số lần hoán vị này. Kết quả cho thấy enrichment mạnh về cùng lớp trong **tập cạnh ứng viên đã được pHash phát hiện**. Nó không ước lượng được các near-duplicate mà pHash bỏ sót và không chứng minh tất cả cặp cùng lớp là bản sao. Không dùng phép tính $0.1^n$ vì các cạnh có thể dùng chung ảnh, do đó không độc lập.

Trong phân tầng MAD, các ứng viên train–test có 4 cặp Hamming 0 thuộc tầng dưới minimum nền; 38/39 cặp Hamming 2 thuộc tầng dưới minimum và 1 cặp ở vùng từ minimum đến phân vị 1%. Với train–train, nhóm Hamming 0 có 13 cặp dưới minimum và 2 cặp trong vùng tiếp theo; nhóm Hamming 2 có 74 cặp dưới minimum, 13 cặp trong vùng từ minimum đến phân vị 1% và 5 cặp từ phân vị 1% đến median. Không có cặp nào thuộc tầng MAD từ median trở lên. Một số cặp được kiểm tra trực quan; không khẳng định mọi cạnh ứng viên đều đã được xác nhận thủ công.

Tỷ lệ 40/10.000 ảnh test bị gắn cờ cho biết tỷ lệ mẫu cần phân tích độ nhạy, không phải ước lượng trực tiếp mức accuracy bị thổi phồng. Tập test chính thức vẫn được giữ nguyên cho đánh giá chính; kết quả sau khi loại 40 ảnh chỉ được báo cáo như sensitivity analysis sau khi lựa chọn pipeline.

### 4.4. Resize và đánh giá chất lượng ảnh

CIFAR-10 gốc đã có kích thước 32×32. Thí nghiệm lấy 300 ảnh, resize đến kích thước đích rồi reconstruct về 32×32 trước khi tính SSIM và PSNR. Vì vậy, đây là phép đo round-trip resize–reconstruction, không phải phép đo trực tiếp phân loại ở ảnh 64×64 hoặc 128×128.

| Kích thước trung gian | Mean SSIM ± SD | Mean PSNR ± SD (dB) |
|---|---:|---:|
| 32×32 | 1,0000 ± 0,0000 | $\infty$ |
| 64×64 | 0,9966 ± 0,0015 | 41,45 ± 2,70 |
| 128×128 | 0,9954 ± 0,0020 | 40,11 ± 2,71 |

Các giá trị SSIM đều gần 1, cho thấy cấu trúc tổng thể sau round-trip gần ảnh gốc. 64×64 cho SSIM/PSNR cao hơn nhẹ so với 128×128 trong phép thử này. Upscale không tạo thông tin chi tiết mới; không thể từ SSIM/PSNR suy ra cấu hình có độ phân giải cao hơn sẽ phân loại tốt hơn. Trong Ablation Study, các ảnh được đưa về 32×32 để giữ cùng số chiều đầu vào.

### 4.5. Không gian màu và PCA-50

PCA được fit trên cùng mẫu 1.500 ảnh train, với 50 thành phần trong từng không gian màu.

| Không gian màu | Số chiều đầu vào | Explained variance của 50 PCs |
|---|---:|---:|
| Grayscale | 1.024 | **0,8719** |
| RGB | 3.072 | 0,8507 |
| LAB | 3.072 | 0,8257 |
| HSV | 3.072 | 0,7261 |

Grayscale giữ explained variance cao nhất trong phép PCA-50 không giám sát. Tuy nhiên, Ablation Study cho thấy Grayscale có Macro-F1 thấp hơn LAB. Điều này minh họa rằng phương sai tổng thể được giữ lại không đồng nhất với thông tin phân biệt lớp; một biểu diễn giữ nhiều phương sai có thể giữ cả biến thiên không hữu ích cho nhãn. Việc chuẩn hóa HSV/LAB được thực hiện theo miền giá trị của từng kênh, tránh áp dụng một thang chia chung không phù hợp cho Hue/L/A/B.

### 4.6. Normalization và kiểm định KS

Bốn phương pháp chuẩn hóa được so sánh: Min-Max [0,1], Min-Max [-1,1], Z-score toàn cục và Z-score theo từng kênh. Kiểm định paired permutation KS sử dụng 10.000 cặp pixel cho mỗi kênh, lấy từ tối đa 1.024.000 pixel/kênh; có 199 lần hoán vị và hiệu chỉnh BH.

| Phương pháp | KS statistic R | KS statistic G | KS statistic B | p-BH |
|---|---:|---:|---:|---:|
| Min-Max [0,1] | 0,0000 | 0,0000 | 0,0000 | 1,0000 |
| Min-Max [-1,1] | 0,5434 | 0,5627 | 0,6083 | 0,00667 |
| Z-score global | 0,4869 | 0,5070 | 0,5819 | 0,00667 |
| Z-score per-channel | 0,5180 | 0,5188 | 0,5518 | 0,00667 |

Min-Max [0,1] không làm thay đổi dữ liệu pixel vì ảnh đã được biểu diễn trong miền [0,1], do đó KS statistic bằng 0 và p=1. Các phép biến đổi còn lại tạo ra khác biệt phân phối pixel trong mẫu paired permutation. Tuy nhiên, p-value nhỏ nhất có thể đạt được là 0,005 do chỉ có 199 lần hoán vị; pixel trong cùng ảnh còn có phụ thuộc không gian. KS ở đây mô tả mức thay đổi phân phối, không đánh giá trực tiếp chất lượng phân loại hoặc chứng minh một phương pháp normalization tốt hơn.

### 4.7. Augmentation và thay đổi biểu diễn

Sáu phép augmentation được khảo sát: horizontal flip, vertical flip, rotate 15°, random crop, Gaussian noise và brightness/contrast. t-SNE được dùng để trực quan hóa mẫu gồm 200 ảnh gốc và các phiên bản augmented tương ứng; PCA-30 được fit trên ảnh gốc rồi dùng để biểu diễn các phiên bản. Bảng dưới dùng median khoảng cách láng giềng gần nhất trong biểu diễn PCA-30:

| Biến đổi | Median nearest-neighbor distance |
|---|---:|
| Original → Original | 8,385 |
| Horizontal Flip | 6,706 |
| Vertical Flip | 7,852 |
| Rotate 15° | 4,187 |
| Random Crop | 5,458 |
| Gaussian Noise | 0,243 |
| Brightness/Contrast | 3,362 |

Gaussian Noise có khoảng cách trung vị nhỏ nhất theo metric này, nghĩa là ảnh sau nhiễu vẫn gần ảnh nguồn trong biểu diễn PCA-30 được dùng. Không đủ cơ sở để kết luận nhiễu nằm hoàn toàn ngoài không gian thành phần chính. t-SNE và khoảng cách láng giềng cung cấp góc nhìn về thay đổi biểu diễn; tác động đến phân loại được đánh giá riêng bằng Ablation Study. Đối chứng duplicate-original với số dòng train gấp đôi giúp phân biệt một phần hiệu ứng augmentation với hiệu ứng chỉ tăng số lượng mẫu.

### 4.8. PCA nâng cao và mức độ tách lớp

IncrementalPCA được fit theo batch trên toàn bộ 50.000 ảnh train sau bước kiểm tra exact duplicate; vì không có ảnh pixel-identical nên số ảnh train giữ nguyên. 1.024 thành phần được tính.

| Ngưỡng cumulative explained variance | Số thành phần tối thiểu |
|---|---:|
| 90% | 99 |
| 95% | 217 |
| 99% | 659 |

Với 1.024 thành phần đã tính, cumulative explained variance đạt 0,996506 (99,6506%). Phép chiếu toàn train vào 50 PCs đầu tạo ma trận 50.000×50. Các hình PCA/t-SNE sử dụng mẫu trực quan 5.000 ảnh; silhouette theo nhãn được tính trên mẫu 2.000 ảnh. PC1 và PC2 giải thích tổng cộng 40,69% phương sai. Silhouette theo nhãn là -0,1262 trên PC1–PC2 và -0,0644 trên 50 PCs đầu. Giá trị âm cho thấy nhãn lớp không tạo thành cụm tách biệt tốt theo khoảng cách Euclidean trong các biểu diễn PCA này; nó không thay thế kết quả phân loại.

Biểu đồ PCA 2D trong notebook được fit riêng trên mẫu 5.000 ảnh, không phải phép chiếu trực tiếp từ mô hình IncrementalPCA fit trên toàn bộ train. Cần phân biệt hai quy trình này khi diễn giải hình.

### 4.9. Edge Detection và Edge Density

Sobel, Prewitt và Canny được thử với hai bộ tham số mỗi phương pháp, tổng cộng sáu cấu hình. Edge Density là tỷ lệ pixel được đánh dấu là cạnh trên mỗi ảnh; phân tích dùng mẫu 1.000 ảnh train. ANOVA một chiều, Levene và Kruskal–Wallis (kèm hiệu chỉnh BH) được dùng để đánh giá khác biệt theo lớp.

| Cấu hình | $\eta^2$ | Levene p-value | Kruskal–Wallis p-BH |
|---|---:|---:|---:|
| Sobel A | 0,129 | 0,00249 | $1,60\times10^{-24}$ |
| Sobel B | 0,110 | 0,00338 | $5,09\times10^{-20}$ |
| Prewitt A | 0,128 | 0,000768 | $9,33\times10^{-25}$ |
| Prewitt B | 0,102 | 0,00486 | $1,45\times10^{-18}$ |
| Canny A | **0,212** | $6,99\times10^{-10}$ | $2,79\times10^{-36}$ |
| Canny B | **0,211** | $3,64\times10^{-8}$ | $3,35\times10^{-39}$ |

Canny A và Canny B có kích thước hiệu ứng $\eta^2$ lớn nhất trong sáu cấu hình, cho thấy Edge Density khác nhau giữa các lớp ở mức tổng thể rõ hơn trong mẫu này. Tuy nhiên, Levene có p-value nhỏ ở cả sáu cấu hình, báo hiệu giả định đồng nhất phương sai của ANOVA bị vi phạm. Kruskal–Wallis sau hiệu chỉnh BH cũng cho khác biệt tổng thể giữa lớp ở cả sáu cấu hình, là bằng chứng bổ trợ ít phụ thuộc giả định chuẩn hơn. Các kiểm định tổng thể không xác định cặp lớp nào khác nhau; không thể suy ra Edge Density một mình đủ để phân loại 10 lớp.

### 4.10. Ablation Study bằng Logistic Regression

Ablation dùng tối đa 10.000 ảnh lấy từ train, chia phân tầng thành 8.000 ảnh fit-train và 2.000 ảnh validation. Test chính thức gồm 10.000 ảnh được giữ riêng trong bước lựa chọn. Các preprocessing fit trên fit-train; augmentation chỉ áp dụng cho train. Với augmentation, số dòng train là 16.000 (8.000 ảnh gốc cùng 8.000 ảnh biến đổi). Duplicate-original control cũng có 16.000 dòng bằng cách nhân đôi ảnh gốc không biến đổi.

Tất cả Logistic Regression được xếp hạng đều hội tụ. Cấu hình được chọn bằng validation Macro-F1. Bảng dưới tổng hợp đầy đủ các cấu hình đã thử:

| Biểu diễn/cấu hình | Số chiều | Số dòng train | Validation Accuracy | Validation Macro-F1 |
|---|---:|---:|---:|---:|
| LAB color space | 3.072 | 8.000 | **0,4020** | **0,3996** |
| Augmentation: Random Crop | 3.072 | 16.000 | 0,3870 | 0,3846 |
| Resize 128 (round-trip) | 3.072 | 8.000 | 0,3850 | 0,3836 |
| Augmentation: Horizontal Flip | 3.072 | 16.000 | 0,3830 | 0,3813 |
| Resize 32 | 3.072 | 8.000 | 0,3790 | 0,3783 |
| RGB baseline (Min-Max [0,1]) | 3.072 | 8.000 | 0,3790 | 0,3783 |
| Augmentation: Rotate 15° | 3.072 | 16.000 | 0,3810 | 0,3778 |
| Resize 64 (round-trip) | 3.072 | 8.000 | 0,3785 | 0,3776 |
| Duplicate original control (2×) | 3.072 | 16.000 | 0,3695 | 0,3693 |
| Augmentation: Gaussian Noise | 3.072 | 16.000 | 0,3615 | 0,3617 |
| PCA-50 | 50 | 8.000 | 0,3640 | 0,3617 |
| Augmentation: Brightness/Contrast | 3.072 | 16.000 | 0,3575 | 0,3584 |
| Min-Max [-1,1] | 3.072 | 8.000 | 0,3545 | 0,3547 |
| HSV color space | 3.072 | 8.000 | 0,3305 | 0,3304 |
| Z-score per-channel | 3.072 | 8.000 | 0,3175 | 0,3191 |
| Augmentation: Vertical Flip | 3.072 | 16.000 | 0,3225 | 0,3189 |
| Z-score global | 3.072 | 8.000 | 0,3155 | 0,3169 |
| Grayscale color space | 1.024 | 8.000 | 0,2695 | 0,2669 |
| Edge Prewitt A | 1.024 | 8.000 | 0,2340 | 0,2315 |
| Edge Prewitt B | 1.024 | 8.000 | 0,2275 | 0,2269 |
| Edge Sobel B | 1.024 | 8.000 | 0,2265 | 0,2244 |
| Edge Canny B | 1.024 | 8.000 | 0,2240 | 0,2217 |
| Edge Sobel A | 1.024 | 8.000 | 0,2230 | 0,2209 |
| Edge Canny A | 1.024 | 8.000 | 0,2130 | 0,2119 |

LAB đạt Macro-F1 validation cao nhất (0,3996), tiếp theo là Random Crop (0,3846), Resize 128 (0,3836) và Horizontal Flip (0,3813). RGB baseline đạt 0,3783. Duplicate-original control đạt 0,3693; do đó các phép augmentation tốt nhất trong bảng vượt đối chứng tăng gấp đôi số dòng, nhưng mức cải thiện không thể quy cho augmentation một cách tuyệt đối ngoài phạm vi protocol này. Vertical Flip, Gaussian Noise và Brightness/Contrast không cải thiện so với RGB baseline trong lần thử này. Các edge map riêng lẻ có Macro-F1 thấp nhất (0,2119–0,2315), cho thấy Edge Density khác biệt theo lớp không đồng nghĩa ảnh cạnh đơn sắc là biểu diễn đủ tốt cho phân loại.

Sau khi chọn LAB trên validation, mô hình được fit lại trên toàn bộ pool 10.000 ảnh train và chỉ đánh giá một lần trên test chính thức:

| Metric | Test chính thức |
|---|---:|
| Accuracy | **0,4028** |
| Macro-F1 | **0,3998** |
| Trạng thái hội tụ | True |
| Số iteration | 149 |

Trong phân tích độ nhạy sau lựa chọn, loại 40 ảnh test bị gắn cờ pHash near-duplicate (n còn 9.960) cho Accuracy 0,4027 và Macro-F1 0,3997. Kết quả gần như không đổi. Phân tích này không tham gia lựa chọn cấu hình; tỷ lệ 0,40% ảnh bị gắn cờ cũng không phải ước lượng trực tiếp mức tăng/giảm accuracy do trùng lặp.

Kết luận LAB là cấu hình tốt nhất chỉ giới hạn trong các biểu diễn, augmentation, cấu hình Logistic Regression và một lần chia fit/validation có seed cố định trong thí nghiệm. Nó không chứng minh LAB luôn tốt hơn RGB cho mọi kiến trúc hoặc bộ dữ liệu ảnh.

### 4.11. Tổng hợp nhánh Image

CIFAR-10 cân bằng lớp, nên không cần resampling. EDA pHash tìm được một số ứng viên cùng lớp, nhưng không có bản sao pixel-identical theo SHA-256; các ứng viên không được tự động xóa. Phân tích brightness/contrast cho thấy đặc trưng cường độ có khác biệt giữa lớp, nhưng không đủ để thay thế mô hình phân loại.

Các kết quả preprocessing cho thấy Grayscale giữ explained variance cao nhất ở PCA-50 nhưng có hiệu năng phân loại thấp hơn LAB; đây là minh họa rõ rằng bảo toàn phương sai không đồng nghĩa giữ thông tin phân biệt lớp. Trong Ablation, LAB là lựa chọn tốt nhất theo validation và có kết quả test ổn định trong sensitivity analysis. Random Crop và Horizontal Flip cải thiện nhẹ so với RGB baseline, trong khi một số augmentation khác và các edge-map representation làm giảm hiệu năng. PCA cung cấp mô tả cấu trúc phương sai toàn tập, nhưng silhouette âm cho thấy các lớp chưa tách tốt trong không gian PCA được kiểm tra.

## 5. Pipeline được lựa chọn và khuyến nghị theo bằng chứng

### 5.1. Tabular — Adult Census Income

Không có một pipeline duy nhất đã được chứng minh tối ưu cho mọi mục tiêu. Từ các thí nghiệm, có thể rút ra các lựa chọn thực hành sau:

1. **Giữ và mô tả missing trước khi điền.** Hai biến thiếu trên 5% cần được xử lý có chủ đích. Với biến số, MICE/IterativeImputer có Macro-NRMSE thấp nhất trong benchmark MCAR, nhưng Mean gần tương đương; lựa chọn thực tế nên cân nhắc chi phí tính toán và cơ chế thiếu thật. Với category, không nên xem Mode là khôi phục đồng đều; `occupation` có Accuracy chỉ 0,1333 trong benchmark.
2. **Không xóa ngoại lai chỉ dựa trên tỷ lệ detector.** IQR đánh dấu nhiều điểm do zero-inflation. Nên giữ cờ ngoại lai như một đặc trưng chẩn đoán, rà soát từng biến và cân nhắc Robust Scaling; chỉ loại khi có bằng chứng dữ liệu lỗi hoặc mục tiêu phân tích cho phép.
3. **Chọn scaler theo phân phối và downstream.** Robust Scaling là lựa chọn có cơ sở khi có đuôi dài/ngoại lai; Quantile Transform có thể hữu ích khi muốn thay đổi hình dạng phân phối. Levene không xếp hạng được Min-Max, Z-score và Robust vì thống kê giống nhau trong phép thử.
4. **Chọn encoding theo kiểu thuộc tính và mức cardinality.** One-Hot giữ biểu diễn danh mục rõ ràng nhưng tăng số chiều và có VIF vô hạn ở một số cột; Binary/Frequency/Target giúp biểu diễn gọn hơn cho `native_country` 40 category. Target Encoding phải cross-fit trong train và test chỉ transform.
5. **Lựa chọn đặc trưng có validation chặt chẽ.** Gradient Boosting importance và Mutual Information là hai pipeline có F1 CV cao nhất trong số cấu hình lọc đã thử; nested RFE cung cấp ước lượng outer-CV. Không dùng test để chọn số đặc trưng.
6. **Không resample nếu metric validation không cải thiện.** Baseline được chọn theo Macro-F1 validation và đạt Macro-F1 0,6918 trên test nguyên trạng. SMOTE/Under-sampling cải thiện Recall nhưng giảm Precision; chọn sampler phải theo chi phí sai lầm của bài toán.

### 5.2. Image — CIFAR-10

1. **Giữ nguyên dữ liệu nếu không có exact duplicate.** SHA-256 không phát hiện ảnh pixel-identical, do đó không có ảnh train nào bị loại tự động. pHash dùng để flag và phân tích, không phải cơ chế xóa ảnh tự động.
2. **Không resample lớp.** Mỗi lớp có 5.000 ảnh train; tỷ lệ max/min bằng 1.
3. **LAB là lựa chọn tốt nhất trong Ablation hiện tại.** LAB đạt validation Macro-F1 0,3996 và test Macro-F1 0,3998 với Logistic Regression. Kết quả này được chọn bằng validation; không suy rộng sang mọi classifier.
4. **Không chọn Grayscale chỉ dựa trên EVR.** Grayscale có EVR PCA-50 cao nhất nhưng Macro-F1 thấp hơn đáng kể LAB.
5. **Dùng augmentation có kiểm soát.** Random Crop và Horizontal Flip có điểm validation cao hơn RGB baseline trong thử nghiệm; Vertical Flip, Gaussian Noise và Brightness/Contrast không cải thiện trong cấu hình này. Đối chứng duplicate-original giúp kiểm tra tác động tăng số dòng train.
6. **Xem PCA và edge maps là phân tích bổ trợ.** IncrementalPCA mô tả phương sai toàn train; silhouette âm cho thấy lớp chưa tách biệt tốt trong PCA. Edge Density khác nhau tổng thể giữa lớp, nhưng edge maps đơn lẻ có Macro-F1 thấp.

## 6. Hạn chế và khả năng tái lập

### 6.1. Hạn chế về dữ liệu và suy luận

- Adult Census Income phản ánh dữ liệu điều tra dân số Hoa Kỳ năm 1994; không đại diện cho mức thu nhập hiện tại, quốc gia khác hoặc quan hệ nhân quả. Kết quả mô hình chỉ mô tả khả năng dự đoán trong bộ dữ liệu này.
- Little’s MCAR p-value được tạo từ implementation EM tự cài và ordinal-coded category; xem là xấp xỉ khám phá. Bác bỏ MCAR không chứng minh MAR, và MNAR không thể được xác định chỉ từ dữ liệu quan sát.
- Benchmark imputation số dùng complete cases, tối đa 12.000 dòng, năm mask MCAR 10%; benchmark category chỉ kiểm tra Mode. Các kết quả không đại diện toàn bộ cơ chế thiếu thực tế.
- Outlier detection dùng mẫu 6.000 dòng; VIF dùng mẫu 3.000 dòng; Nested RFE dùng mẫu train phân tầng tối đa 2.000 dòng. Kết quả cần được đọc trong phạm vi các mẫu này.
- KS trước/sau loại ngoại lai so sánh các tập lồng nhau; p-value không phải kiểm định độc lập lý tưởng. Levene so sánh phương sai giữa hai nhóm nhãn, không đo trực tiếp hiệu năng phân loại.
- CIFAR-10 pHash chỉ tìm ứng viên trong phạm vi ngưỡng Hamming đã chọn; có thể có false positive và false negative. SHA-256 xác nhận pixel-identical, không xác nhận mọi trường hợp near-duplicate.
- Permutation test pHash kiểm tra enrichment cùng lớp có điều kiện trên tập cạnh pHash được phát hiện; nó không kiểm tra toàn bộ không gian cặp ảnh và độ phân giải p-value phụ thuộc 2.000 hoán vị.
- Các phân tích color-space PCA, normalization, augmentation visualization và Edge Density sử dụng mẫu có seed/cỡ mẫu giới hạn; cỡ mẫu được nêu trong từng mục. IncrementalPCA là ngoại lệ: fit trên toàn bộ 50.000 ảnh train với 1.024 thành phần.
- KS ảnh dùng 199 permutations và pixel trong cùng ảnh có phụ thuộc không gian; kết quả nên xem là mô tả thay đổi phân phối, không phải bằng chứng scaler nào tốt nhất.
- Ablation dùng Logistic Regression và một lần chia fit/validation có seed cố định; độ ổn định qua nhiều seed hoặc với các kiến trúc ảnh khác chưa được kiểm tra. Chỉ LAB được đánh giá trên test sau lựa chọn.

### 6.2. Môi trường chạy và tái lập

Mã nguồn pin các thư viện trong `requirements.txt` và ghi môi trường mục tiêu là Python 3.11 64-bit, CPU. Bộ dữ liệu được tải từ Hugging Face bằng `src/data_loading.py` và cache ngoài Git tại `data/raw/.hf_cache`; dữ liệu thô không được đưa vào repository. Jupyter Book cấu hình `execute_notebooks: off`, do đó build book sử dụng output đã lưu trong notebook thay vì chạy lại thí nghiệm nặng.

Tuy nhiên, một số warning nằm trong output Colab của lần chạy hiện tại có đường dẫn `/usr/local/lib/python3.13/dist-packages`. Điều này cho thấy ít nhất các cell phát ra warning đã chạy trong môi trường Python 3.13, khác với môi trường mục tiêu Python 3.11 được ghi trong `requirements.txt`. Notebook hiện chưa lưu bảng phiên bản đầy đủ của Python và mọi package tại thời điểm chạy. Vì vậy, các số liệu trong báo cáo phản ánh **output thực tế đã lưu từ lần chạy Colab được cung cấp**, nhưng chưa thể khẳng định rằng toàn bộ kết quả đã được tái lập chính xác trong môi trường Python 3.11 với mọi phiên bản package đã pin. Để tăng khả năng tái lập trước khi nộp, cần ghi `sys.version` và phiên bản các thư viện trọng yếu (NumPy, Pandas, SciPy, scikit-learn, OpenCV, datasets, statsmodels) trong notebook, sau đó xác nhận môi trường chạy khớp `requirements.txt` hoặc cập nhật tài liệu môi trường theo phiên bản thực tế.

README hướng dẫn chạy lần lượt bốn notebook, lưu output rồi build Jupyter Book. Vì cấu hình build không thực thi notebook, việc chạy sạch từ đầu đến cuối và giữ output trong repository là trách nhiệm của quy trình chuẩn bị bản nộp. Báo cáo này không khẳng định GitHub Pages đã deploy thành công; trạng thái build/deploy cần được xác nhận riêng qua `jupyter-book build book/` và GitHub Actions.

## 7. Kết luận

Đồ án đã xây dựng và đánh giá pipeline tiền xử lý cho Adult Census Income và CIFAR-10, bao phủ EDA, kiểm định thống kê, xử lý missing, phát hiện ngoại lai, scaling, encoding, feature selection, resampling, phân tích pixel, pHash, resize, không gian màu, normalization, augmentation, PCA, edge detection và ablation.

Ở dữ liệu bảng, các biến số đều không tuân theo phân phối chuẩn theo D’Agostino–Pearson; missingness tập trung ở `occupation` và `workclass`, và phép Little MCAR xấp xỉ bác bỏ MCAR nhưng cần thận trọng do dữ liệu phân loại ordinal-coded. MICE/IterativeImputer có Macro-NRMSE thấp nhất trong benchmark số nhưng chỉ nhỉnh hơn Mean một khoảng nhỏ. IQR gắn cờ nhiều điểm do đặc điểm zero-inflated; các phương pháp encoding tạo trade-off giữa số chiều, VIF và khả năng biểu diễn category. Gradient Boosting importance/Mutual Information có F1 CV cao trong các cấu hình lọc được thử. Với mất cân bằng lớp, Baseline được chọn trên validation; resampling cải thiện Recall nhưng không cải thiện Macro-F1 tổng thể trong thí nghiệm này.

Ở dữ liệu ảnh, CIFAR-10 cân bằng lớp và không có bản sao pixel-identical theo SHA-256. pHash phát hiện một số cặp ứng viên cùng lớp, trong đó permutation test cho thấy enrichment mạnh trong tập cạnh đã phát hiện; đây vẫn là bằng chứng có điều kiện và không xác nhận mọi cặp là duplicate. Grayscale có explained variance PCA-50 cao nhất, nhưng LAB là biểu diễn đạt Macro-F1 tốt nhất trong Ablation bằng Logistic Regression. IncrementalPCA cho thấy 659 thành phần cần thiết để giữ 99% phương sai toàn train; Edge Density khác biệt giữa lớp nhưng edge-map riêng lẻ có hiệu năng phân loại thấp. Kết quả test LAB gần như ổn định khi loại các ảnh test bị gắn cờ để phân tích độ nhạy.

Bài học chung là tiền xử lý cần được đánh giá theo mục tiêu downstream và đặc điểm dữ liệu, không dựa trên một metric riêng lẻ. Một phương pháp có thể giữ nhiều phương sai nhưng không giữ thông tin phân biệt lớp; một detector có thể gắn cờ nhiều điểm nhưng không chứng minh chúng là lỗi; và một resampling có thể tăng Recall nhưng giảm Precision và không cải thiện Macro-F1. Việc dùng validation để lựa chọn, giữ test độc lập, báo cáo rõ giới hạn mẫu và lưu output giúp các kết luận có cơ sở hơn và có thể được kiểm tra lại.

## 8. Tài liệu tham khảo

1. Little, R. J. A. (1988). *A Test of Missing Completely at Random for Multivariate Data with Missing Values*. Journal of the American Statistical Association, 83(404), 1198–1202. https://doi.org/10.1080/01621459.1988.10478722. {cite}`little1988mcar`
2. Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images*. University of Toronto Technical Report. [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html). {cite}`krizhevsky2009cifar`
3. Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004). *Image Quality Assessment: From Error Visibility to Structural Similarity*. IEEE Transactions on Image Processing, 13(4), 600–612. https://doi.org/10.1109/TIP.2003.819861. {cite}`wang2004ssim`
4. Barz, B., & Denzler, J. (2020). *Do We Train on Test Data? Purging CIFAR of Near-Duplicates*. Journal of Imaging, 6(6), 41. https://doi.org/10.3390/jimaging6060041. {cite}`barz2020train`
5. Adult Census Income dataset, bản phân phối trên Hugging Face: [scikit-learn/adult-census-income](https://huggingface.co/datasets/scikit-learn/adult-census-income).
6. CIFAR-10 dataset, bản phân phối trên Hugging Face: [uoft-cs/cifar10](https://huggingface.co/datasets/uoft-cs/cifar10).