# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (trọng số COCO). Dùng cùng weight cho baseline và mọi vòng. Cấu hình mặc định của notebook: 50 epoch, ảnh 640, `freeze=23`.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh, 104 box: `car` 84, `truck` 6, `pedestrian` 14. Có 2 ảnh không có vật đạt tiêu chí (`d19_139`, `d19_267`). Bộ test lấy từ 3 đoạn ghi R04, R05, R06, mỗi đoạn 10 ảnh. Test được chốt ở commit `de4def3` (SHA-256 `5218a553b08b19ec9d909dd32d134ca584cb9c62b9cc501aa36224174b0d0b62`) trước mọi lần train. Tất cả `metrics.json` đều ghi đúng SHA này.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng `al.py init --seed 42` và giữ nguyên danh sách. Công cụ chia đều theo đoạn ghi và loại hai ảnh cùng đoạn cách nhau dưới 3 giây. Kết quả là 20 ảnh từ 7 đoạn ghi của pool: R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh, R10 2 ảnh. Lý do: vòng 0 chưa có model để chọn ảnh, nên ưu tiên phủ đều bối cảnh (đoạn ghi, thời điểm) để model đầu tiên không học lệch về một con đường. Sau khi gán, 20 ảnh này có `car` 41, `truck` 4, `pedestrian` 5. Lấy mẫu ngẫu nhiên không bảo đảm đủ ví dụ cho lớp hiếm.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có)
  - Xe đỗ sát nhau trong một dãy: nếu còn tách được từng xe và cao ≥ 16 px thì gán mỗi xe một box, chấp nhận box chồng nhau (`d19_280`, `d19_168`).
  - Xe con có thùng hoặc thân kín cao hơn cabin thì gán `truck`, kể cả khi model gợi ý `car`. Ở `d19_133` (vòng 2), tôi đổi box `car` gợi ý thành `truck` và kéo box lên ôm hết phần thùng.
  - Xe bị cắt ở mép trái ảnh: box dừng đúng mép ảnh. Ở `d19_060` (vòng 1), tôi kéo box gợi ý ra tới `x = 0` thay vì giữ box nhỏ model đề xuất.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.681 | 0.806 | 0.760 | 0.782 | 0.849 | 0.505 | 0.689 |
| round0 | 20 | 0.605 | 0.847 | 0.798 | 0.822 | 0.895 | 0.315 | 0.606 |
| round1 | 35 | 0.611 | 0.847 | 0.798 | 0.822 | 0.895 | 0.240 | 0.698 |
| round2 | 50 | 0.587 | 0.794 | 0.817 | 0.806 | 0.878 | 0.238 | 0.644 |
| round3 | 65 | 0.598 | 0.779 | 0.779 | 0.779 | 0.883 | 0.198 | 0.712 |

Số box train cộng dồn theo lớp (từ `labels/roundN.xml`):

| Sau vòng | car | truck | pedestrian |
|---|---:|---:|---:|
| round0 | 41 | 4 | 5 |
| round1 | 104 | 5 | 9 |
| round2 | 146 | 8 | 9 |
| round3 | 177 | 9 | 11 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 64 / 2 / 0 / 2 / 10 | `d19_060` (điểm 0,968): model đặt một box `car` và một box `truck` gần trùng nhau trên cùng vùng xe, kèm một xe bị cắt ở mép trái. Đây là kiểu phân vân giữa hai lớp trên cùng một vật. `d19_167` (0,954): 5 xe nhỏ đỗ chồng nhau ở xa, cao 16–34 px, sát ngưỡng kích thước nên độ tin cậy quanh 0,5. Tôi giữ nguyên cả 5 box. |
| round2 | 15 / 15 | 42 / 1 / 0 / 2 / 4 | `d19_129` (0,735): dãy 7 xe đỗ sát nhau. Box nhỏ nằm giữa hai xe (`242,148–264,169`) là box thừa, tôi đã xóa. `d19_133` (0,728): xe thân kín thùng cao bị model gán `car` với box chỉ ôm phần dưới. Tôi đổi thành `truck` và kéo box lên. Ranh giới `car`/`truck` là nguồn phân vân chính. |
| round3 | 15 / 15 | 31 / 0 / 0 / 3 / 1 | `d19_143` (0,507): bốn xe chồng nhau ở mép phải, model bỏ sót một xe nhỏ ở trái (`34,137–67,155`), tôi thêm vào. `d19_092`, `d19_110` (0,500): model không phát hiện box nào nên nhận điểm mặc định 0,5. Ở `d19_092` thực tế có một xe nhỏ cao 16 px, tôi thêm box. |

Độ bất định cao nhất của ảnh được chọn giảm dần qua các vòng: 0,968 → 0,735 → 0,507. Số box phải xóa cũng giảm: 10 → 4 → 1. Model tự tin hơn trên pool, và pre-label ngày càng gần nhãn cuối cùng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) mAP50 sau train thấp hơn baseline ở mọi vòng: 0,681 so với 0,587–0,611. Mức giảm đến gần như hoàn toàn từ `truck`. `car` tăng ổn định: AP50 từ 0,849 lên 0,878–0,895, số `car` bị bỏ sót từ 16 xuống 8–10 trên 84. `pedestrian` dao động (0,606 → 0,698 → 0,644 → 0,712) và chỉ vượt baseline ở round1 và round3. `truck` giảm liên tục: 0,505 → 0,315 → 0,240 → 0,238 → 0,198. Precision tổng tăng ở round0–round1 (0,806 → 0,847) rồi giảm ở round3 (0,779), vì `car` báo nhầm tăng từ 7 lên 17.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? `car` cải thiện nhiều nhất (+0,046 AP50 ở round0–round1) vì chiếm khoảng 90% box train (177/197 sau round3). Baseline hay gán nhầm xe con thành `truck` (`d19_184`, `d19_220`, `d19_049`, `d19_280`). Sau khi train, các xe này được nhận đúng là `car`. `truck` kém nhất vì chỉ có 9 box train sau 4 vòng. Với `freeze=23`, chỉ đầu phát hiện được train lại, nên 9 ví dụ không đủ để giữ ranh giới `car`/`truck` mà COCO đã học. Kết quả là model lệch về `car`: xe tải lớn ở `d19_037` và `d19_070` bị nhận là `car`. Bộ test cũng chỉ có 6 `truck`, nên một box đúng hay sai làm AP50 thay đổi khoảng 0,1–0,2. Kết luận về lớp này kém chắc chắn nhất.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi) Lấy từ `results/round3/test_predictions.csv` (độ tin cậy ≥ 0,25).
  - *Bỏ sót* (FN `car` = 10, `truck` = 4, `pedestrian` = 9): `d19_084`, người đi bộ đứng sát camera ở mép phải (`364,124–480,296`, cao 172 px). Model dự đoán `car` với độ tin cậy 0,90 ở đúng vị trí đó, nên người này vừa bị bỏ sót vừa sinh một FP `car`. Giả thuyết: train set chỉ có 11 `pedestrian`, toàn người nhỏ ở xa. Một người rất lớn, bị cắt ở mép ảnh, có hình dạng khác hẳn những gì model đã thấy. Ví dụ bỏ sót khác: các xe đúng 16 px (`d19_035`, `d19_068`) bị sót ở cả baseline lẫn round3, vì vật sát ngưỡng kích thước rất khó phát hiện.
  - *Nhận nhầm* (FP `car` = 17, `truck` = 5, `pedestrian` = 1): `d19_024`, một xe con (`113,121–167,169`) bị dự đoán là `truck` với độ tin cậy 0,96. Baseline cũng nhầm xe này nhưng chỉ ở 0,50, tức sau train model *tự tin hơn* vào một nhầm lẫn. Giả thuyết: đây là xe SUV/van cao. Với rất ít ví dụ `truck` trong train, ranh giới giữa van/SUV và `truck` không được học lại. `d19_253` có cùng kiểu lỗi (`truck` 0,94 trên một `car`). Ngược lại, `d19_168` bị gán `truck` → `car` ở cả baseline và round3.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Vòng 0 trải đều 7 đoạn ghi, 2–3 ảnh mỗi đoạn. Ảnh model chọn tập trung hơn: round1 có 4 ảnh R07 và 4 ảnh R01, round3 có 5 ảnh R08. Đó là những ảnh đông xe, nhiều xe nhỏ đỗ chồng nhau ở xa, hoặc có xe nằm giữa `car` và `truck`. Ảnh model chọn cho tôi nhiều box `car` khó (xe nhỏ, bị che), nhưng không tìm thêm được `truck` hay `pedestrian`: round2 có 0 `pedestrian`, round3 chỉ có 1 `truck`. Chọn theo độ bất định giúp lớp đã chiếm đa số, chứ không tự cân bằng lớp hiếm.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Bộ test chỉ đến từ R04–R06, còn ảnh train đến từ các đoạn ghi khác. Vì vậy kết quả đo khả năng tổng quát sang đoạn đường mới, và có thể không đại diện cho mọi bối cảnh. Ảnh trong một đoạn ghi rất giống nhau, nên 30 ảnh thực chất chỉ là khoảng 3 bối cảnh. Với 6 `truck` và 14 `pedestrian`, một vài box đổi trạng thái đúng/sai làm AP50 lớp đó dao động hơn 0,1. Vì vậy chênh lệch mAP50 giữa round0, round1 và round3 (0,587–0,611) nằm trong mức nhiễu, không đủ để kết luận vòng nào tốt hơn. Chỉ hai xu hướng đủ rõ: `car` tăng so với baseline, và `truck` giảm.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Tôi dừng sau round3, vòng tùy chọn cuối cùng, và dùng `results/round3/model.pt` làm `models/final.pt`. Lý do dừng: các vòng sau cho thấy chọn theo độ bất định chỉ mang về thêm `car`, còn mAP50 không cải thiện. Nếu có thêm hai giờ, tôi sẽ: (1) chủ động tìm và gán thêm ảnh có `truck` và `pedestrian` trong pool (lấy mẫu theo lớp hiếm, kết hợp độ bất định với dự đoán lớp hiếm); (2) thử cấu hình ít đóng băng hơn hoặc nhiều epoch hơn như một thí nghiệm riêng, đánh giá bằng validation tách từ pool chứ không bằng bộ test; (3) mở rộng bộ test với thêm đoạn ghi và nhiều `truck` hơn trước khi so sánh, để chênh lệch giữa các vòng có ý nghĩa thống kê.
