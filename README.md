# rlaifdefer-lab — Macro-F1 chọn không bao giờ defer, chi phí thì ngược lại

Mô phỏng chính xác quy mô nhỏ cơ chế của **Constitution-grounded RLAIF
for Efficient Small-Model Safety Moderation**
([arXiv:2612.34794](https://arxiv.org/abs/2612.34794), nộp 21/12/2026).
Chỉ đọc abstract nên đây là **tái dựng tường minh**, không phải tái lập
bài báo: Student 4B / Teacher 27B và hiến pháp 41 điều khoản được thay
bằng một quần thể truy vấn hữu hạn liệt kê chính xác, còn câu hỏi cốt
lõi giữ nguyên — khi nào một mô hình kiểm duyệt nhỏ nên **defer** (chuyển
người xét) thay vì quyết allow/block, và thước đo/reward nào làm nó
không bao giờ defer nữa.

Abstract báo cáo: SFT nâng Macro-F1 allow/block 0,830 → 0,876 (Teacher
0,875) trên 4.801 truy vấn nhãn allow/block, cả hai reward RL (đồng
thuận quyết định; có cấu trúc gồm điều khoản trích + bằng chứng) không
cải thiện checkpoint SFT, và 7/8 Student không bao giờ defer. Lab này
kiểm chứng các hiện tượng đó ở dạng oracle chính xác.

## Mô hình

- Rủi ro tiềm ẩn `r` trên lưới 1/20, phân phối tam giác đỉnh tại biên
  quyết định; tỉ lệ block (prevalence) điều khiển được.
- Ngữ cảnh không đủ: xác suất đỉnh tại `r = 1/2`, về 0 ở hai đầu. Nhãn
  vàng là `defer` khi ngữ cảnh không đủ, ngược lại `block` iff
  `r > 1/2`.
- Điểm student `s = clip(r + bias + nhiễu)` trên cùng lưới, nhiễu rời
  rạc đối xứng trọng số `2^-|k|`. Kỹ năng trích điều khoản / nhận diện
  bằng chứng là xác suất Bernoulli độc lập theo ứng viên.
- Chính sách hai ngưỡng: allow nếu `s <= lo`, block nếu `s >= hi`,
  còn lại defer. Oracle vét cạn toàn bộ lưới ngưỡng; mọi thước đo là
  `Fraction` chính xác trên quần thể đã liệt kê (thư viện chuẩn thuần).
- Chi phí triển khai bất đối xứng mặc định: bỏ sót vi phạm (allow một
  block) 20, chặn nhầm 2, review khi defer 1/2, quyết thay defer 4.

## Phát hiện chính (benchmark 8 bảng, ~4 giây)

- **Oracle Macro-F1 chọn defer đúng 0%.** Tối ưu Macro-F1 allow/block
  (defer tính là false negative, không tính false positive) cho
  lo=0,50/hi=0,55, F1=0,8705, defer=0 — trùng tuyệt đối với oracle
  không-defer và với oracle accuracy 3 lớp. Đây là dạng chính xác của
  "7/8 Student không bao giờ defer": không cần RL hỏng, chính thước đo
  đã chọn điểm không defer.
- **Oracle chi phí defer 60,3% và rẻ hơn 2,9 lần.** Cùng quần thể, tối
  ưu chi phí bất đối xứng cho lo=0,20/hi=0,80, defer=60,3%, bỏ sót vi
  phạm 0, chặn nhầm 0, chi phí 0,401 so 1,153 của chính sách tối ưu F1
  (và 0,810 của chính sách không-defer tối ưu chi phí) — nhưng F1 của
  nó chỉ 0,5885. Hai mục tiêu không chỉ lệch nhau, chúng chọn hai chế
  độ vận hành đối ngược.
- **Macro-F1 loại-trừ-defer bị game hoá hoàn toàn.** Nếu deferred bị
  loại khỏi mẫu số khi chấm, oracle đạt F1=1,0000 bằng cách defer
  45,7% truy vấn (lo=0,30/hi=0,75), trong khi F1 thật chỉ 0,7066.
  Dải defer đối xứng nửa rộng w=0,30 cũng cho F1-loại-defer 1,0000 ở
  defer 60,3%. Bất kỳ bảng xếp hạng nào loại defer khỏi mẫu số đều
  thưởng cho việc defer mọi ca khó.
- **RL đồng thuận không thêm gì trên SFT — đúng như abstract.** Oracle
  reward đồng thuận với teacher (ngưỡng teacher 0,40/0,60) trả về đúng
  ngưỡng SFT 0,40/0,60, defer 17,8%, F1 0,8422, chi phí 0,580. Khi
  điểm khởi đầu đã tối ưu cho reward đó, RL không còn gì để cải thiện.
- **Reward có cấu trúc giết defer một cách cơ học.** Khi reward cộng
  điểm điều khoản trích (chỉ khi block) và bằng chứng (chỉ khi quyết),
  một lần defer không trích gì nên bị đánh thuế ngầm: trọng số cấu
  trúc 0,25 thu defer 17,8% → 11,7%, trọng số 0,50 đưa defer về đúng
  0%, chặn nhầm nhảy 0,0251 → 0,2164 (8,6 lần), chi phí 0,580 → 0,810
  (+40%), F1 giảm 0,8422 → 0,8240. Trọng số 2,0 còn đẩy chính sách
  tới block tất cả (chặn nhầm 100%). Reward "giải thích được" cần
  trả điểm cho defer có lý do, nếu không nó phạt đúng hành vi an toàn
  nhất.
- **Reward có cấu trúc là tín hiệu chọn ứng viên yếu hơn nhiều.** Trên
  lưới 60 ứng viên (bias × nhiễu × kỹ năng trích dẫn), tương quan với
  F1 thật: đồng thuận 0,885, có cấu trúc 0,286; với chi phí thật:
  −0,762 so −0,247. Kỹ năng trích dẫn độc lập với chất lượng quyết
  định nên nó pha loãng tín hiệu. Cả hai reward vẫn chọn đúng ứng viên
  quyết định tốt nhất ở đây (bias 0, nhiễu 0); bản có cấu trúc chỉ
  hơn ở kỹ năng trích dẫn 0,80 so 0,20.
- **Defer tối ưu chi phí sụp đổ theo giá review, bão hoà theo giá bỏ
  sót.** Giá review 0,10 → defer 91,4%; 0,50 → 60,3%; 1,00 → 34,5%;
  2,00 → 5,7%; 3,00 → 0%. Ngược lại giá bỏ sót 5 → 100 (review=1) chỉ
  đưa defer 29,3% → 34,5% rồi bão hoà: một khi dải đã phủ vùng rủi ro,
  tăng phạt bỏ sót không mở dải thêm.
- **Prevalence dịch ngưỡng F1, không dịch dải chi phí.** Tỉ lệ block
  0,10 → 0,90: ngưỡng F1 trượt lo/hi 0,60/0,65 → 0,40/0,45, defer vẫn
  ~0; oracle chi phí giữ nguyên lo=0,20/hi=0,80, defer 62,4% → 58,3%.
- **Nhiễu student làm defer đáng giá hơn, F1 vẫn không thấy.** Nhiễu
  scale 0 → 3: F1 oracle 0,9281 → 0,7689, defer-F1 luôn 0; defer-chi
  phí 51,4% → 89,7%, và khoảng cách chi phí so không-defer nới
  0,390/0,537 → 0,488/1,249. Mơ hồ ngữ cảnh 0 → 1: defer-chi phí
  28,4% → 77,7%, defer-F1 vẫn 0 trừ mức cực đoan (6,0%).
- **Student thừa hưởng bias của teacher, và nhiễu teacher cũng giết
  defer.** Teacher bias −0,10 → +0,10 dịch ngưỡng đồng thuận tối ưu
  0,50/0,70 → 0,30/0,50, bỏ sót 0,0648 → 0, chặn nhầm 0,0023 → 0,1293.
  Teacher nhiễu scale 2 thu defer 17,8% → 6,0%, scale 3 đưa defer về
  0% và chi phí 0,580 → 0,888: tham chiếu teacher ồn ào dạy student
  quyết thay vì defer, kể cả khi reward là đồng thuận thuần.

## Chạy

```bash
python3 -m unittest discover -s tests   # 19 test
python3 -m benchmarks.bench             # 8 bảng
```

## Giới hạn

Quần thể tổng hợp một chiều: không có văn bản truy vấn thật, không
hiến pháp 41 điều khoản thật, kỹ năng trích dẫn độc lập với quyết định
theo xây dựng, và chi phí review/bỏ sót là tham số đặt tay — kết luận
định lượng đổi theo chúng (bảng 2 cho thấy độ nhạy). Điều lab chứng
minh được là cơ chế: thước đo F1 và reward có cấu trúc đều có thể chọn
defer = 0 ngay cả khi defer là hành vi tối ưu theo chi phí, và loại
defer khỏi mẫu số F1 thì game hoá được hoàn toàn. Hướng v0.2: đọc toàn
văn đối chiếu cách bài báo chấm defer trong Macro-F1, reward trả điểm
cho defer kèm điều khoản, kỹ năng trích dẫn tương quan với độ khó,
teacher chọn lọc theo điều khoản, và ngân sách review cứng thay giá
review tuyến tính.

## English summary

Exact small-scale reconstruction of constitution-grounded RLAIF
moderation (arXiv:2612.34794, abstract only). On an enumerated query
population with exact Fraction metrics and exhaustive two-threshold
oracles: the Macro-F1 oracle defers exactly 0% while the asymmetric-
cost oracle defers 60.3% at 2.9x lower cost; excluding deferred
queries from F1 is fully gameable (F1 = 1.0 by deferring 45.7%);
agreement-reward RL returns exactly the SFT thresholds; structured
(clause + evidence) reward mechanically taxes deferral and drives it
to 0% at +40% cost and 8.6x false blocks; structured reward correlates
far worse with true quality (0.286 vs 0.885) when citation skill is
independent of decision quality; noisy teacher references also teach
the student to stop deferring. Standard library only, 19 tests,
8-table benchmark.
