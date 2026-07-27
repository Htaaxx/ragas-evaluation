# Phần 2 — Baselines, Dữ liệu & Metrics (chi tiết)

Khung trả lời: **Trả lời trực tiếp → Giải thích thêm → Ưu điểm → Nhược điểm → Vì sao chọn / Trung lập → Nếu hỏi sâu hơn**.

---

# D. Baselines & so sánh

### Q4.1 — Baselines nào? Vai trò?

**Trả lời trực tiếp:**  
No-filter (serve-all), zero-shot NLI, fine-tuned DeBERTa, LLM-as-judge; primary là RAGAS-feature sklearn.

**Giải thích thêm:** Mỗi baseline đại diện một cực: không lọc / local no-train / local trained / API semantic / features+sklearn.

**Ưu điểm:** Phủ trade-off cost–quality–locality.  
**Nhược điểm:** Chưa gồm mọi SOTA paper bên ngoài.  
**Cách nói trung lập:** Family nội bộ đủ để bàn thiết kế; không claim cover hết literature.  
**Nếu hỏi sâu hơn:** Ensemble trong code là exploratory thêm.

---

### Q4.2 — Bảng số frozen test?

**Trả lời trực tiếp:**  
n_test=1962 (train 6264 / val 1580). No-filter FPR=1.0; NLI P0.889 R0.739 F1 0.807 FPR0.093; DeBERTa P0.900 R0.749 F1 0.818 FPR0.084.

**Giải thích thêm:** Cùng `labeled_merged_test.csv`, base-ID split, seed 42. Threshold DeBERTa≈0.62; NLI≈0.22 — khác scale.

**Ưu điểm:** So được local methods công bằng trên frozen test.  
**Nhược điểm:** RAGAS primary không tự động nằm cùng protocol.  
**Cách nói trung lập:** Đây là bảng neural/API-local so sánh sạch nhất hiện có.  
**Nếu hỏi sâu hơn:** Rejection recall DeBERTa≈0.916; acceptance≈0.418.

---

### Q4.3 — LLM-judge numbers?

**Trả lời trực tiếp:**  
Avg 3 runs trên frozen test: Overall Acc≈0.854, P≈0.940, R≈0.757, F1≈0.839.

**Giải thích thêm:** MS MARCO P rất cao; ASQA khó hơn; WikiEval n=18. Model `gpt-4o-mini`, T=0, JSON label/confidence/reason.

**Ưu điểm:** Precision/F1 mạnh; có rationale.  
**Nhược điểm:** Cost/latency/vendor; soft reproducibility.  
**Cách nói trung lập:** Strong offline semantic baseline, không tự động = best production default.  
**Nếu hỏi sâu hơn:** Có thể dùng chỉ cho low-confidence band trong cascade.

---

### Q4.4 — Nói method nào tốt mà không bias?

**Trả lời trực tiếp:**  
So multi-criteria: F1/FPR/recall · $/latency · locality · explainability · data-hunger · protocol fairness.

**Giải thích thêm:**  
- Cần max P + có API budget → judge hấp dẫn.  
- Cần local/offline + FPR control → DeBERTa/NLI.  
- Đang dùng RAGAS + có labels → RAGAS-feature.  
- Cần ship nhanh không train → zero-shot NLI gần FT trong setup này.

**Ưu điểm cách nói này:** Trung thực với constraint.  
**Nhược điểm:** Không có “một số hạng nhất” dễ slide.  
**Cách nói trung lập:** Không crowning single winner.  
**Nếu hỏi sâu hơn:** Pareto frontier thay leaderboard một cột.

---

### Q4.5 — LLM-as-judge hoạt động thế nào?

**Trả lời trực tiếp:**  
Prompt yêu cầu đánh giá faithfulness chỉ dựa context; output JSON; retries; truncate context dài; class `LLMJudgeFilter`.

**Giải thích thêm:** System prompt nhấn reject unsupported/contradicted; chấp nhận paraphrase nhẹ; incomplete nhưng supported có thể accept.

**Ưu điểm:** Semantic sâu; explainable; không train.  
**Nhược điểm:** $/latency; prompt sensitivity; same-family bias nếu generator cùng nhà.  
**Vì sao có trong thesis:** Baseline trần chất lượng API.  
**Nếu hỏi sâu hơn:** Notebook 4; 3 prediction runs rồi summary.

---

### Q4.6 — Vì sao primary không phải LLM-judge dù F1 cao?

**Trả lời trực tiếp:**  
Research question gắn RAGAS-as-features + learned gate và comparative study; không phải “gọi GPT để chấm”. Judge là baseline mạnh.

**Giải thích thêm:** Primary nhấn operationalize evaluation signals và amortize/tái dùng stack RAGAS; judge tối ưu khác (zero-train semantic).

**Ưu điểm tách vai trò:** Tránh đồng nhất “best F1” với “contribution”.  
**Nhược điểm:** Người nghe dễ nhầm primary = accuracy cao nhất.  
**Cách nói trung lập:** Có thể thảo luận lại naming primary vs best-offline — trung thực.  
**Nếu hỏi sâu hơn:** Production có thể chọn judge hoặc cascade dù primary nghiên cứu là RAGAS-feature.

---

### Q4.7 — Fine-tuned DeBERTa setup?

**Trả lời trực tiếp:**  
`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`; premise=context, hypothesis=answer; max_length 512; fp16=false; differential LR 1e-5/5e-5; val threshold min-FPR @ R≥0.70 → thr≈0.62; test P0.90 R0.749 FPR0.084.

**Giải thích thêm:** Early stopping; overfit sanity gate; batch 1 + grad accum trên laptop GPU.

**Ưu điểm:** Local serve; FPR tốt dưới constraint; hơn zero-shot nhẹ.  
**Nhược điểm:** Train GPU; hyperparam nhạy; không dùng question; n_runs=1.  
**Vì sao là baseline mạnh:** Neural verifier đọc text, không collapse còn 3 scores.  
**Nếu hỏi sâu hơn:** Config `configs/filtering/deberta_filter.yaml`.

---

### Q4.8 — Zero-shot NLI gần fine-tune: ý nghĩa?

**Trả lời trực tiếp:**  
Gain FT có thật nhưng khiêm tốn (FPR 0.084 vs 0.093; F1 0.818 vs 0.807). Pretrained MNLI/FEVER/ANLI đã transfer khá tốt.

**Giải thích thêm:** Trong domain gần NLI, zero-shot có thể “good enough”; domain shift lớn thì FT expected gap to hơn — chưa chứng minh đầy đủ ở đây.

**Ưu điểm zero-shot:** Không train, ship nhanh.  
**Nhược điểm:** Ít adapt; threshold scale khác.  
**Cách nói trung lập:** Không overclaim “FT luôn cần thiết”.  
**Nếu hỏi sâu hơn:** Cost/benefit FT phụ thuộc labeled data và margin cần thiết.

---

### Q4.9 — No-filter có phải strawman?

**Trả lời trực tiếp:**  
Không — đó là default nhiều RAG demo: luôn trả lời.

**Giải thích thêm:** Neo trade-off: R=1 nhưng FPR=1; mọi filter “tốt” phải mua giảm FPR bằng cách hy sinh một phần recall.

**Ưu điểm baseline:** Thực tế và dễ hiểu.  
**Nhược điểm nếu hiểu sai:** Trông quá dễ thắng — cần nhấn nó là default chứ không phải weak toy.  
**Cách nói trung lập:** Reference point bắt buộc.  
**Nếu hỏi sâu hơn:** So với random filter cũng được nhưng no-filter gần product hơn.

---

### Q4.10 — Per-dataset DeBERTa?

**Trả lời trực tiếp:**  
ASQA (1737): P0.920 R0.728 F1 0.813; MS MARCO (207): P0.800 R0.923 F1 0.857; WikiEval (18): P0.727 R0.800 F1 0.762.

**Giải thích thêm:** Overall nghiêng ASQA. WikiEval quá nhỏ → không overclaim robust đa domain.

**Ưu điểm report per-dataset:** Thấy shift.  
**Nhược điểm:** Imbalance nguồn.  
**Cách nói trung lập:** Majority-driven risk được thừa nhận.  
**Nếu hỏi sâu hơn:** Resampling/reweight future work.

---

### Q4.11 — Ensemble filter?

**Trả lời trực tiếp:**  
`ensemble_filter.py` meta-learn trên DeBERTa conf + NLI + lexical features (HistGB). Exploratory — chỉ nhấn nếu có số đầy đủ trong luận văn.

**Giải thích thêm:** Ý tưởng complementary signals.

**Ưu điểm:** Có thể nâng trần.  
**Nhược điểm:** Phức tạp serve; rủi ro artifact lexical.  
**Cách nói trung lập:** Extension, not core claim.  
**Nếu hỏi sâu hơn:** Cần ablation bỏ lexical để kiểm shortcut.

---

### Q4.12 — Cost/latency qualitative?

**Trả lời trực tiếp:**  
RAGAS extract đắt lúc build features; judge đắt mỗi request; DeBERTa/NLI local rẻ hơn sau khi có model; sklearn classify rất rẻ.

**Giải thích thêm:** Chưa có bảng $/Q chuẩn hóa trong results chính — nói qualitative.

**Ưu điểm so qualitative:** Đủ để bàn thiết kế.  
**Nhược điểm:** Thiếu cost-normalized leaderboard.  
**Cách nói trung lập:** Future work đo latency p50/p95 và USD.  
**Nếu hỏi sâu hơn:** Cascade tối ưu expected cost.

---

### Q4.13 — Cascade?

**Trả lời trực tiếp:**  
Engineering hợp lý: local NLI/DeBERTa trước → judge chỉ khi low-confidence. Chưa phải bảng kết quả chính.

**Giải thích thêm:** Giảm average cost, giữ chất lượng vùng khó.

**Ưu điểm:** Thực dụng production.  
**Nhược điểm:** Cần tune confidence bands; evaluation phức tạp hơn.  
**Cách nói trung lập:** Đề xuất thiết kế, không claim đã win empirically.  
**Nếu hỏi sâu hơn:** Vẽ risk vs cost theo band.

---

### Q4.14 — Rejection recall?

**Trả lời trực tiếp:**  
`TN/(TN+FP)`: tỷ lệ hallucination bị bắt. DeBERTa≈0.916; NLI≈0.907.

**Giải thích thêm:** Bổ sung precision/recall phía accept class.

**Ưu điểm:** Nói trực tiếp “bắt được bao nhiêu hallu”.  
**Nhược điểm:** Không phản ánh false reject.  
**Vì sao report:** Khớp mục tiêu an toàn.  
**Nếu hỏi sâu hơn:** Đôi khi gọi specificity trên lớp bad.

---

### Q4.15 — Acceptance rate ~42%?

**Trả lời trực tiếp:**  
Ở operating point DeBERTa đã chọn, chỉ ~42% answers được serve — hệ conservative.

**Giải thích thêm:** Giảm hallu lọt đi kèm bỏ nhiều câu đúng (R≈0.75). Không free lunch.

**Ưu điểm nêu số này:** Trung thực về UX cost.  
**Nhược điểm nếu giấu:** Overclaim “FPR thấp” nghe như không đánh đổi.  
**Cách nói trung lập:** Luôn cặp FPR với acceptance/recall.  
**Nếu hỏi sâu hơn:** Domain khác chọn thr khác → acceptance đổi.

---

### Q4.16 — Protocol mismatch RAGAS vs frozen test?

**Trả lời trực tiếp:**  
DeBERTa/LLM dùng frozen base-ID test; RAGAS 3.2 dùng `train_test_split` trên feature rows — so cross-method phải qualify.

**Giải thích thêm:** Đây là điểm phương pháp quan trọng, không phải che giấu.

**Ưu điểm thừa nhận:** Tăng uy tín khoa học.  
**Nhược điểm hiện tại:** Khó crowning primary bằng F1 so với DeBERTa một cách tuyệt đối.  
**Cách nói trung lập:** “Một số bảng theo pipeline; apples-to-apples cần re-eval chung.”  
**Nếu hỏi sâu hơn:** Việc unify protocol là future work ưu tiên #1.

---

### Q4.17 — Checkpoint DeBERTa optimize metric nào?

**Trả lời trực tiếp:**  
Checkpoint theo ROC-AUC; threshold sau đó theo min-FPR @ recall≥0.70 trên val — hai bước khác nhau.

**Giải thích thêm:** AUC đo ranking; threshold mới là decision policy.

**Ưu điểm:** Tách representation quality vs operating point.  
**Nhược điểm:** AUC cao không đảm bảo FPR thấp ở mọi thr.  
**Vì sao chọn:** Phù hợp north-star.  
**Nếu hỏi sâu hơn:** Có thể checkpoint trực tiếp theo constrained FPR — phức tạp hơn.

---

### Q4.18 — Threshold 0.22 vs 0.62?

**Trả lời trực tiếp:**  
Khác head/score scale: zero-shot entailment prob vs fine-tuned 2-class probability. Threshold không portable.

**Giải thích thêm:** Vì vậy cấm copy 0.5 mặc định giữa models.

**Ưu điểm val-sweep:** Mỗi model một operating point.  
**Nhược điểm:** Khó so “raw confidence”.  
**Cách nói trung lập:** Chỉ so quyết định sau threshold/policy, không so raw score.  
**Nếu hỏi sâu hơn:** Calibration (temperature scaling) có thể kéo scale gần nhau hơn.

---

# E. Dữ liệu & nhãn

### Q5.1 — Datasets nào? Vì sao merge?

**Trả lời trực tiếp:**  
ASQA (majority, ambiguous/long-form), MS MARCO (short QA), WikiEval (nhỏ). Merge để giảm overfit một benchmark và quan sát shift.

**Giải thích thêm:** Đổi lại imbalance và annotation heterogeneity.

**Ưu điểm:** Đa phân bố hơn single dataset.  
**Nhược điểm:** Overall bị ASQA-driven; WikiEval yếu thống kê.  
**Vì sao chọn:** Thực dụng với dữ liệu có paired hallu.  
**Nếu hỏi sâu hơn:** Per-dataset reports là bắt buộc khi trình bày.

---

### Q5.2 — Schema?

**Trả lời trực tiếp:**  
`id, question, context, answer, label, dataset` với `label∈{0,1}` và cặp `*_hallu`.

**Giải thích thêm:** 1 = faithful/correct; 0 = hallucinated/unfaithful.

**Ưu điểm:** Đơn giản cho classification.  
**Nhược điểm:** Binary không mô tả partial hallu.  
**Vì sao chọn:** Khớp accept/reject.  
**Nếu hỏi sâu hơn:** Multi-label error types là mở rộng.

---

### Q5.3 — Synthetic hallucination?

**Trả lời trực tiếp:**  
Notebook 1 sinh paired negatives quy mô lớn để train supervised filters.

**Giải thích thêm:** Cho phép control và scale; nhưng có thể ≠ real model errors; rủi ro học artifacts của cách sinh hallu.

**Ưu điểm:** Đủ data, paired design đẹp cho split.  
**Nhược điểm:** Ecological validity; cần audit.  
**Cách nói trung lập:** Pragmatic starting point, không phải gold human labels toàn bộ.  
**Nếu hỏi sâu hơn:** Bổ sung errors từ real RAG baseline (notebook 2) và human review sample.

---

### Q5.4 — Base-ID split?

**Trả lời trực tiếp:**  
`asqa_123` và `asqa_123_hallu` luôn cùng split — chống leakage cặp đúng/sai cùng câu hỏi.

**Giải thích thêm:** `to_base_id` + `load_and_split` + frozen test CSV.

**Ưu điểm:** Điểm mạnh phương pháp rõ ràng.  
**Nhược điểm:** RAGAS sklearn path cần siết tương tự nếu chưa group-split.  
**Vì sao chọn:** Validity tối thiểu cho paired data.  
**Nếu hỏi sâu hơn:** Tests trong `tests/test_data_split.py`.

---

### Q5.5 — Frozen test để làm gì?

**Trả lời trực tiếp:**  
Cố định holdout cho LLM-judge và DeBERTa/NLI để so công bằng giữa lần chạy.

**Giải thích thêm:** `reuse_frozen_test: true` trong config experiments.

**Ưu điểm:** Giảm “mỗi lần một test set”.  
**Nhược điểm:** Nếu frozen bị contaminate quy trình chọn model nhiều vòng — vẫn cần kỷ luật.  
**Vì sao chọn:** Comparative fairness.  
**Nếu hỏi sâu hơn:** Nên dùng cho mọi method, kể cả RAGAS.

---

### Q5.6 — ~9800 rows đủ không?

**Trả lời trực tiếp:**  
Đủ cho sklearn và fine-tune base trong setup này; chưa chứng minh saturation; domain mới vẫn cần data.

**Giải thích thêm:** Learning curve sẽ trả lời “đủ” định lượng.

**Ưu điểm:** Quy mô respectable cho luận văn.  
**Nhược điểm:** Không đảm bảo mọi domain.  
**Cách nói trung lập:** Sufficient for reported experiments.  
**Nếu hỏi sâu hơn:** Subsample 1k/2k/5k/full.

---

### Q5.7 — Human annotation / IAA?

**Trả lời trực tiếp:**  
Không phải trụ đã report rộng trong repo results — limitation về độ tin cậy nhãn synthetic.

**Giải thích thêm:** Nên audit FP/FN samples; tính Cohen’s κ nếu có 2 annotator.

**Ưu điểm nếu bổ sung:** Tăng credibility mạnh.  
**Nhược điểm hiện tại:** Phải thừa nhận.  
**Cách nói trung lập:** Synthetic-first; human audit là bước củng cố.  
**Nếu hỏi sâu hơn:** 200-sample audit stratified theo dataset.

---

### Q5.8 — ASQA-heavy bias?

**Trả lời trực tiếp:**  
Có rủi ro majority signal. Overall metrics nghiêng ASQA.

**Giải thích thêm:** Per-dataset giúp soi; MS MARCO/WikiEval là check thô.

**Ưu điểm thừa nhận:** Tránh overgeneralize.  
**Nhược điểm:** Chưa rebalance.  
**Cách nói trung lập:** Report cả overall và per-dataset.  
**Nếu hỏi sâu hơn:** Macro-average theo dataset.

---

### Q5.9 — MS MARCO khác ASQA với filter?

**Trả lời trực tiếp:**  
MS MARCO short/factoid thường dễ hơn một phần (judge P cao; DeBERTa R cao). ASQA dài/mơ hồ khó hơn.

**Giải thích thêm:** Phân bố độ dài và ambiguity đổi độ khó faithfulness.

**Ưu điểm đa dataset:** Thấy heterogeneity.  
**Nhược điểm:** Khó một thr tối ưu mọi nơi.  
**Cách nói trung lập:** Global thr là simplification.  
**Nếu hỏi sâu hơn:** Per-dataset thresholds.

---

### Q5.10 — HotpotQA?

**Trả lời trực tiếp:**  
Repo/rules có thể có loader tiềm năng; corpus labeled chính documented là ASQA+MS MARCO+WikiEval trong `labeled_merged`. Trả lời theo data thực đã dùng.

**Giải thích thêm:** Đừng claim Hotpot nếu chưa train/eval trên đó.

**Ưu điểm nói đúng data:** Trung thực.  
**Nhược điểm:** Multi-hop chưa cover.  
**Cách nói trung lập:** Out of reported scope.  
**Nếu hỏi sâu hơn:** Multi-hop là future stress test.

---

### Q5.11 — Contamination với RAGAS API?

**Trả lời trực tiếp:**  
Khác leakage split. Parametric contamination của LLM judge/RAGAS là rủi ro chung LLM-eval; giảm bằng frozen protocol và đa method.

**Giải thích thêm:** Base-ID kiểm soát pair leakage; không xóa hết memorization của GPT.

**Ưu điểm đa baseline:** Neural local đối chứng.  
**Nhược điểm:** Không đo được contamination trực tiếp dễ dàng.  
**Cách nói trung lập:** Acknowledge soft risk.  
**Nếu hỏi sâu hơn:** Private domain docs giảm web-memorization confound.

---

### Q5.12 — Label noise?

**Trả lời trực tiếp:**  
Có thể có từ synthetic process và parse context. Không giả định labels hoàn hảo.

**Giải thích thêm:** Error analysis cần một phần nghi ngờ nhãn.

**Ưu điểm thừa nhận:** Tránh overfit conclusions.  
**Nhược điểm:** Ceiling performance không biết.  
**Cách nói trung lập:** Numbers are upper-bounded by label quality.  
**Nếu hỏi sâu hơn:** Manual relabel confusion-band samples.

---

### Q5.13 — 50/50 balance ảnh hưởng production?

**Trả lời trực tiếp:**  
Có — prior và cost FP/FN đổi operating point tối ưu. Cần re-tune trên data thật.

**Giải thích thêm:** Precision/FPR trên test cân bằng không dịch trực tiếp sang production hiếm lỗi.

**Ưu điểm experimental balance:** Dễ học hai lớp.  
**Nhược điểm:** Skewed real world.  
**Cách nói trung lập:** Recalibrate before deploy.  
**Nếu hỏi sâu hơn:** Importance-weighted eval / priorsweep.

---

### Q5.14 — Notebook 2 RAG baseline vai trò?

**Trả lời trực tiếp:**  
Sinh/quan sát normal RAG predictions — bối cảnh hệ trước filter; không thay labeled faithfulness corpus chính.

**Giải thích thêm:** Có thể là nguồn real errors tương lai.

**Ưu điểm:** Nối story retrieve-generate.  
**Nhược điểm:** Không phải train set chính của filter.  
**Cách nói trung lập:** Contextual, not core labeled data.  
**Nếu hỏi sâu hơn:** Lọc lỗi notebook 2 để bổ sung negatives thật.

---

# F. Metrics & decision policy

### Q6.1 — Confusion matrix convention?

**Trả lời trực tiếp:**  
TP=accept good, FP=accept bad (hallu lọt), FN=reject good, TN=reject bad.

**Giải thích thêm:** Class 1 = accept/faithful; class 0 = reject/hallucinated trong convention dự án.

**Ưu điểm:** Thống nhất code/metrics.  
**Nhược điểm:** Dễ nhầm nếu ai đó đảo nghĩa “positive”.  
**Cách nói trung lập:** Luôn định nghĩa positive class trước khi nói precision.  
**Nếu hỏi sâu hơn:** Viết bảng 2×2 khi thuyết trình.

---

### Q6.2 — Vì sao north-star min FPR s.t. recall≥0.70?

**Trả lời trực tiếp:**  
FP (serve hallucination) thường đắt hơn FN (abstain). 0.70 là sàn usability đã chọn — hyperparameter, không universal.

**Giải thích thêm:** Constrained optimization thay vì maximize F1 mù quáng khi FP/FN không ngang giá.

**Ưu điểm:** Khớp nhiều ứng dụng risk-aware.  
**Nhược điểm:** Medical có thể muốn FPR≪8%; chatbot có thể muốn recall cao hơn.  
**Vì sao chọn 0.70:** Operating point công bố; có full sweep để chọn lại.  
**Nếu hỏi sâu hơn:** Chỉ thr trên val, apply test (DeBERTa path).

---

### Q6.3 — Vì sao không threshold 0.5?

**Trả lời trực tiếp:**  
Vì calibration và cost asymmetry; 0.5 có thể phá constraint recall hoặc FPR. NLI/DeBERTa scales khác nhau.

**Giải thích thêm:** Val sweep `select_threshold_min_fpr` là đúng protocol hơn argmax 0.5.

**Ưu điểm:** Policy-driven.  
**Nhược điểm:** Phải giữ val set sạch.  
**Vì sao chọn:** README cũng cảnh báo không dùng 0.5 làm final rule cho DeBERTa.  
**Nếu hỏi sâu hơn:** Show sweep curve khi bị hỏi.

---

### Q6.4 — F1 có đủ không?

**Trả lời trực tiếp:**  
Không. Cần P, R, FPR, rejection recall, acceptance rate, per-dataset, ideally cost/latency.

**Giải thích thêm:** F1 coi FP/FN gần đối xứng — trái north-star.

**Ưu điểm F1:** Tóm tắt quen thuộc.  
**Nhược điểm:** Che trade-off an toàn.  
**Cách nói trung lập:** F1 phụ; FPR-constrained là chính cho neural path.  
**Nếu hỏi sâu hơn:** Bảng nhiều cột khi slide kết quả.

---

### Q6.5 — ROC-AUC khi nào?

**Trả lời trực tiếp:**  
Threshold-free ranking; chọn checkpoint. Quyết định serve vẫn cần threshold.

**Giải thích thêm:** DeBERTa overall AUC≈0.937 — ranking tốt không thay operating point.

**Ưu điểm:** Ổn định so models.  
**Nhược điểm:** Không mã hóa cost FP/FN.  
**Vì sao dùng:** Monitor train/val.  
**Nếu hỏi sâu hơn:** PR-AUC hữu ích khi imbalance production.

---

### Q6.6 — Precision cao có luôn tốt?

**Trả lời trực tiếp:**  
Không nếu acceptance/recall quá thấp — hệ “chỉ nói khi cực chắc” có thể vô dụng.

**Giải thích thêm:** Đọc kèm coverage.

**Ưu điểm precision:** Tin được câu đã accept.  
**Nhược điểm một mình:** Che over-reject.  
**Cách nói trung lập:** Pair với recall/acceptance.  
**Nếu hỏi sâu hơn:** DeBERTa P0.90 kèm accept≈42% là ví dụ trade-off.

---

### Q6.7 — Risk-coverage / selective prediction?

**Trả lời trực tiếp:**  
Filter ≈ classifier có abstain. Có thể vẽ accuracy vs coverage; thesis operationalize bằng FPR–recall constraint hơn full theory.

**Giải thích thêm:** Liên hệ học thuật selective classification.

**Ưu điểm liên hệ:** Nâng thảo luận.  
**Nhược điểm:** Chưa vẽ đủ risk-coverage trong results chính.  
**Cách nói trung lập:** Conceptual alignment + simpler constraint.  
**Nếu hỏi sâu hơn:** Future work plot coverage curves.

---

### Q6.8 — Expected cost `c_FP*FP + c_FN*FN`?

**Trả lời trực tiếp:**  
Có thể tối ưu trực tiếp; hiện dùng min FPR | R≥τ đơn giản hơn.

**Giải thích thêm:** Generalized cost-sensitive là extension tự nhiên khi có ước lượng chi phí.

**Ưu điểm constraint hiện tại:** Dễ giải thích.  
**Nhược điểm:** Không tối ưu mọi cấu hình chi phí.  
**Cách nói trung lập:** Proxy hợp lý, không phải utility tối thượng.  
**Nếu hỏi sâu hơn:** Sweep theo tỷ lệ c_FP/c_FN.

---

### Q6.9 — Weighted loss khi nào?

**Trả lời trực tiếp:**  
Config Step 11: chỉ khi threshold tuning chưa đủ giảm FPR. Default `use_weighted_loss: false`.

**Giải thích thêm:** Ưu tiên chỉnh decision threshold trước khi đụng loss.

**Ưu điểm thứ tự này:** Ít loạn optimization.  
**Nhược điểm weighted loss:** Có thể hại calibration/recall.  
**Vì sao default off:** Đủ dùng threshold policy trong runs chính.  
**Nếu hỏi sâu hơn:** `loss_weight_neg=2.0` nếu bật.

---

### Q6.10 — Early stopping monitor?

**Trả lời trực tiếp:**  
Validation metrics (ROC-AUC), patience 3 — tránh overfit và tiết kiệm compute.

**Giải thích thêm:** num_epochs max 10 nhưng thường dừng sớm hơn.

**Ưu điểm:** Thực dụng laptop runs.  
**Nhược điểm:** Metric monitor ≠ north-star FPR trực tiếp.  
**Cách nói trung lập:** Good enough practical choice.  
**Nếu hỏi sâu hơn:** Có thể early stop theo val constrained-FPR — engineering nặng hơn.

---

### Q6.11 — Calibration?

**Trả lời trực tiếp:**  
Không phải trụ đã report (ECE/reliability). Confidence dùng thresholding; calibration analysis là future improvement.

**Giải thích thêm:** Threshold khác nhau giữa models cho thấy scale chưa chuẩn hóa.

**Ưu điểm thừa nhận:** Tránh overclaim “confidence = probability thật”.  
**Nhược điểm:** Khó dùng raw conf xuyên hệ.  
**Cách nói trung lập:** Discrimination có; calibration chưa chứng minh.  
**Nếu hỏi sâu hơn:** Temperature scaling trên val.

---

### Q6.12 — Traditional NLP metrics đứng đâu?

**Trả lời trực tiếp:**  
Secondary: so chất lượng answer set trước/sau filter (ROUGE/BERTScore/…). Primary claim vẫn classification faithfulness filtering.

**Giải thích thêm:** `TraditionalEvaluator.compare_filtered_answer_quality`.

**Ưu điểm:** Thấy filter có nâng corpus metrics không.  
**Nhược điểm:** Không thay human/faithfulness labels.  
**Cách nói trung lập:** Complementary evidence.  
**Nếu hỏi sâu hơn:** Delta metrics trên accepted subset.

---

### Q6.13 — Citation precision/recall?

**Trả lời trực tiếp:**  
Proxies lexical overlap answer↔context trong evaluator — hỗ trợ analysis, không thay NLI/RAGAS.

**Giải thích thêm:** Dễ fail với paraphrase trung thực.

**Ưu điểm:** Rẻ, interpretable.  
**Nhược điểm:** Surface-form bias.  
**Cách nói trung lập:** Diagnostic only.  
**Nếu hỏi sâu hơn:** Không dùng làm primary filter features.

---

### Q6.14 — Vì sao report rejection_rate?

**Trả lời trực tiếp:**  
Cho thấy hệ “khó tính” thế nào — % bị chặn liên quan UX load và coverage.

**Giải thích thêm:** DeBERTa rejection_rate≈0.58 đi kèm acceptance≈0.42.

**Ưu điểm:** Minh bạch trade-off.  
**Nhược điểm:** Cao chưa chắc tốt (có thể over-reject).  
**Cách nói trung lập:** Đọc cùng FPR và recall.  
**Nếu hỏi sâu hơn:** Monitor rejection_rate theo segment query khi deploy.
