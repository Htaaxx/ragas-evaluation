# Phần 4 — Thảo luận sâu, Flashcards chi tiết, Coaching & Scenarios

Khung mỗi câu: **Trả lời trực tiếp → Giải thích thêm → Ưu điểm → Nhược điểm → Trung lập / Vì sao chọn → Nếu hỏi sâu hơn**.

---

# D. Deep discussion (trung lập)

### D1 — Đóng góp nếu RAGAS đã có sẵn?

**Trả lời trực tiếp:**  
Đóng góp là operationalize metrics thành serving filter + comparative study + FPR-constrained policy + hệ tái lập — không invent metric.

**Giải thích thêm:** RAGAS đo; chúng tôi biến điểm thành quyết định accept/reject và đối chiếu local/API verifiers.

**Ưu điểm positioning:** Rõ, khiêm tốn.  
**Nhược điểm nếu nói “cải tiến RAGAS algorithm”:** Overclaim.  
**Trung lập:** Build-on, not reinvent.  
**Sâu hơn:** Nhấn decision policy và baselines.

---

### D2 — Judge F1 cao hơn — primary justification?

**Trả lời trực tiếp:**  
Primary gắn research question (RAGAS→learned gate) và multi-criteria; F1 là một trục. Judge có thể thắng offline accuracy.

**Giải thích thêm:** Có thể thảo luận lại naming “primary” vs “best accuracy” một cách trung thực.

**Ưu điểm tách contribution/accuracy.**  
**Nhược điểm dễ hiểu nhầm.**  
**Trung lập:** Không đồng nhất hai khái niệm.  
**Sâu hơn:** Cascade có thể dùng judge dù primary nghiên cứu khác.

---

### D3 — FPR 8.4% chấp nhận được?

**Trả lời trực tiếp:**  
Phụ thuộc domain và cost. Chat có thể ổn; y tế/pháp lý có thể không. Operating point chỉnh được.

**Giải thích thêm:** Sweep cho phép chọn FPR thấp hơn nếu chấp nhận recall thấp hơn.

**Ưu điểm linh hoạt.**  
**Nhược điểm một số không universal.**  
**Trung lập:** Risk preference, not absolute.  
**Sâu hơn:** Human-in-loop khi FPR target cực thấp.

---

### D4 — Hy sinh ~25% recall có đáng?

**Trả lời trực tiếp:**  
Đáng hay không là preference product/xã hội. Thesis làm trade-off **explicit** thay vì serve-all giấu rủi ro.

**Giải thích thêm:** Abstain + recovery thường ít hại hơn fluent falsehood trong nhiều setting.

**Ưu điểm minh bạch.**  
**Nhược điểm UX coverage.**  
**Trung lập:** Không tuyên bố đáng cho mọi app.  
**Sâu hơn:** Đổi τ recall constraint theo app.

---

### D5 — Synthetic labels tăng/giảm tin cậy?

**Trả lời trực tiếp:**  
Tăng quy mô/control; giảm ecological validity. Kết luận đi kèm caveat.

**Giải thích thêm:** Paired IDs đẹp cho split; artifacts generator hallu là rủi ro.

**Ưu/nhược hai mặt đều thật.**  
**Trung lập:** Pragmatic, not gold.  
**Sâu hơn:** Audit + real errors.

---

### D6 — Vì sao không e2e RL / trainable RAG?

**Trả lời trực tiếp:**  
Khác research question; khó attribute; vượt scope. Filter module đo verification độc lập.

**Giải thích thêm:** E2E mạnh nhưng đắt và kém isolate.

**Ưu điểm scope.**  
**Nhược điểm có thể suboptimal hệ.**  
**Trung lập:** Complementary research lines.  
**Sâu hơn:** Future joint training.

---

### D7 — Overall ASQA-driven?

**Trả lời trực tiếp:**  
Có khả năng — ASQA chiếm đa số test. Per-dataset bắt buộc.

**Giải thích thêm:** Macro-average/reweight là cải tiến.

**Ưu điểm thừa nhận.**  
**Nhược điểm overall đơn độc.**  
**Trung lập:** Report both.  
**Sâu hơn:** Leave-one-dataset-out.

---

### D8 — 3 features đủ expressive?

**Trả lời trực tiếp:**  
Đủ để GB đạt F1~0.89 trong protocol RAGAS — cho thấy information content cao; vẫn có ceiling nếu scores miss contradictions tinh.

**Giải thích thêm:** Neural text encoder bổ sung, không phủ định.

**Ưu điểm simplicity head.**  
**Nhược điểm raw-text blind.**  
**Trung lập:** Complementary to DeBERTa.  
**Sâu hơn:** Ablation faithfulness-only.

---

### D9 — Không đưa question vào DeBERTa?

**Trả lời trực tiếp:**  
Mất direct relevancy-to-question; có thể grounded nhưng lạc đề.

**Giải thích thêm:** RAGAS/judge có Q — đây là gap so sánh.

**Ưu điểm NLI cổ điển.**  
**Nhược điểm multi-aspect quality.**  
**Trung lập:** Limitation rõ.  
**Sâu hơn:** Triple encode.

---

### D10 — Reproduce bit-exact?

**Trả lời trực tiếp:**  
Neural/local gần hơn; API soft. Config+seed+model ids là mức hợp lý.

**Giải thích thêm:** Vendor drift có thể đổi RAGAS/judge.

**Ưu điểm repo đầy đủ.**  
**Nhược điểm API.**  
**Trung lập:** Practical reproducibility.  
**Sâu hơn:** Pin dates/snapshots.

---

### D11 — Chỉ engineering thesis?

**Trả lời trực tiếp:**  
Có phần engineering lớn; phần khoa học thực nghiệm là hypotheses về verification strategies + đo lường. Hai phần hợp lệ cho applied thesis nếu claims đúng genre.

**Giải thích thêm:** Không giả vờ theory mới.

**Ưu điểm trung thực.**  
**Nhược điểm nếu hội đồng muốn theory.**  
**Trung lập:** Experimental systems.  
**Sâu hơn:** Nhấn protocol + comparative evidence.

---

### D12 — Retrieval sai nhưng answer “đúng đời”?

**Trả lời trực tiếp:**  
Theo faithfulness-to-context có thể reject dù factually correct externally — đúng metric đã chọn, căng với absolute factuality.

**Giải thích thêm:** Đây là tension quan trọng cần nói rõ định nghĩa.

**Ưu điểm nhất quán metric.**  
**Nhược điểm user có thể bối rối.**  
**Trung lập:** Define success criterion upfront.  
**Sâu hơn:** Hybrid factuality layers.

---

### D13 — Faithful nhưng outdated/harmful?

**Trả lời trực tiếp:**  
Filter không cover. Cần freshness/safety layers khác.

**Giải thích thêm:** Groundedness ≠ safe/up-to-date.

**Ưu điểm tách concern.**  
**Nhược điểm một gate không đủ product.**  
**Trung lập:** Stack filters.  
**Sâu hơn:** Policy docs + moderation.

---

### D14 — Partial hallucinations?

**Trả lời trực tiếp:**  
Khó: score trung bình có thể che 1 câu sai trong đoạn đúng. Claim-level verification chi tiết hơn nhưng đắt.

**Giải thích thêm:** Binary label cũng thô với partial errors.

**Ưu điểm hiện tại đơn giản.**  
**Nhược điểm miss tinh vi.**  
**Trung lập:** Known hard case.  
**Sâu hơn:** Span-level labels.

---

### D15 — Paraphrase trung thực bị reject oan?

**Trả lời trực tiếp:**  
NLI/LLM thường chấp nhận paraphrase nếu entail; lexical-only dễ FN. Vì vậy neural/RAGAS hơn n-gram.

**Giải thích thêm:** Vẫn có FN khi truncate/paraphrase mạnh.

**Ưu điểm chọn semantic methods.**  
**Nhược điểm chưa zero FN.  
**Trung lập:** Error analysis theo paraphrase distance.  
**Sâu hơn:** Manual review FN band.

---

### D16 — Ambiguous ASQA?

**Trả lời trực tiếp:**  
Generator có thể trả một interpretation; label/filter có thể lệch. ASQA stress-test hữu ích nhưng annotation phức tạp hơn factoid.

**Giải thích thêm:** Giải thích một phần khó khăn ASQA metrics.

**Ưu điểm dataset khó.**  
**Nhược điểm ambiguity confound.  
**Trung lập:** Interpret ASQA results carefully.  
**Sâu hơn:** Multi-answer acceptance policies.

---

### D17 — BERTScore-only filter?

**Trả lời trực tiếp:**  
Rẻ hơn một số path nhưng correlate trung bình với faithfulness; dễ surface form. Dùng hỗ trợ, không thay.

**Giải thích thêm:** Có trong traditional evaluator.

**Ưu điểm tốc độ.**  
**Nhược điểm chất lượng verify.  
**Trung lập:** Diagnostic proxy.  
**Sâu hơn:** Correlation study vs labels.

---

### D18 — Temperature=0 hết randomness?

**Trả lời trực tiếp:**  
Giảm nhiều, không tuyệt đối (API side). `N_TIMES` vẫn hữu ích.

**Giải thích thêm:** Soft reproducibility.

**Ưu điểm T=0.**  
**Nhược điểm vẫn variance.**  
**Trung lập:** Controlled but not bit-exact.  
**Sâu hơn:** Report run variance.

---

### D19 — Filter học artifacts độ dài?

**Trả lời trực tiếp:**  
Rủi ro mọi classifier. Cần error analysis theo length/overlap; ensemble lexical càng phải kiểm shortcut.

**Giải thích thêm:** Paired hallu nếu khác length systematic sẽ leak.

**Ưu điểm cảnh giác.**  
**Nhược điểm nếu không audit.**  
**Trung lập:** Check spurious cues.  
**Sâu hơn:** Length-matched negatives.

---

### D20 — Ethical abstention hàng loạt?

**Trả lời trực tiếp:**  
Abstention lệch nhóm query có thể hại fairness/usability. Cần monitor acceptance per segment.

**Giải thích thêm:** Conservative thr tăng inequity nếu một nhóm bị reject nhiều.

**Ưu điểm nêu ethics.**  
**Nhược điểm chưa đo trong thesis.**  
**Trung lập:** Ops responsibility.  
**Sâu hơn:** Fairness metrics by query type.

---

# F. Flashcards — trả lời đủ khung (không one-liner)

### F1 — Pipeline một dòng?

**Trả lời trực tiếp:** `retrieve → generate → filter → accept/reject`.  
**Giải thích:** Post-generation gate.  
**Ưu:** Dễ nhớ/vẽ.  
**Nhược:** Che chi tiết inputs từng method.  
**Trung lập:** Skeleton only.  
**Sâu hơn:** Thêm UX fallback sau reject.

### F2 — Primary method?

**Trả lời trực tiếp:** RAGAS features → sklearn accept/reject classifier.  
**Giải thích:** Notebooks 3.1–3.2.  
**Ưu:** Gắn evaluation stack.  
**Nhược:** Extract đắt; protocol riêng.  
**Trung lập:** Primary ≠ luôn best F1 mọi bảng.  
**Sâu hơn:** Best head ≈ Gradient Boosting.

### F3 — Ba RAGAS features?

**Trả lời trực tiếp:** `faithfulness`, `answer_relevancy`, `context_relevancy`.  
**Giải thích:** Black-box, không cần gold.  
**Ưu:** Đa tín hiệu.  
**Nhược:** Bỏ correctness có gold.  
**Trung lập:** Serve-consistent set.  
**Sâu hơn:** Vì sao cần relevancy ngoài faithfulness.

### F4 — North-star?

**Trả lời trực tiếp:** Minimize FPR s.t. recall ≥ 0.70.  
**Giải thích:** FP đắt hơn FN trong nhiều app.  
**Ưu:** Cost-aware.  
**Nhược:** 0.70 là hyperparameter.  
**Trung lập:** Operating point công bố.  
**Sâu hơn:** Val sweep rồi apply test.

### F5 — DeBERTa P/R/FPR?

**Trả lời trực tiếp:** P≈0.900, R≈0.749, FPR≈0.084 (frozen test).  
**Giải thích:** thr≈0.62; F1≈0.818; Acc≈0.832.  
**Ưu:** FPR thấp rõ vs no-filter.  
**Nhược:** Acceptance≈42%; n_runs=1.  
**Trung lập:** Point estimate.  
**Sâu hơn:** Rejection recall≈0.916.

### F6 — NLI zero-shot F1?

**Trả lời trực tiếp:** ≈0.807 (P0.889 R0.739 FPR0.093).  
**Giải thích:** Cùng backbone family, không FT.  
**Ưu:** Không train.  
**Nhược:** Hơi kém FT.  
**Trung lập:** Strong cheap baseline.  
**Sâu hơn:** thr≈0.22.

### F7 — LLM-judge Overall F1?

**Trả lời trực tiếp:** ≈0.839 (P≈0.940 R≈0.757 Acc≈0.854).  
**Giải thích:** Avg 3 runs, gpt-4o-mini.  
**Ưu:** P/F1 cao; có reason.  
**Nhược:** Cost/API.  
**Trung lập:** Best semantic offline trong family API.  
**Sâu hơn:** Không tự động primary research.

### F8 — Best sklearn F1?

**Trả lời trực tiếp:** GB ≈0.890 (P0.932 R0.852 Acc0.894 AUC0.954).  
**Giải thích:** `average_results.csv`.  
**Ưu:** Mạnh trong RAGAS protocol.  
**Nhược:** Khác frozen protocol neural.  
**Trung lập:** Cite with protocol.  
**Sâu hơn:** XGBoost sát sau.

### F9 — n_test frozen?

**Trả lời trực tiếp:** 1962 (train 6264 / val 1580).  
**Giải thích:** base-ID, seed 42.  
**Ưu:** Holdout cố định.  
**Nhược:** ASQA-heavy.  
**Trung lập:** One split.  
**Sâu hơn:** File `labeled_merged_test.csv`.

### F10 — Premise / hypothesis?

**Trả lời trực tiếp:** Premise=context, hypothesis=answer.  
**Giải thích:** NLI framing faithfulness.  
**Ưu:** Tận dụng MNLI.  
**Nhược:** Không có question.  
**Trung lập:** Core neural input.  
**Sâu hơn:** Role markers `Premise:` / `Hypothesis:`.

### F11 — Vì sao không gold metrics lúc serve?

**Trả lời trực tiếp:** Production không có gold; dùng sẽ train/serve skew.  
**Giải thích:** Bỏ correctness/similarity.  
**Ưu:** Deployable.  
**Nhược:** Mất tín hiệu offline mạnh.  
**Trung lập:** Black-box constraint.  
**Sâu hơn:** Vẫn dùng gold để *đánh giá* filter.

### F12 — `*_hallu`?

**Trả lời trực tiếp:** Paired hallucinated negative cùng base question.  
**Giải thích:** Synthetic từ notebook 1.  
**Ưu:** Control + scale.  
**Nhược:** ≠ real errors.  
**Trung lập:** Labeling strategy.  
**Sâu hơn:** Phải cùng split với bản đúng.

### F13 — Base-ID split chống gì?

**Trả lời trực tiếp:** Pair leakage correct/hallu sang train vs test.  
**Giải thích:** `to_base_id`.  
**Ưu:** Validity.  
**Nhược:** Cần áp mọi method.  
**Trung lập:** Non-negotiable for paired data.  
**Sâu hơn:** Tests trong repo.

### F14 — fp16?

**Trả lời trực tiếp:** Tắt với DeBERTa-v3 (unstable/NaN lịch sử).  
**Giải thích:** Config `fp16: false`.  
**Ưu:** Stability.  
**Nhược:** Chậm hơn.  
**Trung lập:** Engineering necessity.  
**Sâu hơn:** Có thể thử bf16 có kiểm soát.

### F15 — thr DeBERTa vs NLI?

**Trả lời trực tiếp:** ≈0.62 vs ≈0.22.  
**Giải thích:** Khác score scale; không portable.  
**Ưu:** Mỗi model một policy.  
**Nhược:** Khó so raw conf.  
**Trung lập:** So quyết định sau thr.  
**Sâu hơn:** Calibration future.

### F16 — Acceptance rate DeBERTa?

**Trả lời trực tiếp:** ≈41.8%.  
**Giải thích:** Conservative operating point.  
**Ưu:** Minh bạch coverage.  
**Nhược:** UX bỏ nhiều câu.  
**Trung lập:** Pair với FPR.  
**Sâu hơn:** Đổi thr đổi acceptance.

### F17 — WikiEval n_test?

**Trả lời trực tiếp:** 18 — không overclaim.  
**Giải thích:** Nhiễu cao.  
**Ưu:** Có thêm domain thô.  
**Nhược:** Không đủ thống kê.  
**Trung lập:** Ignore for strong claims.  
**Sâu hơn:** Cần thêm samples.

### F18 — N_TIMES?

**Trả lời trực tiếp:** 3 lần extract RAGAS rồi aggregate.  
**Giải thích:** Giảm variance LLM metrics.  
**Ưu:** Ổn định hơn 1 run.  
**Nhược:** ×3 cost.  
**Trung lập:** Cost/stability trade-off.  
**Sâu hơn:** Report std.

### F19 — Embedding model?

**Trả lời trực tiếp:** `text-embedding-3-small` (cùng `gpt-4o-mini` cho RAGAS).  
**Giải thích:** README 3.1.  
**Ưu:** Documented stack.  
**Nhược:** Vendor.  
**Trung lập:** Pin versions.  
**Sâu hơn:** Đổi embedding phải re-extract.

### F20 — Judge model?

**Trả lời trực tiếp:** `gpt-4o-mini`, temperature=0.  
**Giải thích:** Notebook 4.  
**Ưu:** Rẻ hơn gpt-4, vẫn mạnh.  
**Nhược:** Có thể kém gpt-4 full.  
**Trung lập:** Default documented.  
**Sâu hơn:** Ablation judge model size.

### F21 — Rejection recall DeBERTa?

**Trả lời trực tiếp:** ≈0.916.  
**Giải thích:** TN/(TN+FP).  
**Ưu:** Bắt ~92% hallu.  
**Nhược:** Không nói FN.  
**Trung lập:** Safety-oriented metric.  
**Sâu hơn:** So NLI ≈0.907.

### F22 — No-filter FPR?

**Trả lời trực tiếp:** 1.0 (mọi hallu lọt).  
**Giải thích:** Serve-all default.  
**Ưu:** Reference rõ.  
**Nhược:** Trông yếu nếu hiểu là strawman — thực ra là default.  
**Trung lập:** Production baseline.  
**Sâu hơn:** P≈0.50 trên data cân bằng.

### F23 — Val/test thresholding?

**Trả lời trực tiếp:** Chọn thr trên val; apply test.  
**Giải thích:** Tránh leakage operating point.  
**Ưu:** Đúng protocol.  
**Nhược:** Val nhỏ → thr variance.  
**Trung lập:** Standard ML.  
**Sâu hơn:** `threshold_selection.json`.

### F24 — Core folder?

**Trả lời trực tiếp:** `src/filtering/`.  
**Giải thích:** Theo project rules.  
**Ưu:** Modular.  
**Nhược:** Người mới cần map class.  
**Trung lập:** Code organization claim.  
**Sâu hơn:** Liệt kê ragas_*/learned_filter/nli/llm_judge.

### F25 — Reward filter / gold ROUGE?

**Trả lời trực tiếp:** Exploratory; không core vì cần gold lúc logic reward.  
**Giải thích:** Vi phạm black-box serve.  
**Ưu:** Có thể offline analysis.  
**Nhược:** Không deploy như core.  
**Trung lập:** Legacy/extra path.  
**Sâu hơn:** Khác learned faithfulness filter.

### F26 — Differential LR để làm gì?

**Trả lời trực tiếp:** Head học đủ; backbone ổn định (tránh ln2 / collapse).  
**Giải thích:** 1e-5 vs 5e-5 + eps khác nhóm.  
**Ưu:** Train được.  
**Nhược:** Nhạy config.  
**Trung lập:** Engineering reproducibility.  
**Sâu hơn:** Xem yaml comments.

### F27 — Collision 384?

**Trả lời trực tiếp:** ~47.5% pairs identical sau tokenize.  
**Giải thích:** Lý do lên 512 + giữ answer.  
**Ưu:** Diagnostic mạnh.  
**Nhược:** 512 chưa hết rủi ro.  
**Trung lập:** Data-aware preprocessing.  
**Sâu hơn:** Log collision mỗi preprocess.

### F28 — English-only?

**Trả lời trực tiếp:** Chưa chứng minh đa ngữ/VI.  
**Giải thích:** Models/data English.  
**Ưu:** Scope rõ.  
**Nhược điểm địa phương hóa.**  
**Trung lập:** Future VI pilot.  
**Sâu hơn:** Cần labels mới.

### F29 — Cascade ý tưởng?

**Trả lời trực tiếp:** Local first; API judge trên uncertainty band.  
**Giải thích:** Giảm expected cost.  
**Ưu:** Production sense.  
**Nhược:** Chưa bảng chính.  
**Trung lập:** Design proposal.  
**Sâu hơn:** Tune bands trên val.

### F30 — Một limitation nhớ nhất?

**Trả lời trực tiếp:** Synthetic labels + retrieval assumption + protocol mismatch (chọn nhấn 1–2 khi nói).  
**Giải thích:** Ba điểm phương pháp lớn.  
**Ưu:** Thể hiện maturity.  
**Nhược:** Không liệt kê máy móc 15 điểm.  
**Trung lập:** Pick deepest.  
**Sâu hơn:** Kèm mitigation.

### F31 — ROC-AUC DeBERTa overall?

**Trả lời trực tiếp:** ≈0.937.  
**Giải thích:** Ranking tốt; khác thr decision.  
**Ưu:** Checkpoint metric.  
**Nhược:** Không = FPR thấp tự động.  
**Trung lập:** Threshold-free quality.  
**Sâu hơn:** Per-dataset AUC ASQA≈0.949.

### F32 — MS MARCO DeBERTa recall?

**Trả lời trực tiếp:** ≈0.923 (P≈0.800).  
**Giải thích:** Dễ accept hơn; precision thấp hơn ASQA.  
**Ưu:** Thấy shift.  
**Nhược:** n=207 vừa.  
**Trung lập:** Heterogeneity.  
**Sâu hơn:** Global thr suboptimal?

### F33 — ASQA DeBERTa precision?

**Trả lời trực tiếp:** ≈0.920 (R≈0.728 F1≈0.813).  
**Giải thích:** Majority set; khó hơn về recall.  
**Ưu:** P cao.  
**Nhược:** Bỏ nhiều câu đúng.  
**Trung lập:** ASQA drives overall.  
**Sâu hơn:** Ambiguity effects.

### F34 — LR sklearn F1?

**Trả lời trực tiếp:** ≈0.829 — baseline tuyến tính.  
**Giải thích:** Thấp hơn GB ~0.89.  
**Ưu:** Interpretable coefficients.  
**Nhược:** Kém non-linear.  
**Trung lập:** Useful reference.  
**Sâu hơn:** Chứng tỏ cần interactions.

### F35 — Early stopping patience?

**Trả lời trực tiếp:** 3 (max epochs 10).  
**Giải thích:** Monitor val AUC.  
**Ưu:** Chống overfit.  
**Nhược:** Metric ≠ FPR constraint.  
**Trung lập:** Practical.  
**Sâu hơn:** Best checkpoint save.

### F36 — Seed?

**Trả lời trực tiếp:** 42 (configs/splits).  
**Giải thích:** Reproducibility.  
**Ưu:** Fixed.  
**Nhược:** Một seed.  
**Trung lập:** Documented.  
**Sâu hơn:** Multi-seed future.

### F37 — FilterDecision fields?

**Trả lời trực tiếp:** `accept`, `confidence`, `reasoning`.  
**Giải thích:** Interface thống nhất.  
**Ưu:** Logging/audit.  
**Nhược:** reasoning giàu nghèo tùy method.  
**Trung lập:** Structured output.  
**Sâu hơn:** Reason codes.

### F38 — Hotpot trong merged chính?

**Trả lời trực tiếp:** Không phải nguồn documented chính của `labeled_merged`.  
**Giải thích:** ASQA+MS MARCO+WikiEval.  
**Ưu:** Nói đúng data.  
**Nhược:** Multi-hop chưa cover.  
**Trung lập:** Out of reported scope.  
**Sâu hơn:** Future multi-hop.

### F39 — Vì sao merge datasets?

**Trả lời trực tiếp:** Đa phân bố; giảm overfit một benchmark; quan sát shift.  
**Giải thích:** Đổi lại imbalance.  
**Ưu:** Heterogeneity.  
**Nhược:** ASQA-heavy.  
**Trung lập:** Trade-off rõ.  
**Sâu hơn:** Per-dataset always.

### F40 — Khi nào zero-shot thay FT?

**Trả lời trực tiếp:** Ít labels / gần NLI domain / cần ship nhanh; chấp nhận FPR hơi cao hơn.  
**Giải thích:** Gap nhỏ trong setup này.  
**Ưu:** Rẻ.  
**Nhược:** Ít adapt.  
**Trung lập:** Constraint-dependent.  
**Sâu hơn:** Domain shift lớn → FT đáng hơn.

---

# C. Coaching với giáo sư hỗ trợ

### C1 — Giải thích cho người không chuyên 1 phút?

**Trả lời trực tiếp:**  
Hệ lấy tài liệu, sinh câu trả lời, rồi một “cổng kiểm” xem câu đó có bám tài liệu không; không chắc thì không trả lời thay vì bịa.

**Giải thích thêm:** Tránh jargon lúc đầu; sau mới nói FPR/recall.  
**Ưu:** Dễ đồng cảm.  
**Nhược:** Đơn giản hóa.  
**Trung lập:** Hook rồi mới technical.  
**Sâu hơn:** Một ví dụ hallu cụ thể.

### C2 — Điểm muốn giáo sư nhắc?

**Trả lời trực tiếp:**  
Protocol fairness khi so methods; synthetic label caveat; operating point FPR–recall.

**Giải thích thêm:** Ba điểm hay bị hỏi hoặc dễ nói hụt.  
**Ưu:** Chủ động.  
**Nhược:** Không nhờ sửa hộ nội dung khoa học cốt lõi.  
**Trung lập:** Coaching targets.  
**Sâu hơn:** Chốt câu trả lời 30 giây cho mỗi điểm.

### C3 — Câu dễ overclaim?

**Trả lời trực tiếp:**  
“Tốt nhất”; “giải quyết hallucination”; “WikiEval chứng minh robust”; “RAGAS chắc hơn DeBERTa” khi lệch protocol.

**Giải thích thêm:** Thay bằng “competitive trong setup…”.  
**Ưu:** Tránh mất điểm uy tín.  
**Nhược:** Nghe kém “bán” — đó là tốt.  
**Trung lập:** Precision in language.  
**Sâu hơn:** Danh sách cụm từ cấm.

### C4 — Điểm mạnh phương pháp nên nhấn?

**Trả lời trực tiếp:**  
Base-ID freeze; multi-baseline; explicit cost-sensitive operating point; modular filter.

**Giải thích thêm:** Đây là chỗ “làm đúng” rõ.  
**Ưu:** Phòng thủ chắc.  
**Nhược:** Đừng chỉ kể điểm mạnh.  
**Trung lập:** Strengths + limits.  
**Sâu hơn:** Demo split diagram.

### C5 — Hỏi ngoài scope?

**Trả lời trực tiếp:**  
Nhận scope; map future work; không improvise số.

**Giải thích thêm:** Ví dụ e2e RL, VI production, medical guarantee.  
**Ưu:** Trưởng thành.  
**Nhược:** Nếu nói cứng “không biết” không map — yếu.  
**Trung lập:** Boundary + bridge.  
**Sâu hơn:** 1 câu bridge sẵn.

### C6 — Demo live nên show gì?

**Trả lời trực tiếp:**  
1 accept tốt, 1 reject hallu, confusion/summary, ý nghĩa threshold — không chỉ leaderboard.

**Giải thích thêm:** Story > bảng.  
**Ưu:** Dễ nhớ.  
**Nhược:** Cherry-pick nếu không nói đây là ví dụ.  
**Trung lập:** Illustrative + aggregate.  
**Sâu hơn:** Chuẩn bị case biên.

### C7 — Bảng mang vào buổi?

**Trả lời trực tiếp:**  
Frozen comparison + GB RAGAS (có caveat) + 5 limitations.

**Giải thích thêm:** Một trang cheat-sheet.  
**Ưu:** Không tra laptop.  
**Nhược:** Quá nhiều số gây rối.  
**Trung lập:** Minimal numbers set.  
**Sâu hơn:** In 1 trang A4.

### C8 — Chia phần trả lời thành viên?

**Trả lời trực tiếp:**  
RAGAS vs DeBERTa vs data/metrics — nhưng cả nhóm thuộc số tổng hợp.

**Giải thích thêm:** Tránh “để bạn ấy trả”.  
**Ưu:** Chuyên sâu.  
**Nhược:** Silo kiến thức.  
**Trung lập:** Primary owner + backup.  
**Sâu hơn:** Cross-quiz nhau.

### C9 — Công thức FPR?

**Trả lời trực tiếp:**  
FP/(FP+TN) trên lớp hallucination (actual bad).

**Giải thích thêm:** Nói kèm ví dụ số DeBERTa.  
**Ưu:** Cơ bản phải thuộc.  
**Nhược:** Nhầm với 1−precision.  
**Trung lập:** Define classes first.  
**Sâu hơn:** Liên hệ rejection recall = 1−FPR ở binary này.

### C10 — Recall đang tính trên class nào?

**Trả lời trực tiếp:**  
Recall của class accept/good = TP/(TP+FN).

**Giải thích thêm:** Khác rejection recall.  
**Ưu:** Tránh nhầm thuật ngữ.  
**Nhược:** Nhiều “recall” trong bài.  
**Trung lập:** Always name the class.  
**Sâu hơn:** Constraint recall≥0.70 là recall good-class.

---

# S. Scenarios (mỗi lượt trả lời đủ ý)

## Scenario 1 — Đóng góp

**Q1:** Đóng góp mới là gì?  
**A1 (trực tiếp):** Học bộ lọc serve-time từ RAGAS black-box features; so với judge và NLI/DeBERTa; policy giảm FPR có sàn recall; hệ tái lập được.  
**A1 (thêm):** Không invent metric; operationalize + compare.  
**Ưu/nhược claims:** Khiêm tốn vs ít “novelty thuật toán”.  
**Trung lập:** Experimental systems contribution.  
**Sâu:** Nếu hỏi novelty ML — thừa nhận không phải optimizer mới.

**Q2:** Có mới về thuật toán ML không?  
**A2:** Không claim thuật toán tối ưu mới; đóng góp ở framing, hệ thực nghiệm, phân tích trade-off.  
**Thêm:** Differential LR là engineering reproducibility, không phải theoretical contribution chính.  
**Trung lập:** Genre applied thesis.

**Q3:** Người khác làm lại được không?  
**A3:** Được — đó là điểm mạnh reproducibility (configs, seeds, guides). Giá trị nằm ở evidence và thiết kế đo lường.  
**Thêm:** API soft-repro; neural dễ offline hơn.

## Scenario 2 — Số liệu

**Q1:** Method nào FPR thấp?  
**A1:** Trên frozen test, DeBERTa ≈8.4%, tốt hơn no-filter (100%) và hơi tốt hơn NLI (~9.3%).  
**Thêm:** Acceptance≈42%, R≈0.75 — nêu trade-off.  
**Trung lập:** Không nói “tốt nhất mọi mặt”.

**Q2:** Sao không nói RAGAS FPR?  
**A2:** Bảng primary RAGAS đang nhấn P/R/F1/AUC theo protocol notebook; để so FPR apples-to-apples cần cùng test/policy — điểm đang làm rõ.  
**Thêm:** Không trộn số lệch protocol.  
**Trung lập:** Methodological honesty.

**Q3:** Judge sao không mặc định production?  
**A3:** F1/P cao nhưng cost/latency/reproducibility/locality khác; phụ thuộc constraint.  
**Thêm:** Cascade là cách hòa giải.  
**Trung lập:** Multi-criteria.

## Scenario 3 — Giới hạn

**Q1:** Giới hạn lớn nhất?  
**A1:** Synthetic labels + giả định retrieval + chưa thống nhất hết protocol so sánh.  
**Thêm:** Chọn 3, giải thích mỗi cái 1 câu ảnh hưởng claim.  
**Trung lập:** Maturity > hoàn hảo giả.

**Q2:** Vậy kết luận còn đứng không?  
**A2:** Đứng trong scope đã khai báo; ngoại suy production cần real errors + retrieval noise tests.  
**Thêm:** Internal validity ≠ external.  
**Trung lập:** Scoped conclusions.

**Q3:** Sửa gì trước bảo vệ cuối?  
**A3:** (Chọn thật của nhóm) ví dụ: đánh giá chung frozen test; audit nhãn; multi-seed.  
**Thêm:** Không hứa việc không kịp.  
**Trung lập:** Prioritized future work.

---

# Cheat-sheet số (mang đi)

| Method | Protocol | P | R | F1 | FPR | Notes |
|--------|----------|---|---|----|-----|-------|
| No-filter | frozen | 0.50 | 1.00 | 0.67 | 1.00 | default |
| NLI zs | frozen | 0.889 | 0.739 | 0.807 | 0.093 | thr≈0.22 |
| DeBERTa | frozen | 0.900 | 0.749 | 0.818 | 0.084 | thr≈0.62 |
| LLM-judge | frozen | ~0.940 | ~0.757 | ~0.839 | — | avg 3 runs |
| RAGAS GB | notebook split | 0.932 | 0.852 | 0.890 | — | caveat protocol |
