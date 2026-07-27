# Phần 3 — DeBERTa/NLI, Validity, Related work, Deploy, Limitations, Future work

Khung: **Trả lời trực tiếp → Giải thích thêm → Ưu điểm → Nhược điểm → Vì sao chọn / Trung lập → Nếu hỏi sâu hơn**.

---

# G. Neural verifier (DeBERTa / NLI)

### Q7.1 — Vì sao NLI framing?

**Trả lời trực tiếp:**  
Faithfulness ≈ quan hệ entailment: context (premise) nên hỗ trợ answer (hypothesis). Tận dụng checkpoint MNLI.

**Giải thích thêm:** Không đồng nhất hoàn toàn với classic NLI (style, completeness, question alignment).

**Ưu điểm:** Inductive bias đúng hướng; tái dùng pretrain.  
**Nhược điểm:** Thiếu question relevance trực tiếp.  
**Vì sao chọn:** Strong public NLI models + paired (C,A).  
**Nếu hỏi sâu hơn:** Triple input (Q,C,A) là mở rộng tự nhiên.

---

### Q7.2 — Vì sao `DeBERTa-v3-base-mnli-fever-anli`?

**Trả lời trực tiếp:**  
Checkpoint NLI mạnh, đa nguồn (MNLI/FEVER/ANLI); base cân bằng accuracy/compute cho laptop.

**Giải thích thêm:** Alternatives: small nhanh hơn; large nặng hơn — chưa ablation đầy đủ trong báo cáo chính.

**Ưu điểm:** Transfer tốt (thấy ở zero-shot đã khá).  
**Nhược điểm:** English-centric; nhạy numerical (fp16).  
**Vì sao chọn:** Thực dụng + chất lượng.  
**Nếu hỏi sâu hơn:** So small/base nếu có thêm thời gian GPU.

---

### Q7.3 — 3-class MNLI → 2-class head?

**Trả lời trực tiếp:**  
Load backbone, reinit classifier head 2 lớp (faithful/hallu); backbone giữ representation.

**Giải thích thêm:** Head mới dễ undertrain nếu LR chung quá nhỏ → loss ~ ln 2.

**Ưu điểm:** Tận dụng features MNLI.  
**Nhược điểm:** Cần differential LR/eps cẩn thận.  
**Vì sao chọn:** Binary decision khớp accept/reject.  
**Nếu hỏi sâu hơn:** Có thể map entailment vs (neutral∪contradiction) zero-shot thay vì reinit — đó là NLI baseline.

---

### Q7.4 — Truncation collision ở 384?

**Trả lời trực tiếp:**  
~47.5% cặp correct/hallu trở nên identical sau tokenize ở 384 → mất signal discriminative (thường entity/detail cuối).

**Giải thích thêm:** Vì vậy chọn max_length 512 + chiến lược truncate ưu tiên giữ answer.

**Ưu điểm diagnostic:** Bắt bug dữ liệu/tokenization sớm.  
**Nhược điểm còn lại:** 512 vẫn cắt long context.  
**Vì sao chọn 512:** Giảm collision rõ so với 384.  
**Nếu hỏi sâu hơn:** Hierarchical encoding / evidence selection.

---

### Q7.5 — Truncation strategy?

**Trả lời trực tiếp:**  
Thiết kế: cắt context trước, không cắt mất discriminative answer span (`only_first`-style rationale trong config comments).

**Giải thích thêm:** Answer chứa khác biệt hallu; cắt answer trước sẽ phá học.

**Ưu điểm:** Giữ label signal.  
**Nhược điểm:** Mất evidence dài ở context.  
**Vì sao chọn:** Khớp paired hallu design.  
**Nếu hỏi sâu hơn:** Log collision rate mỗi lần preprocess.

---

### Q7.6 — Vì sao `fp16: false`?

**Trả lời trực tiếp:**  
DeBERTa-v3 từng NaN/unstable với fp16 trong runs trước; ưu tiên stability.

**Giải thích thêm:** Config ghi rõ NEVER set true cho setup này.

**Ưu điểm:** Train ra được checkpoint dùng được.  
**Nhược điểm:** Chậm hơn / tốn VRAM hơn fp16.  
**Vì sao chọn:** Reproducible > tốc độ.  
**Nếu hỏi sâu hơn:** bf16 trên GPU mới có thể thử lại có kiểm soát.

---

### Q7.7 — Differential LR / Adam eps?

**Trả lời trực tiếp:**  
Backbone LR 1e-5 + eps lớn (SGD-like) giữ MNLI features; head LR 5e-5 + eps nhỏ hơn để học nhanh từ scratch.

**Giải thích thêm:** Shared small LR → head undertrained; small eps trên backbone → noise collapse features (quan sát trong debug).

**Ưu điểm:** Engineering cần thiết để hội tụ.  
**Nhược điểm:** Không phải lý thuyết mới; nhạy config.  
**Cách nói trung lập:** Necessary conditions for stable fine-tune, documented for reproducibility.  
**Nếu hỏi sâu hơn:** Xem comments dài trong `deberta_filter.yaml`.

---

### Q7.8 — Overfit sanity gate?

**Trả lời trực tiếp:**  
Trước full train, bắt model fit ~32 paired samples để bắt bug pipeline (data/tokenize/optim).

**Giải thích thêm:** Pass gate ≠ generalize; một số hard pairs cần backbone sâu.

**Ưu điểm:** Debug discipline.  
**Nhược điểm:** Tốn thời gian setup; có thể false confidence.  
**Vì sao chọn:** Tránh full train “câm” nhiều giờ.  
**Nếu hỏi sâu hơn:** Gate có LR riêng (`overfit_*` trong config).

---

### Q7.9 — Batch size 1 + grad accumulation?

**Trả lời trực tiếp:**  
Laptop ~4GB VRAM; effective batch ~16 qua accumulation.

**Giải thích thêm:** Update scale ổn định hơn batch 1 thuần không accum.

**Ưu điểm:** Chạy được trên máy sinh viên.  
**Nhược điểm:** Chậm wall-clock.  
**Vì sao chọn:** Constraint phần cứng thật.  
**Nếu hỏi sâu hơn:** Tăng batch trên GPU lớn hơn.

---

### Q7.10 — `n_runs: 1` hạn chế gì?

**Trả lời trực tiếp:**  
Point estimate; chưa có std đa seed. Margin nhỏ vs NLI cần nói thận trọng.

**Giải thích thêm:** LLM/RAGAS có multi-run average ở một phần; DeBERTa chưa tương xứng.

**Ưu điểm một run:** Đủ để prototype và báo cáo kèm seed.  
**Nhược điểm:** Uncertainty hẹp giả tạo.  
**Cách nói trung lập:** Reproducible point estimate, not variance-aware SOTA claim.  
**Nếu hỏi sâu hơn:** Multi-seed 3–5 runs là upgrade rõ.

---

### Q7.11 — Zero-shot lấy entailment prob thế nào?

**Trả lời trực tiếp:**  
Lấy xác suất kênh entailment từ MNLI 3-class head; threshold trên prob đó (≈0.22 sau val policy).

**Giải thích thêm:** Không reinit head; khác FT binary.

**Ưu điểm:** Không train.  
**Nhược điểm:** Ít khớp distribution paired hallu.  
**Vì sao có:** Baseline local mạnh tối thiểu.  
**Nếu hỏi sâu hơn:** `nli_filter.py`.

---

### Q7.12 — DeBERTa có dùng question không?

**Trả lời trực tiếp:**  
Không trong NLI pair hiện tại — chỉ context+answer.

**Giải thích thêm:** Khác RAGAS/judge có question. Có thể accept grounded-but-off-topic hơn.

**Ưu điểm đơn giản:** Khớp entailment cổ điển.  
**Nhược điểm:** Thiếu relevancy-to-question.  
**Cách nói trung lập:** Limitation rõ, không giấu.  
**Nếu hỏi sâu hơn:** Concat question vào premise hoặc dual head.

---

### Q7.13 — Max chars context ~800?

**Trả lời trực tiếp:**  
Giảm input cực dài trước tokenizer; trade-off tốc độ/ổn định vs đầy đủ evidence.

**Giải thích thêm:** Kết hợp với 512 tokens vẫn có cắt.

**Ưu điểm:** Tránh sequence dị thường.  
**Nhược điểm:** Mất evidence.  
**Cách nói trung lập:** Pragmatic preprocessing.  
**Nếu hỏi sâu hơn:** Evidence retrieval-within-context.

---

### Q7.14 — Early stopping vs fixed 10 epochs?

**Trả lời trực tiếp:**  
Max 10, patience 3 trên val — thường dừng sớm để giảm overfit.

**Giải thích thêm:** Phù hợp model lớn, data vừa.

**Ưu điểm:** Tiết kiệm và ổn định hơn train hết.  
**Nhược điểm:** Phụ thuộc val metric.  
**Vì sao chọn:** Standard good practice.  
**Nếu hỏi sâu hơn:** Lưu best checkpoint `save_total_limit`.

---

### Q7.15 — Small vs base vs large?

**Trả lời trực tiếp:**  
Base = cân bằng đã chọn. Small nhanh có thể kém; large nặng laptop. Chưa phải ablation chính đầy đủ.

**Giải thích thêm:** Chọn model là hyperparameter hệ thống.

**Ưu điểm nói rõ:** Không overclaim “base tối ưu toàn cục”.  
**Nhược điểm:** Thiếu bảng size ablation.  
**Cách nói trung lập:** Working point, not exhaustive search.  
**Nếu hỏi sâu hơn:** Param vs FPR curve.

---

# H. Validity & reproducibility

### Q8.1 — Data leakage?

**Trả lời trực tiếp:**  
Neural/LLM: base-ID + frozen test đã xử lý. RAGAS sklearn path phải qualify — siết group split theo base-ID là hướng đúng.

**Giải thích thêm:** Leakage cặp hallu/correct là failure mode chính của paired data.

**Ưu điểm neural path:** Protocol tốt.  
**Nhược điểm RAGAS path nếu chưa group:** Rủi ro overestimate.  
**Cách nói trung lập:** Thừa nhận và nêu kế hoạch unify.  
**Nếu hỏi sâu hơn:** Demo `to_base_id` logic.

---

### Q8.2 — Internal vs external validity?

**Trả lời trực tiếp:**  
Internal: tương đối kiểm soát trên holdout synthetic-merged. External: production RAG, ngôn ngữ khác, prior khác, retrieval lỗi — chưa chứng minh.

**Giải thích thêm:** Claims nên giới hạn setting đã đo.

**Ưu điểm:** Biết ranh giới kết luận.  
**Nhược điểm:** Người nghe có thể muốn deploy ngay.  
**Cách nói trung lập:** “Đứng trong scope đã khai báo.”  
**Nếu hỏi sâu hơn:** Pilot trên domain riêng trước production.

---

### Q8.3 — Confounds khi so methods?

**Trả lời trực tiếp:**  
Khác input (có/không Q), khác cost, khác split protocol, khác threshold policy.

**Giải thích thêm:** Mitigate bằng bảng assumptions rõ.

**Ưu điểm đa method:** Học trade-off.  
**Nhược điểm:** Khó một ranking tuyệt đối.  
**Cách nói trung lập:** Multi-criteria comparison.  
**Nếu hỏi sâu hơn:** Unify protocol trước khi crowning.

---

### Q8.4 — Statistical significance?

**Trả lời trực tiếp:**  
Chưa phải trọng tâm (thiếu paired tests đa seed rộng). Margin nhỏ DeBERTa vs NLI nói thận trọng.

**Giải thích thêm:** Point estimates vẫn useful nếu không overclaim.

**Ưu điểm thừa nhận:** Khoa học trung thực.  
**Nhược điểm:** Yếu hơn paper có bootstrap/t-test.  
**Cách nói trung lập:** Descriptive results + caveats.  
**Nếu hỏi sâu hơn:** Bootstrap trên test predictions.

---

### Q8.5 — Reproducibility checklist?

**Trả lời trực tiếp:**  
Configs YAML, seeds, frozen CSV, checkpoints/joblib, notebooks/scripts, README + `HuongDanSuDung.txt`, pinned deps (`ragas==0.1.9`, transformers pin). API: soft reproducibility.

**Giải thích thêm:** Neural path offline dễ hơn API path.

**Ưu điểm:** Repo nộp được.  
**Nhược điểm:** Bit-exact API khó.  
**Cách nói trung lập:** Practical reproducibility.  
**Nếu hỏi sâu hơn:** Ghi model snapshot dates.

---

### Q8.6 — Train/val/test ratios?

**Trả lời trực tiếp:**  
Test 0.2 by base-ID; val 0.2 từ phần còn; seed 42 → 6264/1580/1962 trong run DeBERTa.

**Giải thích thêm:** Frozen test tái dùng.

**Ưu điểm:** Đủ val để sweep thr.  
**Nhược điểm:** Một cách chia.  
**Vì sao chọn:** Standard + documented.  
**Nếu hỏi sâu hơn:** Cross-validation tốn hơn với API features.

---

### Q8.7 — Có dùng test để chọn threshold không?

**Trả lời trực tiếp:**  
Không đúng protocol. Chọn trên **validation**, apply test (DeBERTa path documented).

**Giải thích thêm:** Tránh leakage operating point.

**Ưu điểm:** Đúng phương pháp.  
**Nhược điểm nếu ai đó tune trên test:** Kết quả lạc quan giả.  
**Cách nói trung lập:** Nhấn mạnh val-selected thr.  
**Nếu hỏi sâu hơn:** File `threshold_selection.json`.

---

### Q8.8 — Leaderboard overfitting sklearn?

**Trả lời trực tiếp:**  
Rủi ro khi chọn best of 6 models trên một split. Report full table giảm overclaim.

**Giải thích thêm:** Gap GB vs XGBoost nhỏ → kết luận family ổn hơn một model.

**Ưu điểm full table:** Trung thực.  
**Nhược điểm chỉ báo winner:** Overfit selection.  
**Cách nói trung lập:** Present all heads.  
**Nếu hỏi sâu hơn:** Nested CV lý tưởng nhưng đắt với RAGAS features.

---

### Q8.9 — Domain shift tests?

**Trả lời trực tiếp:**  
Per-dataset là bước đầu. Chưa có train-on-A/test-on-B systematic đầy đủ.

**Giải thích thêm:** ASQA→MS MARCO transfer sẽ nói generalization thật.

**Ưu điểm per-dataset:** Tín hiệu thô.  
**Nhược điểm:** Chưa đủ.  
**Cách nói trung lập:** Preliminary heterogeneity evidence.  
**Nếu hỏi sâu hơn:** Leave-one-dataset-out.

---

### Q8.10 — Packaging / open chạy lại?

**Trả lời trực tiếp:**  
Có `package_submission.py`, guides tiếng Việt, README English — phục vụ tái chạy và nộp.

**Giải thích thêm:** Cần `.env` OPENAI cho RAGAS/judge; DeBERTa không bắt buộc OpenAI.

**Ưu điểm:** Người khác chạy được.  
**Nhược điểm:** Cost API khi full extract.  
**Vì sao có:** Yêu cầu đồ án/repro.  
**Nếu hỏi sâu hơn:** Drive models folder optional.

---

# I. Related work

### Q9.1 — Khác RAGAS evaluation papers?

**Trả lời trực tiếp:**  
Họ đo hệ offline; chúng tôi học *filter policy* từ metrics + so verifiers khác dưới FPR constraint.

**Giải thích thêm:** Contribution = operationalize + compare, không invent metric.

**Ưu điểm positioning rõ.**  
**Nhược điểm nếu nói “cải tiến RAGAS”:** Dễ overclaim.  
**Cách nói trung lập:** Build on RAGAS, not replace RAGAS science.  
**Nếu hỏi sâu hơn:** Cite RAGAS như tool/metrics foundation.

---

### Q9.2 — Khác Self-Check / fact-verification / attribution?

**Trả lời trực tiếp:**  
Cùng family verify generations; khác assumptions (context given, retrieval OK), featureization RAGAS→sklearn, FPR-constrained point, và so local vs API trên paired hallu corpus.

**Giải thích thêm:** Không claim thắng paper X nếu chưa rerun protocol họ.

**Ưu điểm:** Định vị trung thực.  
**Nhược điểm:** Thiếu head-to-head số với mọi paper.  
**Cách nói trung lập:** Qualitative related + our empirical setting.  
**Nếu hỏi sâu hơn:** Chọn 1–2 paper gần nhất để thảo luận sâu.

---

### Q9.3 — Khác confidence/calibration LLM?

**Trả lời trực tiếp:**  
Calibration hỏi “model có chắc không”; faithfulness hỏi “có grounded trong evidence không”. Overlap một phần, không đồng nhất.

**Giải thích thêm:** Model có thể high-confidence khi unfaithful.

**Ưu điểm tách:** Tránh nhầm uncertainty với groundedness.  
**Nhược điểm:** Bỏ tín hiệu conf có thể hữu ích nếu ensemble.  
**Cách nói trung lập:** Complementary signals.  
**Nếu hỏi sâu hơn:** Combine conf + NLI.

---

### Q9.4 — Khác Guardrails / moderation?

**Trả lời trực tiếp:**  
Moderation: safety/toxicity/PII. Thesis: groundedness w.r.t. retrieved docs.

**Giải thích thêm:** Có thể xếp tầng cùng lúc trong product.

**Ưu điểm tách concern.**  
**Nhược điểm:** Filter faithful vẫn có thể harmful.  
**Cách nói trung lập:** Different layer.  
**Nếu hỏi sâu hơn:** Stack safety + faithfulness.

---

### Q9.5 — Khác faithfulness threshold đơn giản?

**Trả lời trực tiếp:**  
Chúng tôi học tổ hợp multi-metric + baselines neural/judge + policy FPR–recall, không chỉ một cutoff tay.

**Giải thích thêm:** Single threshold là ablation/baseline tự nhiên.

**Ưu điểm multi-method study.**  
**Nhược điểm complexity.**  
**Cách nói trung lập:** Richer decision systems analysis.  
**Nếu hỏi sâu hơn:** So GB vs faithfulness>0.5 nếu có số ablation.

---

### Q9.6 — Dòng NLI consistency historical?

**Trả lời trực tiếp:**  
Đúng dòng entailment-based consistency; đặt vào RAG post-generation filtering với thực nghiệm đa baseline hiện đại.

**Giải thích thêm:** FEVER/ANLI pretrain là cầu nối.

**Ưu điểm kế thừa.**  
**Nhược điểm:** Không phải paper NLI lý thuyết mới.  
**Cách nói trung lập:** Application + systems evaluation.  
**Nếu hỏi sâu hơn:** Kể ngắn lịch sử NLI→factuality.

---

### Q9.7 — So trực tiếp paper X?

**Trả lời trực tiếp:**  
Chỉ claim những gì đã chạy. Nếu chưa reimplement X, nói qualitative, không số khập khiễng.

**Giải thích thêm:** Protocol mismatch hại hơn im lặng.

**Ưu điểm kỷ luật này.**  
**Nhược điểm:** Reviewer muốn bảng rộng hơn.  
**Cách nói trung lập:** Future work nếu cần head-to-head.  
**Nếu hỏi sâu hơn:** Chọn X gần nhất về faithfulness gate.

---

### Q9.8 — Engineering có scientific?

**Trả lời trực tiếp:**  
Trong luận văn kỹ thuật/thực nghiệm: reproducible system + baselines + failure analysis là đóng góp hợp lệ nếu claims khiêm tốn.

**Giải thích thêm:** Không giả vờ là lý thuyết tối ưu hóa mới.

**Ưu điểm trung thực về genre.**  
**Nhược điểm:** Ai kỳ vọng theory sẽ thất vọng nếu không nói rõ.  
**Cách nói trung lập:** Experimental systems contribution.  
**Nếu hỏi sâu hơn:** Nhấn protocol, metrics policy, comparative evidence.

---

# J. Deployment

### Q10.1 — Reject rồi user thấy gì?

**Trả lời trực tiếp:**  
Abstain / hỏi lại / retrieve thêm / regenerate / escalate human — product decision, ngoài core thesis.

**Giải thích thêm:** Filter chỉ trả accept/reject(+conf/reason).

**Ưu điểm tách:** Scope sạch.  
**Nhược điểm:** Chưa có UX study.  
**Cách nói trung lập:** Gate ≠ complete product.  
**Nếu hỏi sâu hơn:** Đề xuất 1 UX flow mẫu khi thuyết trình.

---

### Q10.2 — Giải thích cho user?

**Trả lời trực tiếp:**  
Judge: `reason` text. RAGAS: scores. DeBERTa: confidence số — ít ngôn ngữ tự nhiên.

**Giải thích thêm:** Explainability lệch giữa methods.

**Ưu điểm judge cho human review.**  
**Nhược điểm local neural kém narrative.**  
**Cách nói trung lập:** Chọn method theo nhu cầu explain.  
**Nếu hỏi sâu hơn:** Template câu abstain chuẩn.

---

### Q10.3 — PII / security / prompt injection?

**Trả lời trực tiếp:**  
Judge/RAGAS gọi LLM → cần sanitize logs; context độc hại có thể ảnh hưởng judge. Local DeBERTa giảm data egress.

**Giải thích thêm:** Ngoài core nhưng hợp lệ production.

**Ưu điểm nêu:** Mature thinking.  
**Nhược điểm:** Chưa harden trong thesis.  
**Cách nói trung lập:** Orthogonal security layer.  
**Nếu hỏi sâu hơn:** Không gửi PII thô lên API nếu policy cấm.

---

### Q10.4 — Streaming answers?

**Trả lời trực tiếp:**  
Filter tự nhiên hơn trên complete answer; partial verify khó và dễ false decision.

**Giải thích thêm:** Realtime UX trade-off.

**Ưu điểm post-complete:** Đúng unit phân loại.  
**Nhược điểm:** User chờ lâu hơn nếu generate dài rồi reject.  
**Cách nói trung lập:** Limitation realtime.  
**Nếu hỏi sâu hơn:** Speculative filter trên partial — rủi ro cao.

---

### Q10.5 — Đa ngữ / tiếng Việt?

**Trả lời trực tiếp:**  
Chưa chứng minh. English-heavy models/features; cần labeled in-domain và re-threshold.

**Giải thích thêm:** Không claim đa ngữ.

**Ưu điểm thừa nhận.**  
**Nhược điểm cho ứng dụng VN.**  
**Cách nói trung lập:** Future work rõ.  
**Nếu hỏi sâu hơn:** Thu thập 1–2k cặp VI để pilot.

---

### Q10.6 — Continuous learning?

**Trả lời trực tiếp:**  
Có thể retrain từ human feedback logs; cần chống feedback loop bias.

**Giải thích thêm:** Active learning trên vùng low-conf hữu ích.

**Ưu điểm hướng sản phẩm.**  
**Nhược điểm:** Drift và selection bias.  
**Cách nói trung lập:** Possible ops loop, not implemented as claim.  
**Nếu hỏi sâu hơn:** Human-in-the-loop review FP/FN.

---

### Q10.7 — Monitoring production?

**Trả lời trực tiếp:**  
Track acceptance rate, human overrides, sampled FP/FN, drift RAGAS scores theo thời gian.

**Giải thích thêm:** Metrics offline không đủ ops.

**Ưu điểm.**  
**Nhược điểm chưa xây trong repo.**  
**Cách nói trung lập:** Recommended practice.  
**Nếu hỏi sâu hơn:** Dashboard rejection by intent/domain.

---

### Q10.8 — Air-gapped enterprise?

**Trả lời trực tiếp:**  
Ưu tiên DeBERTa/NLI local. RAGAS/judge khó nếu cấm external API.

**Giải thích thêm:** Primary nghiên cứu ≠ bắt buộc deploy path.

**Ưu điểm có local baselines.**  
**Nhược điểm primary RAGAS phụ thuộc API.**  
**Cách nói trung lập:** Chọn method theo constraint hạ tầng.  
**Nếu hỏi sâu hơn:** Distill features local.

---

### Q10.9 — Scale 1000 QPS?

**Trả lời trực tiếp:**  
Judge/RAGAS extract khó scale thẳng. Cần local model, batching, cascade, cache theo hash (C,A).

**Giải thích thêm:** Sklearn classify không phải bottleneck.

**Ưu điểm nêu bottleneck thật.**  
**Nhược điểm chưa benchmark load.**  
**Cách nói trung lập:** Architecture guidance only.  
**Nếu hỏi sâu hơn:** p95 latency targets.

---

### Q10.10 — Legal liability khi miss?

**Trả lời trực tiếp:**  
FPR>0 ⇒ vẫn còn rủi ro. Filter giảm expected risk, không zero-risk; domain regulated cần human-in-loop.

**Giải thích thêm:** 8.4% FPR không chấp nhận được mọi ngành.

**Ưu điểm nói thẳng.**  
**Nhược điểm nếu hứa “an toàn tuyệt đối”.**  
**Cách nói trung lập:** Risk reduction tool.  
**Nếu hỏi sâu hơn:** Operating point theo ngành.

---

# K. Limitations (mỗi giới hạn một câu hỏi)

### L1 — Retrieval assumed correct ảnh hưởng gì?

**Trả lời trực tiếp:**  
Mọi kết luận về filter giả định evidence đủ tốt; khi retrieval sai, reject có thể đúng faithfulness nhưng không sửa gốc.

**Giải thích thêm:** External validity giảm.  
**Ưu điểm assumption:** Clean science.  
**Nhược điểm:** Production confound.  
**Cách nói trung lập:** Scope boundary.  
**Nếu hỏi sâu hơn:** Noise injection experiments.

---

### L2 — Synthetic hallucinations?

**Trả lời trực tiếp:**  
Có thể lệch real error modes; model học artifacts generator hallu.

**Giải thích thêm:** Paired design mạnh về control, yếu về ecology.  
**Ưu điểm scale.**  
**Nhược điểm validity.**  
**Cách nói trung lập:** State explicitly in defense.  
**Nếu hỏi sâu hơn:** Human audit + real logs.

---

### L3 — Prior 50/50?

**Trả lời trực tiếp:**  
Threshold tối ưu đổi theo prior thật; số trên test cân bằng không dịch 1-1 sang production.

**Giải thích thêm:** Recalibrate bắt buộc trước deploy.  
**Ưu điểm học dễ.**  
**Nhược điểm transfer metrics.**  
**Cách nói trung lập:** Experimental convenience.  
**Nếu hỏi sâu hơn:** Prior sweep.

---

### L4 — Truncation / long context?

**Trả lời trực tiếp:**  
512 + max chars vẫn cắt; collision đã giảm từ 384 nhưng chưa hết rủi ro mất evidence.

**Giải thích thêm:** Long-doc RAG khó hơn setting hiện tại.  
**Ưu điểm đã đo collision.**  
**Nhược điểm còn lại.**  
**Cách nói trung lập:** Documented limitation.  
**Nếu hỏi sâu hơn:** Long-context encoders.

---

### L5 — Protocol mismatch?

**Trả lời trực tiếp:**  
RAGAS sklearn split ≠ frozen neural/LLM test → crowning cross-method phải thận trọng.

**Giải thích thêm:** Ưu tiên unify trước final defense nếu kịp.  
**Ưu điểm thừa nhận.**  
**Nhược điểm hiện tại.**  
**Cách nói trung lập:** Methodological caveat trung tâm.  
**Nếu hỏi sâu hơn:** Re-run RAGAS eval on frozen CSV.

---

### L6 — Single DeBERTa run?

**Trả lời trực tiếp:**  
Thiếu variance estimate; margin nhỏ vs NLI không nên thổi phồng.

**Giải thích thêm:** Seed 42 point estimate.  
**Ưu điểm có seed/config.**  
**Nhược điểm uncertainty.**  
**Cách nói trung lập:** Descriptive.  
**Nếu hỏi sâu hơn:** 3+ seeds.

---

### L7 — WikiEval n=18?

**Trả lời trực tiếp:**  
Quá nhỏ — per-dataset numbers nhiễu; không dùng để claim robust.

**Giải thích thêm:** Chỉ phụ.  
**Ưu điểm có thêm domain thô.**  
**Nhược điểm thống kê.**  
**Cách nói trung lập:** Ignore for strong claims.  
**Nếu hỏi sâu hơn:** Thu thập thêm Wiki-like samples.

---

### L8 — API dependence?

**Trả lời trực tiếp:**  
RAGAS/judge cần OpenAI; chi phí + soft reproducibility + egress.

**Giải thích thêm:** Local baselines giảm rủi ro.  
**Ưu điểm chất lượng thực nghiệm.**  
**Nhược điểm ops.**  
**Cách nói trung lập:** Trade-off rõ.  
**Nếu hỏi sâu hơn:** Local backends.

---

### L9 — Chưa human eval lớn / online A/B?

**Trả lời trực tiếp:**  
Chủ yếu classification offline; thiếu user utility và agreement người.

**Giải thích thêm:** Future work UX + κ.  
**Ưu điểm metrics rõ.**  
**Nhược điểm human factors.**  
**Cách nói trung lập:** Offline-first thesis.  
**Nếu hỏi sâu hơn:** Small human study on FP/FN.

---

### L10 — Gate không repair?

**Trả lời trực tiếp:**  
Chỉ quyết định serve; không viết lại câu trả lời.

**Giải thích thêm:** Product cần recovery path.  
**Ưu điểm đo sạch.**  
**Nhược điểm UX.**  
**Cách nói trung lập:** Intentional scope.  
**Nếu hỏi sâu hơn:** Reject→regenerate study.

---

### L11 — DeBERTa không dùng question?

**Trả lời trực tiếp:**  
Thiếu direct relevancy-to-question so với RAGAS/judge.

**Giải thích thêm:** Có thể off-topic nhưng grounded.  
**Ưu điểm NLI cổ điển.**  
**Nhược điểm quality đa chiều.**  
**Cách nói trung lập:** Known gap.  
**Nếu hỏi sâu hơn:** Add Q to input.

---

### L12 — Chưa cost-normalized leaderboard?

**Trả lời trực tiếp:**  
So quality chưa gắn USD/ms thống nhất → khó chọn production objectively từ bảng hiện tại.

**Giải thích thêm:** Qualitative cost section bù một phần.  
**Ưu điểm vẫn bàn được.**  
**Nhược điểm thiếu số.**  
**Cách nói trung lập:** Future measurement.  
**Nếu hỏi sâu hơn:** $/accepted-correct metric.

---

### L13 — English-centric?

**Trả lời trực tiếp:**  
Chưa chứng minh tiếng Việt/đa ngữ.

**Giải thích thêm:** Models/data English.  
**Ưu điểm scope rõ.**  
**Nhược điểm địa phương hóa.**  
**Cách nói trung lập:** Language limitation.  
**Nếu hỏi sâu hơn:** VI pilot set.

---

### L14 — Hyperparameter sensitivity (DeBERTa)?

**Trả lời trực tiếp:**  
Cần fp16 off, differential LR/eps — brittle nếu config sai.

**Giải thích thêm:** Documented để reproduce, cũng là limitation approach.  
**Ưu điểm đã ghi chú kỹ.**  
**Nhược điểm khó “train mặc định”.  
**Cách nói trung lập:** Engineering burden.  
**Nếu hỏi sâu hơn:** Robustness across seeds/LR.

---

### L15 — Không joint optimize retrieval/generation?

**Trả lời trực tiếp:**  
Filter module độc lập — có thể suboptimal e2e.

**Giải thích thêm:** Đổi lại attribute lỗi rõ.  
**Ưu điểm science sạch.**  
**Nhược điểm hệ tối ưu cục bộ.**  
**Cách nói trung lập:** Scope trade-off.  
**Nếu hỏi sâu hơn:** Joint training future.

---

# L. Future work (vì sao đáng làm?)

### FW1 — Unify frozen protocol mọi method?

**Trả lời trực tiếp:**  
Để apples-to-apples FPR/F1 — ưu tiên khoa học số một trước bảo vệ cuối nếu kịp.  
**Ưu/nhược:** Công bằng hơn / tốn compute API.  
**Trung lập:** Methodological hardening.  
**Sâu hơn:** Cùng thr policy.

### FW2 — Multi-seed?

**Trả lời trực tiếp:**  
Quantify uncertainty, đặc biệt margin DeBERTa–NLI.  
**Ưu/nhược:** Tin cậy hơn / GPU hours.  
**Trung lập:** Standard rigor upgrade.

### FW3 — Feature ablations RAGAS?

**Trả lời trực tiếp:**  
Biết metric nào mang tín hiệu — tăng độ sâu primary method.  
**Ưu/nhược:** Insight / thêm runs.

### FW4 — Real RAG failure logs?

**Trả lời trực tiếp:**  
Tăng ecological validity vượt synthetic hallu.  
**Ưu/nhược:** Realism / khó gắn nhãn.

### FW5 — Long-context / evidence selection?

**Trả lời trực tiếp:**  
Giảm truncation errors trên docs dài.  
**Ưu/nhược:** Robust hơn / kiến trúc phức tạp.

### FW6 — Cost-aware cascade?

**Trả lời trực tiếp:**  
Cân quality với $/latency thực tế.  
**Ưu/nhược:** Production-ready thinking / eval phức tạp.

### FW7 — Imperfect retrieval stress tests?

**Trả lời trực tiếp:**  
Nới assumption retrieval đúng — đo behavior khi context nhiễu.  
**Ưu/nhược:** External validity / cần thiết kế nhiễu.

### FW8 — Human eval + abstention UX?

**Trả lời trực tiếp:**  
Nối classification với trải nghiệm người dùng thật.  
**Ưu/nhược:** Credibility / chi phí annotation.

### FW9 — Vietnamese / domain corpora?

**Trả lời trực tiếp:**  
Khớp ngữ cảnh HCMUS/ứng dụng địa phương.  
**Ưu/nhược:** Relevance / data collection.

### FW10 — Risk-coverage & calibration?

**Trả lời trực tiếp:**  
Làm giàu decision theory và tin cậy của confidence.  
**Ưu/nhược:** Analysis sâu / thêm plots.

### FW11 — Question-aware neural verifier?

**Trả lời trực tiếp:**  
Vá lỗ hổng DeBERTa không thấy question.  
**Ưu/nhược:** Đa tín hiệu hơn / redesign input.

### FW12 — Learning curves vs n_labels?

**Trả lời trực tiếp:**  
Biết cần bao nhiêu nhãn — hữu ích thực dụng.  
**Ưu/nhược:** Rẻ để chạy / chưa có.

### FW13 — Distill RAGAS → local regressors?

**Trả lời trực tiếp:**  
Giảm API lúc serve nhưng giữ tín hiệu gần RAGAS.  
**Ưu/nhược:** Cost↓ / có thể mất fidelity.

### FW14 — Cross-generator generalization?

**Trả lời trực tiếp:**  
Filter train trên hallu kiểu A có bắt lỗi generator B không?  
**Ưu/nhược:** Quan trọng deploy / cần nhiều generators.
