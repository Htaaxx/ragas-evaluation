# Phần 1 — Vấn đề, Pipeline & RAGAS (chi tiết)

Mỗi câu trả lời theo khung: **Trả lời trực tiếp → Giải thích thêm → Ưu điểm → Nhược điểm → Vì sao chọn / Cách nói trung lập → Nếu hỏi sâu hơn**.

---

## 0. Pitch 60–90 giây

**Trả lời trực tiếp:**  
Chúng tôi nghiên cứu *post-generation answer quality gate* cho RAG: sau retrieve + generate, bộ lọc quyết định accept/reject dựa trên việc answer có **faithful** với retrieved context không (`premise = context`, `hypothesis = answer`). Phạm vi giả định retrieval đúng. North-star: minimize **FPR** (chấp nhận hallucination) với ràng buộc **recall ≥ 0.70** trên câu đúng.

**Giải thích thêm:**  
RAG giảm hallucination so với LLM thuần nhưng không loại bỏ. Generator vẫn có thể bịa thông tin, trộn parametric knowledge với evidence, hoặc trả lời trôi chảy nhưng không grounded. Filter đứng sau generate như safety net đo được bằng classification metrics.

**Ưu điểm:** Phạm vi rõ, đo được, gắn được vào pipeline có sẵn.  
**Nhược điểm:** Không sửa bad retrieval; thêm latency/cost; false rejects.  
**Cách nói trung lập:** Đây là verification module, không phải giải pháp end-to-end cho mọi lỗi RAG.  
**Nếu hỏi sâu hơn:** Primary = RAGAS-feature → sklearn; baselines = LLM-judge, DeBERTa, zero-shot NLI, no-filter.

---

# A. Problem & scope

### Q1.1 — Vấn đề nghiên cứu là gì? Tại sao quan trọng?

**Trả lời trực tiếp:**  
Vấn đề là RAG vẫn sinh câu trả lời unfaithful dù đã có context. Luận văn xây và so sánh các bộ lọc sau generate để accept/reject trước khi trả user.

**Giải thích thêm:**  
Trong chatbot hỗ trợ, y tế, pháp lý, giáo dục, một câu sai nhưng tự tin thường hại hơn việc hệ thống từ chối trả lời. Evaluation offline (ROUGE, RAGAS scores) đo hệ thống, nhưng chưa tự trở thành *decision policy* lúc serve. Chúng tôi biến tín hiệu faithfulness thành quyết định nhị phân có trade-off rõ (FPR vs recall).

**Ưu điểm / mặt hợp lý:**
- Tách lỗi generator khỏi lỗi retriever → nghiên cứu tập trung.
- Có thể gắn như middleware quanh mọi RAG.
- Đo bằng P/R/F1/FPR, không chỉ qualitative.

**Nhược điểm / giới hạn:**
- Không cover incomplete corpus, query ambiguity, hay retrieval failures end-to-end.
- Chưa đo online user utility / human preference.
- Thêm chi phí suy luận.

**Vì sao chọn:**  
Một điểm đau cụ thể và đo được (*faithfulness verification*) phù hợp phạm vi luận văn hơn là “cải thiện cả RAG”.

**Nếu hỏi sâu hơn:**
- *Khác fact-checking web?* — Chúng tôi verify theo evidence đã retrieve, không search thêm.
- *Khác toxicity filter?* — Khác mục tiêu: groundedness chứ không safety content.
- *Có cần gold answer lúc serve không?* — Không; đó là ràng buộc black-box của thesis.

---

### Q1.2 — “Retrieval is assumed correct” nghĩa là gì?

**Trả lời trực tiếp:**  
Đây là *modeling assumption*: context đưa vào filter được coi là evidence hợp lệ để kiểm answer. Không phải claim production retrieval luôn perfect.

**Giải thích thêm:**  
Nếu không giả định này, mọi reject đều bị confound: không biết do generator hallucinate hay retriever thiếu evidence. Nhiều nghiên cứu groundedness/NLI cũng đánh giá trên passages đã cho. Trong code/data, mỗi sample đã có `context` kèm `answer` và `label`.

**Ưu điểm:** Isolate contribution của filter; protocol thực nghiệm sạch hơn.  
**Nhược điểm:** External validity giảm khi context irrelevant; user thấy “refuse” nhưng gốc lỗi là retrieval.  
**Vì sao chọn:** Cho phép so verification methods trên cùng `(context, answer, label)`.  
**Nếu hỏi sâu hơn:**
- Production nên có reason codes: `low_context_relevance` vs `unfaithful_answer`.
- Future work: stress-test bằng cách cố ý nhiễu retrieval.
- `context_relevancy` trong RAGAS một phần bắt tín hiệu retrieval, nhưng thesis vẫn không tối ưu retriever.

---

### Q1.3 — Faithfulness khác Correctness / Relevancy?

**Trả lời trực tiếp:**  
Faithfulness = claims trong answer được support bởi context. Correctness = khớp gold/reference. Relevancy = trả lời đúng câu hỏi (answer) hoặc context liên quan câu hỏi (context).

**Giải thích thêm:**

| Khái niệm | Cần gì | Ví dụ lệch |
|-----------|--------|------------|
| Faithfulness | context | Đúng kiến thức đời nhưng không có trong docs → unfaithful |
| Correctness | gold | Cần người/ghi chú chuẩn |
| Answer relevancy | question | Grounded nhưng lạc đề |
| Context relevancy | question+context | Signal retrieval |

Primary RAGAS dùng cả faithfulness + answer_relevancy + context_relevancy vì chỉ faithfulness có thể accept câu “trung thực với đoạn văn nhưng không trả lời hỏi”.

**Ưu điểm của tách khái niệm:** Tránh nhầm “đúng gold” với “bám evidence”.  
**Nhược điểm:** Multi-objective phức tạp hơn single metric.  
**Cách nói trung lập:** Operational definition của “answer quality” trong thesis ≈ faithfulness (+ relevancy features ở RAGAS path), không cover toxicity/style đầy đủ.  
**Nếu hỏi sâu hơn:** Answer có thể faithful nhưng outdated/harmful — cần layer khác.

---

### Q1.4 — Tại sao làm filter thay vì chỉ cải generator / retrieval / prompt?

**Trả lời trực tiếp:**  
Không loại trừ nhau. Filter là *orthogonal control*: safety net đo được, model-agnostic, cho phép so nhiều verifier trên cùng labels.

**Giải thích thêm:**

| Hướng | Mạnh | Yếu |
|-------|------|-----|
| Prompt/decoding | Rẻ, iterate nhanh | Không hard guarantee |
| Fine-tune generator | Giảm lỗi tại nguồn | Đắt, domain-specific |
| Better retrieval | Sửa nhiều lỗi gốc | Không chặn invent beyond evidence |
| Post-gen filter | Gate đo P/R/FPR | Latency; false rejects; không tự sửa câu |

**Ưu điểm:** Đổi generator không buộc redesign toàn bộ nghiên cứu verification.  
**Nhược điểm:** Không tối ưu joint e2e; có thể suboptimal so với trainable RAG.  
**Vì sao chọn:** Phù hợp câu hỏi “làm sao verify câu đã sinh?”.  
**Nếu hỏi sâu hơn:** Product tốt thường kết hợp nhiều lớp; thesis đo riêng lớp filter.

---

### Q1.5 — Đóng góp (contribution) là gì?

**Trả lời trực tiếp:**  
(1) Operationalize RAGAS black-box metrics thành serving-time sklearn filter; (2) pipeline dữ liệu paired hallu + multi-dataset; (3) so sánh RAGAS-feature / LLM-judge / DeBERTa / zero-shot NLI / no-filter; (4) decision policy min-FPR với sàn recall; (5) ghi nhận điều kiện train DeBERTa ổn định.

**Giải thích thêm:**  
Không claim invent faithfulness metric, không claim SOTA mọi benchmark, không claim giải quyết toàn bộ RAG reliability. Đóng góp nằm ở framing + hệ thực nghiệm + phân tích trade-off.

**Ưu điểm:** Claims khiêm tốn, kiểm chứng được bằng repo/results.  
**Nhược điểm:** Phần “thuật toán ML mới” mỏng — cần nói thẳng.  
**Cách nói trung lập:** Applied/experimental contribution, không phải theoretical ML paper.  
**Nếu hỏi sâu hơn:** Điểm nhấn khoa học thực nghiệm là comparative study dưới FPR-constrained policy.

---

### Q1.6 — Thuộc lĩnh vực nào?

**Trả lời trực tiếp:**  
Giao của RAG evaluation, hallucination/faithfulness verification, selective prediction (abstain), và applied NLP classification.

**Giải thích thêm:** Gần groundedness checking hơn open-domain web fact-checking. Cũng gần quality gates trong LLM ops.

**Ưu điểm:** Dễ định vị related work.  
**Nhược điểm:** Không thuộc một “benchmark duy nhất” chuẩn hóa.  
**Cách nói trung lập:** Applied NLP/IR system evaluation.  
**Nếu hỏi sâu hơn:** Có thể liên hệ literature NLI consistency và RAGAS toolkit papers.

---

### Q1.7 — Black-box nghĩa là gì?

**Trả lời trực tiếp:**  
Black-box **với gold answer**: lúc serve không cần reference. Không có nghĩa “không cần context”, cũng không có nghĩa không nhìn text output.

**Giải thích thêm:** DeBERTa/NLI cần context+answer. RAGAS/judge cần Q/C/A. Không dùng internal generator logits như tín hiệu chính.

**Ưu điểm:** Deploy được khi không có nhãn vàng.  
**Nhược điểm:** Bỏ tín hiệu token-level uncertainty của generator.  
**Vì sao chọn:** Khớp thực tế serving.  
**Nếu hỏi sâu hơn:** Reward filter dùng gold metrics chỉ exploratory, không phải core.

---

### Q1.8 — Accept/reject khác repair?

**Trả lời trực tiếp:**  
Gate quyết định có serve không; repair/regenerate viết lại câu trả lời.

**Giải thích thêm:** Thesis đo classification của gate. Retry loop có thể tồn tại ở product (`reward_filter` exploratory) nhưng không phải claim chính.

**Ưu điểm gate:** Đơn giản, đo rõ, abstain an toàn hơn fluent falsehood.  
**Nhược điểm:** Không “cứu” câu gần đúng; có thể cần UX recovery.  
**Vì sao chọn:** Scope hẹp, đánh giá sạch.  
**Nếu hỏi sâu hơn:** Cascade reject → regenerate là engineering tiếp theo.

---

### Q1.9 — Vì sao phù hợp luận văn kỹ thuật?

**Trả lời trực tiếp:**  
Có pipeline code, config, frozen splits, metrics, baselines, số liệu tái lập — đủ sâu để implement, đủ rộng để so nhiều hướng.

**Giải thích thêm:** Notebooks 1→5 + `src/filtering/` + `results/` tạo chuỗi thực nghiệm end-to-end trong phạm vi filter.

**Ưu điểm:** Demo và reproduce được.  
**Nhược điểm:** Ít đóng góp lý thuyết trừu tượng.  
**Cách nói trung lập:** Experimental systems thesis.  
**Nếu hỏi sâu hơn:** Đánh giá theo độ rõ của protocol và phân tích limitation.

---

### Q1.10 — Nếu hallucination hiếm, filter còn ích?

**Trả lời trực tiếp:**  
Ích giảm nếu base rate lỗi ≈ 0, nhưng vẫn hữu ích như abstention/confidence layer — cần calibrate lại threshold vì prior khác 50/50.

**Giải thích thêm:** Trên data cân bằng thực nghiệm, operating point khác production nơi hallu chỉ vài phần trăm.

**Ưu điểm:** Framework vẫn dùng được với prior mới.  
**Nhược điểm:** Số P/R/FPR trên test 50/50 không chuyển trực tiếp.  
**Cách nói trung lập:** Cần re-tune trên logs thật.  
**Nếu hỏi sâu hơn:** Cost-sensitive threshold theo `c_FP`, `c_FN`, và prior.

---

### Q1.11 — Hallucination RAG khác LLM thuần?

**Trả lời trực tiếp:**  
LLM thuần bịa từ parametric memory; RAG còn thêm ignore-context, mix parametric+retrieved, misread context, answer beyond evidence.

**Giải thích thêm:** Filter nhắm các lỗi đó dưới giả định context là evidence cung cấp.

**Ưu điểm framing:** Đúng bài toán grounded generation.  
**Nhược điểm:** Không bắt factuality ngoài corpus.  
**Vì sao chọn:** Khớp RAG serving.  
**Nếu hỏi sâu hơn:** Câu đúng đời nhưng không có trong docs có thể bị reject — đúng theo faithfulness, “sai” theo absolute factuality.

---

### Q1.12 — “Answer quality” có rộng hơn faithfulness?

**Trả lời trực tiếp:**  
Trong implementation, quality ≈ faithfulness (+ relevancy ở RAGAS). Không cover đầy đủ toxicity, style, completeness, factuality ngoài corpus.

**Giải thích thêm:** Nên khai báo operational definition khi thuyết trình để tránh overclaim.

**Ưu điểm:** Scope rõ.  
**Nhược điểm:** Title có thể nghe rộng hơn nội dung.  
**Cách nói trung lập:** “Answer faithfulness filtering” mô tả chính xác hơn phần core.  
**Nếu hỏi sâu hơn:** Multi-dimensional quality là future product stack.

---

# B. Pipeline & architecture

### Q2.1 — Pipeline tổng thể?

**Trả lời trực tiếp:**  
`retrieve → generate → filter(context, answer [, question]) → accept / reject`.

**Giải thích thêm:** Accept: trả answer downstream. Reject: không serve; UX có thể abstain/retry/escalate.

**Ưu điểm:** Modular, dễ vẽ và giải thích.  
**Nhược điểm:** Latency cộng dồn; reject không tự sinh câu tốt hơn.  
**Vì sao chọn:** Khớp luận điểm post-generation gate.  
**Nếu hỏi sâu hơn:** Retriever/generator không phải core contribution.

---

### Q2.2 — Mỗi stage trách nhiệm?

**Trả lời trực tiếp:**  
Retrieve lấy evidence; generate sinh answer; filter quyết định serve; UX fallback xử lý reject.

**Giải thích thêm:** Thesis focus = filter. Notebook 2 có RAG baseline để tạo bối cảnh; labeled corpus mới là chỗ train/eval filter.

**Ưu điểm:** Trách nhiệm rõ.  
**Nhược điểm:** Chưa joint optimize.  
**Cách nói trung lập:** Separation of concerns.  
**Nếu hỏi sâu hơn:** File core nằm `src/filtering/`.

---

### Q2.3 — Filter nhận input gì?

**Trả lời trực tiếp:**  
Tùy method: RAGAS/judge dùng Q+C+A; DeBERTa/NLI dùng C+A (NLI framing); không method nào cần gold lúc serve.

**Giải thích thêm:**

| Method | Inputs | API serve? |
|--------|--------|------------|
| RAGAS-feature | Q,C,A → features → sklearn | Thường có (extract) |
| LLM-judge | Q,C,A + prompt | Có |
| DeBERTa / NLI | C, A | Không |

**Ưu điểm:** Black-box w.r.t. gold.  
**Nhược điểm:** DeBERTa thiếu question signal trực tiếp.  
**Vì sao chọn từng method:** Trade-off locality/cost/semantic depth.  
**Nếu hỏi sâu hơn:** Đừng nói “không cần context” — sai với neural path.

---

### Q2.4 — Vì sao modular?

**Trả lời trực tiếp:**  
Để test độc lập, thay generator/filter, và dùng chung evaluation harness.

**Giải thích thêm:** `FilterDecision` thống nhất giúp so methods.

**Ưu điểm:** Khoa học thực nghiệm sạch hơn.  
**Nhược điểm:** Có thể bỏ lỡ tín hiệu joint e2e.  
**Vì sao chọn:** Phù hợp comparative study.  
**Nếu hỏi sâu hơn:** Ensemble/cascade là lớp gắn lại nhiều module.

---

### Q2.5 — `FilterDecision` gồm gì?

**Trả lời trực tiếp:**  
`accept: bool`, `confidence: float`, `reasoning: str`.

**Giải thích thêm:** Phục vụ logging, thresholding, và phân tích post-hoc. Reasoning ở judge giàu hơn; ở DeBERTa thường là score text.

**Ưu điểm:** Structured, dễ audit.  
**Nhược điểm:** Reasoning chất lượng phụ thuộc method.  
**Vì sao chọn:** Interface rõ cho mọi filter.  
**Nếu hỏi sâu hơn:** Có thể mở rộng reason codes.

---

### Q2.6 — Context dạng gì trong data?

**Trả lời trực tiếp:**  
Dict (ASQA), list passages, hoặc plain text — được normalize trong helper/learned_filter.

**Giải thích thêm:** DeBERTa path thường lấy top-1 / truncate (max chars) trước khi tokenize 512.

**Ưu điểm:** Linh hoạt với nhiều nguồn.  
**Nhược điểm:** Normalize có thể mất cấu trúc đa đoạn.  
**Cách nói trung lập:** Trade-off engineering vs đầy đủ evidence.  
**Nếu hỏi sâu hơn:** Multi-passage concatenation tăng truncation risk.

---

### Q2.7 — Top-1 vs multi-passage?

**Trả lời trực tiếp:**  
Top-1 đơn giản, khớp nhiều NLI setup; multi-passage trung thực RAG hơn nhưng ồn và dễ truncate.

**Giải thích thêm:** Thesis nghiêng top-1/truncated — cần nêu khi bị hỏi ecological validity.

**Ưu điểm top-1:** Ổn định, rẻ.  
**Nhược điểm:** False reject nếu evidence ở passage khác.  
**Vì sao chọn:** Khả thi với max_length 512 và laptop GPU.  
**Nếu hỏi sâu hơn:** Evidence selection trước NLI là future work.

---

### Q2.8 — Có retry loop khi reject?

**Trả lời trực tiếp:**  
Không phải core. Có exploratory path (`reward_filter` max_retries) nhưng claim chính là một lần quyết định có đo classification.

**Giải thích thêm:** Retry cần generator + budget; đánh giá phức tạp hơn (multi-step).

**Ưu điểm có retry (product):** UX tốt hơn.  
**Nhược điểm (nghiên cứu):** Khó attribute.  
**Vì sao tách:** Giữ protocol đo sạch.  
**Nếu hỏi sâu hơn:** Product có thể reject → regenerate with stricter prompt.

---

### Q2.9 — Filter đặt trước generate?

**Trả lời trực tiếp:**  
Pre-generation chỉ check retrieval/query. Thesis verify **answer text** nên là post-generation.

**Giải thích thêm:** Có thể có retrieval gate riêng — khác module.

**Ưu điểm post-gen:** Đúng đối tượng hallucination trong câu trả lời.  
**Nhược điểm:** Đã tốn generate cost rồi mới reject.  
**Vì sao chọn:** Khớp faithfulness-of-answer.  
**Nếu hỏi sâu hơn:** Hai gate (retrieval + answer) bổ sung nhau.

---

### Q2.10 — Vì sao không dùng token probabilities?

**Trả lời trực tiếp:**  
Token confidence không luôn tương ứng faithfulness; cần access logits; khó chuẩn hóa cross-model. Text-level verifier model-agnostic hơn.

**Giải thích thêm:** Model có thể confident khi hallucinate.

**Ưu điểm text verifier:** Không phụ thuộc generator internals.  
**Nhược điểm:** Bỏ một tín hiệu rẻ nếu cùng host model.  
**Vì sao chọn:** Scope black-box output.  
**Nếu hỏi sâu hơn:** Ensemble conf + NLI là hướng mở.

---

### Q2.11 — Interface thống nhất mang lại gì?

**Trả lời trực tiếp:**  
Cùng `predict → FilterDecision` để dùng chung metrics, confusion matrix, per-dataset reports.

**Giải thích thêm:** Giảm bias “mỗi notebook một cách tính”.

**Ưu điểm:** So sánh công bằng hơn trong cùng harness.  
**Nhược điểm:** Vẫn còn lệch protocol split giữa RAGAS và frozen neural/LLM.  
**Cách nói trung lập:** Interface thống nhất ≠ protocol dữ liệu đã thống nhất hoàn toàn.  
**Nếu hỏi sâu hơn:** Việc siết frozen test chung là cải tiến ưu tiên.

---

### Q2.12 — Repo organize thế nào?

**Trả lời trực tiếp:**  
Theo pipeline stage: `src/filtering` (core), `evaluation`, `data`, `configs`, `notebooks`, `results`, `models`.

**Giải thích thêm:** Filtering logic không nằm notebook-only; notebooks gọi library.

**Ưu điểm:** Đúng quy tắc dự án, dễ bảo vệ “có hệ thống”.  
**Nhược điểm:** Người mới cần đọc README/`HuongDanSuDung.txt`.  
**Vì sao chọn:** Tái lập và nộp đồ án.  
**Nếu hỏi sâu hơn:** `scripts/run_deberta_nli_baseline.py` cho chạy headless.

---

# C. Primary method — RAGAS-feature filter

### Q3.1 — Primary method từng bước?

**Trả lời trực tiếp:**  
Extract RAGAS (`faithfulness`, `answer_relevancy`, `context_relevancy`) bằng `gpt-4o-mini` + `text-embedding-3-small` (T=0) → lặp `N_TIMES=3` → train sklearn → serve bằng `predict_proba` + threshold.

**Giải thích thêm:** Ý tưởng: biến *evaluation metrics* thành *features cho supervised filter*, không chỉ report điểm.

**Ưu điểm:** Tái dùng ecosystem RAGAS; decision layer nhẹ.  
**Nhược điểm:** Extract đắt; phụ thuộc API; protocol split riêng.  
**Vì sao chọn làm primary:** Câu chuyện nghiên cứu gắn RAGAS→policy.  
**Nếu hỏi sâu hơn:** Notebooks 3.1 → 3.2; code `ragas_feature_extractor.py`, `ragas_filter_trainer.py`, `ragas_filter.py`.

---

### Q3.2 — Vì sao nhiều metric, không chỉ threshold faithfulness?

**Trả lời trực tiếp:**  
Ba metric bắt tín hiệu khác nhau; tree models học non-linear interactions; single threshold thường brittle.

**Giải thích thêm:** Câu grounded nhưng lạc đề có thể qua faithfulness-only. Context relevancy giúp bắt retrieval kém (dù thesis assume retrieval đúng).

**Ưu điểm:** Bổ sung tín hiệu; có thể nhìn feature importance.  
**Nhược điểm:** Cần labels; interpret khó hơn 1 cutoff; phụ thuộc chất lượng từng score.  
**Vì sao chọn:** Learned combiner linh hoạt hơn tay chỉnh 1 ngưỡng.  
**Nếu hỏi sâu hơn:** Ablation bỏ từng feature là thí nghiệm nên có.

---

### Q3.3 — Pros / cons tổng thể?

**Trả lời trực tiếp:**  
Mạnh ở tái sử dụng RAGAS + classifier rẻ sau features; yếu ở chi phí extract, stochasticity, vendor lock-in, và không đọc full text như encoder.

**Giải thích thêm:** So với judge: tách feature estimation và decision. So với DeBERTa: không cần GPU serve nếu đã có features, nhưng extract vẫn có thể cần LLM.

**Ưu điểm:** Bảng nhiều sklearn heads; interpretable hơn end-to-end prompt một phần.  
**Nhược điểm:** So sánh với frozen neural test phải qualify protocol.  
**Cách nói trung lập:** Tốt khi đã dùng RAGAS eval stack; không phải winner tuyệt đối mọi constraint.  
**Nếu hỏi sâu hơn:** Distill RAGAS → local regressor để giảm API là future work.

---

### Q3.4 — Vì sao bỏ `answer_correctness` / `answer_similarity`?

**Trả lời trực tiếp:**  
Chúng cần gold/reference — không có lúc serve → train/serve skew nếu dùng như features.

**Giải thích thêm:** Có thể dùng offline để phân tích chất lượng, nhưng không phải serving features.

**Ưu điểm của việc bỏ:** Nhất quán black-box.  
**Nhược điểm:** Mất tín hiệu mạnh khi có gold (chỉ cho offline eval).  
**Vì sao chọn:** Deployability.  
**Nếu hỏi sâu hơn:** TraditionalEvaluator vẫn có thể so accepted subset bằng ROUGE/BERTScore.

---

### Q3.5 — Kết quả sklearn heads?

**Trả lời trực tiếp:**  
Gradient Boosting tốt nhất trong bảng: Acc≈0.894, P≈0.932, R≈0.852, F1≈0.890, AUC≈0.954. LR thấp hơn (F1≈0.829) nhưng vẫn baseline hữu ích.

**Giải thích thêm:** Non-linear > linear vừa phải → có interaction; gap không cực lớn → nhiều signal nằm trong chính RAGAS features.

**Ưu điểm:** Full table giảm overclaim một model.  
**Nhược điểm:** Chọn best-of-six trên một split có rủi ro leaderboard overfit.  
**Cách nói trung lập:** Report cả bảng, không chỉ hàng thắng.  
**Nếu hỏi sâu hơn:** XGBoost/HistGB sát GB — kết luận ổn định trong family boosting.

---

### Q3.6 — `N_TIMES=3`?

**Trả lời trực tiếp:**  
Lặp extract 3 lần rồi aggregate để giảm variance của LLM-based metrics.

**Giải thích thêm:** Dù T=0, API scoring vẫn có thể mềm/không bit-exact.

**Ưu điểm:** Ổn định hơn 1 lần.  
**Nhược điểm:** ×3 cost; 3 chưa phải ước lượng variance đầy đủ.  
**Vì sao chọn:** Thực dụng giữa cost và ổn định.  
**Nếu hỏi sâu hơn:** Có thể báo mean±std theo runs thay chỉ average.

---

### Q3.7 — RAGAS faithfulness tính thế nào (khái niệm)?

**Trả lời trực tiếp:**  
Thường decompose answer thành claims rồi dùng LLM kiểm support trong context → score 0–1. Thesis dùng RAGAS `0.1.9` như black-box feature source.

**Giải thích thêm:** Không re-derive metric; pin version để reproducibility.

**Ưu điểm:** Đứng trên metric cộng đồng quen thuộc.  
**Nhược điểm:** Phụ thuộc hành vi LLM judge bên trong RAGAS.  
**Cách nói trung lập:** Chúng tôi *dùng* metric, không *phát minh* metric.  
**Nếu hỏi sâu hơn:** Khác DeBERTa: claim-decomposition vs encoder entailment một shot.

---

### Q3.8 — Phụ thuộc OpenAI ảnh hưởng claim?

**Trả lời trực tiếp:**  
Ảnh hưởng absolute reproducibility và chi phí; claim nên gắn model id và thừa nhận vendor drift.

**Giải thích thêm:** Neural baselines giảm phụ thuộc lúc serve.

**Ưu điểm OpenAI path:** Chất lượng metric/judge tốt trong thực nghiệm.  
**Nhược điểm:** Khó air-gap; giá; thay đổi model phía vendor.  
**Cách nói trung lập:** Soft reproducibility cho API paths.  
**Nếu hỏi sâu hơn:** Local LLM backend cho RAGAS là hướng giảm phụ thuộc.

---

### Q3.9 — Thay OpenAI bằng local LLM?

**Trả lời trực tiếp:**  
Về nguyên lý RAGAS pluggable được; trade-off rẻ/local vs chất lượng score + engineering. Chưa phải result chính đã report.

**Giải thích thêm:** Cần validate lại correlation với labels nếu đổi backend.

**Ưu điểm:** Kiểm soát dữ liệu.  
**Nhược điểm:** Có thể tụt P/R; phải re-tune.  
**Cách nói trung lập:** Feasible extension, not claimed result.  
**Nếu hỏi sâu hơn:** So correlation local vs OpenAI features trên cùng subset.

---

### Q3.10 — Sklearn trên 3 features có quá đơn giản?

**Trả lời trực tiếp:**  
Decision layer đơn giản cố ý để đo information content của RAGAS scores. Phần đắt/khó là ước lượng features bằng LLM.

**Giải thích thêm:** Nếu 3 scores đã tách lớp tốt (F1~0.89 với GB), đó là phát hiện về metrics — không đồng nghĩa nghiên cứu nông.

**Ưu điểm:** Isolatable, interpretable, rẻ lúc classify.  
**Nhược điểm:** Ceiling nếu scores miss contradictions tinh; không đọc raw text.  
**Cách nói trung lập:** Đơn giản ở head, không đơn giản ở feature pipeline.  
**Nếu hỏi sâu hơn:** So với DeBERTa đọc text: complementary, không thay thế lẫn nhau hoàn toàn.

---

### Q3.11 — Scaling / missing values?

**Trả lời trực tiếp:**  
Pipeline `StandardScaler → SimpleImputer → classifier` chống lệch scale và NaN từ extract lỗi.

**Giải thích thêm:** Quan trọng với LR; tree ít phụ thuộc scale nhưng pipeline thống nhất vẫn tốt.

**Ưu điểm:** Robust hơn raw scores.  
**Nhược điểm:** Imputed rows có thể kém tin cậy — nên log fail rate.  
**Vì sao chọn:** Thực hành sklearn chuẩn.  
**Nếu hỏi sâu hơn:** Có thể drop rows thiếu thay vì impute khi eval nghiêm ngặt.

---

### Q3.12 — Interpret quyết định?

**Trả lời trực tiếp:**  
Xem từng RAGAS score + feature importance (trees) / coefficients (LR). Kém natural-language rationale hơn LLM-judge.

**Giải thích thêm:** Ví dụ: faithfulness thấp + relevancy cao → nghi hallu dù trông “đúng chủ đề”.

**Ưu điểm:** Có số để giải thích kỹ thuật.  
**Nhược điểm:** User cuối khó hiểu hơn câu `reason` của judge.  
**Cách nói trung lập:** Interpretability mức feature, không mức narrative.  
**Nếu hỏi sâu hơn:** SHAP trên sklearn là extension.

---

### Q3.13 — Khi nào phù hợp production?

**Trả lời trực tiếp:**  
Khi đã dùng RAGAS eval; có labeled data; chấp nhận API cost extract hoặc cache features; muốn decision rẻ sau đó.

**Giải thích thêm:** Không lý tưởng nếu air-gapped hoặc QPS cao mà vẫn extract LLM mỗi request.

**Ưu điểm:** Khớp tổ chức đang đo RAG bằng RAGAS.  
**Nhược điểm:** Đắt nếu naive per-request extract.  
**Cách nói trung lập:** Chọn theo constraint, không theo “primary = luôn deploy”.  
**Nếu hỏi sâu hơn:** Cache theo hash(context, answer); cascade với local model.

---

### Q3.14 — Overall summary merged?

**Trả lời trực tiếp:**  
Overall ~ Acc 0.894 · P 0.932 · R 0.852 · F1 0.890 trên protocol notebook RAGAS (bảng merged summary / best GB).

**Giải thích thêm:** Per-dataset ASQA/MS MARCO/WikiEval đều cao trên protocol đó — nhớ caveatsplit khi so DeBERTa/LLM frozen test.

**Ưu điểm:** Số mạnh trong family sklearn+RAGAS.  
**Nhược điểm:** Không tự động = apples-to-apples với FPR DeBERTa 8.4%.  
**Cách nói trung lập:** Luôn nêu protocol kèm số.  
**Nếu hỏi sâu hơn:** Việc re-eval trên `labeled_merged_test.csv` là ưu tiên siết công bằng.

---

### Q3.15 — Cần bao nhiêu labels?

**Trả lời trực tiếp:**  
Thực nghiệm ~9.8k rows. Sklearn có thể học ít hơn, nhưng chưa có learning curve đầy đủ để biết điểm bão hòa.

**Giải thích thêm:** Paired hallu giúp densify tín hiệu âm.

**Ưu điểm:** Quy mô đủ cho GB/DeBERTa base trong setup này.  
**Nhược điểm:** Domain mới vẫn cần gắn nhãn lại.  
**Cách nói trung lập:** Đủ cho thesis experiments; chưa chứng minh minimum n.  
**Nếu hỏi sâu hơn:** Vẽ F1 vs n_train là thí nghiệm rẻ.

---

### Q3.16 — Feature ablation?

**Trả lời trực tiếp:**  
Code cho phép subset `feature_cols`. Nếu chưa có bảng đầy đủ trong luận văn, nói là hướng có thể chạy — không bịa số.

**Giải thích thêm:** Ablation cho biết metric nào mang tín hiệu.

**Ưu điểm:** Tăng độ sâu khoa học thực nghiệm.  
**Nhược điểm:** Chưa phải trụ results nếu thiếu bảng.  
**Cách nói trung lập:** Supported by code, not necessarily fully reported.  
**Nếu hỏi sâu hơn:** Faithfulness-only vs full triple.

---

### Q3.17 — `context_precision` / `context_recall` có dùng?

**Trả lời trực tiếp:**  
Primary documented trong README/notebook 3.1: ba metrics faithfulness, answer_relevancy, context_relevancy. Bám ba metrics này trừ khi nhóm đã chạy thêm và có số.

**Giải thích thêm:** Một số default list trong code có thể rộng hơn — trả lời theo experiment đã report.

**Ưu điểm khi chỉ 3:** Đủ black-box, khớp serve.  
**Nhược điểm:** Có thể bỏ tín hiệu retrieval chi tiết hơn.  
**Cách nói trung lập:** Consistency giữa docs và runs quan trọng hơn “có càng nhiều metric càng tốt”.  
**Nếu hỏi sâu hơn:** Thêm metric phải kiểm tra missing-at-serve và correlation.

---

### Q3.18 — Khác gì so với chỉ chạy RAGAS evaluation?

**Trả lời trực tiếp:**  
Evaluation = đo hệ offline. Primary method = học *decision policy* accept/reject từ các scores đó lúc serve.

**Giải thích thêm:** Điểm RAGAS đơn lẻ không trả lời “cutoff nào thỏa FPR–recall policy”; classifier + threshold mới là policy.

**Ưu điểm:** Từ đo lường → hành động.  
**Nhược điểm:** Cần labels để học policy.  
**Vì sao là contribution:** Operationalization, không phải tái mô tả RAGAS.  
**Nếu hỏi sâu hơn:** So với tay đặt faithfulness>0.5: learned combiner + multi-baseline study rộng hơn.
