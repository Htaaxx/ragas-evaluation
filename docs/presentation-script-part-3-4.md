# Script thuyết trình — Phần 3 & 4 (theo `main.pdf`)

**Đề tài:** Improving the Reliability of Retrieval-Augmented Generation through Answer Filtering Method  
**Phạm vi thuyết trình:** Phần 3 — Proposed Method (slide 8–11) và Phần 4 — Experiments (slide 12–17)  
**Thời lượng mỗi slide:** khoảng **40 giây – 1 phút**  
**Ngôn ngữ:** tiếng Việt; thuật ngữ kỹ thuật kèm bản tiếng Anh trong ngoặc, ví dụ: **hậu kỳ (post-hoc)**

---

## Cách dùng script

- Đọc tự nhiên; không cần thuộc lòng từng chữ.
- Khi luyện, nhắm **~45–55 giây**/slide nội dung; chừa vài giây nhìn slide/bảng.
- Slide **diagram** (10, 11): vừa nói vừa **chỉ tay theo mũi tên** trên hình.
- Slide **bảng số** (14, 15): chỉ nêu số headline; không đọc hết từng ô.
- Nếu bị cắt giờ: giữ **9, 13, 14, 15**; rút ngắn 10, 11, 16, 17.

### Bảng thuật ngữ hay gặp (gloss)

| Tiếng Việt | English |
|------------|---------|
| hậu kỳ | post-hoc |
| thời gian thực | real-time |
| đặc trưng / vector đặc trưng | feature / feature vector |
| bộ phân loại | classifier |
| có giám sát | supervised |
| không tham chiếu / không cần đáp án vàng | reference-free / no gold answer |
| hộp đen | black-box |
| ảo giác / bịa thông tin | hallucination |
| được bằng chứng hỗ trợ / bám ngữ cảnh | grounded / faithful to context |
| chấp nhận / từ chối | accept / reject |
| ngữ cảnh đã truy hồi | retrieved context |
| đường ống xử lý | pipeline |
| độ chính xác / độ phủ / điểm F1 | precision / recall / F1-score |
| đường cong ROC – diện tích dưới đường | ROC-AUC |
| đường biên quyết định | decision boundary |
| tổng quát hóa | generalization |
| tập dữ liệu chuẩn | benchmark dataset |
| đường cơ sở | baseline |
| cân bằng lớp | class-balanced |
| tín hiệu bổ trợ | complementary signals |
| trích đặc trưng | feature extraction |
| huấn luyện / suy luận | training / inference |

### Ký hiệu dùng trong script (đọc dễ, không dùng LaTeX)

| Ký hiệu | Nghĩa |
|---------|--------|
| **q** | câu hỏi (question) |
| **C** | ngữ cảnh đã truy hồi (retrieved context) |
| **â** | câu trả lời sinh ra (generated answer) |
| **x = [F, AR, CR]** | vector đặc trưng RAGAS |
| **F / AR / CR** | Faithfulness / Answer Relevancy / Context Relevancy |
| **f(x)** | bộ phân loại (classifier) |
| **ŷ** | nhãn dự đoán: 1 = Accept, 0 = Reject |
| **y** | nhãn thật (ground-truth label) |

---

# PHẦN 3 — PROPOSED METHOD

*(Phương pháp đề xuất)*

## Slide 8 — Table of contents (~25–40s)

Tiếp theo là **Phần 3: Proposed Method** (phương pháp đề xuất).

Ở phần Related Works, chúng em đã thấy hai hướng phổ biến — **DeBERTa-NLI** và **LLM-as-a-Judge** — cùng bộ đánh giá **RAGAS** với ba metric chính: Faithfulness, Answer Relevancy và Context Relevancy.

Phần này sẽ trả lời câu hỏi: *làm sao đưa các tín hiệu RAGAS vào một lớp lọc Accept/Reject có thể huấn luyện và triển khai?* Chúng em trình bày công thức bài toán, rồi hai sơ đồ: **Generation & Feature Extraction**, và **Training & Prediction**.

---

## Slide 9 — Filter Model Formulation (~55–70s)

### Mục tiêu slide

Nói rõ: **đầu vào là gì → đặc trưng là gì → đầu ra Accept/Reject thế nào**.

### Script

Slide này phát biểu **bài toán lọc** dưới dạng **phân loại nhị phân có giám sát (supervised binary classification)**.

**Mục tiêu (Goal):** phát hiện câu trả lời có đủ tin cậy về mặt thực tế *(factual reliability)* **trước khi** trả về cho người dùng — tức gắn một lớp **Answer Filtering** vào cuối pipeline RAG.

**Đầu vào (Input)** mỗi mẫu là bộ ba:

```text
(q, C, â)
```

- **q**: **câu hỏi (question)** của người dùng
- **C**: **ngữ cảnh đã truy hồi (retrieved context)**
- **â**: **câu trả lời do generator sinh ra (generated answer)**

Từ bộ ba này, hệ thống **không** đưa nguyên văn vào một LLM để chấm điểm một lần rồi thôi. Thay vào đó, chúng em tính ba metric RAGAS — đã giới thiệu ở phần trước — và xếp thành **vector đặc trưng (feature vector)**:

```text
x = [F, AR, CR]^T
```

Trong đó:

| Ký hiệu | Tên | Ý nghĩa ngắn | Vai trò trong lọc |
|---------|-----|--------------|-------------------|
| **F** | Faithfulness | Tỷ lệ claim trong **â** được **C** hỗ trợ | Bắt hallucination / unsupported |
| **AR** | Answer Relevancy | **â** có trả đúng trọng tâm **q** không | Tránh câu “bám context nhưng lạc đề” |
| **CR** | Context Relevancy | Phần **C** có liên quan **q** không | Bổ sung tín hiệu chất lượng ngữ cảnh |

Ba metric này **không cần đáp án vàng (reference-free)** lúc suy luận → phù hợp bộ lọc **hộp đen (black-box)** khi serve.

**Dự đoán (Prediction):** vector **x** đưa vào **bộ phân loại có giám sát (supervised classifier)** **f**:

```text
f(x) → ŷ ∈ {0, 1}
```

- **ŷ = 1**: **Accept** — đủ tin cậy để trả user
- **ŷ = 0**: **Reject** — nguy cơ hallucination hoặc không được evidence hỗ trợ

**Ý chính cần nhớ:** RAGAS vốn dùng để đánh giá **hậu kỳ (post-hoc)**; ở đây chúng em **tái sử dụng** ba điểm số đó thành feature cho quyết định Accept/Reject gần **thời gian thực (real-time)**.

---

## Slide 10 — Proposed Framework: Generation & Feature Extraction (~55–75s)

> Slide này là **sơ đồ**. Hãy chỉ lần lượt từng khối khi nói.

### Mục tiêu slide

Giải thích **nhánh trái / nửa trên của framework**: từ dữ liệu → RAG sinh câu trả lời → trích feature RAGAS.  
*(Chưa train classifier ở slide này.)*

### Flow cần kể (theo thứ tự mũi tên)

```text
[Dataset QA]
    → retrieve (truy hồi ngữ cảnh C)
    → generate (sinh câu trả lời â)
    → có bộ ba (q, C, â)
    → RAGAS scoring
         • Faithfulness      → F
         • Answer Relevancy  → AR
         • Context Relevancy → CR
    → ghép thành vector x = [F, AR, CR]^T
    → (kèm nhãn Accept/Reject nếu đang xây tập train)
```

### Script chi tiết từng khối

Slide này mô tả giai đoạn **Generation & Feature Extraction** — tạo dữ liệu và trích đặc trưng.

**Khối 1 — Nguồn dữ liệu.**  
Chúng em xuất phát từ các tập QA như ASQA, MS MARCO, WikiEval. Mỗi mẫu có câu hỏi; hệ thống RAG sẽ truy hồi ngữ cảnh và sinh câu trả lời.

**Khối 2 — Pipeline RAG.**

- **Retrieve:** lấy các đoạn văn liên quan → được **C**.
- **Generate:** mô hình sinh **â** dựa trên **q** và **C**.

Sau bước này, mọi mẫu đều có dạng **(q, C, â)**.  
Giả định nghiên cứu: **retrieval được coi là đúng** *(retrieval assumed correct)* — bộ lọc tập trung kiểm tra câu trả lời có **faithful** với context không, chứ không tối ưu lại retriever.

**Khối 3 — RAGAS Feature Extraction.**  
Module trích feature (`RagasFeatureExtractor` + wrapper RAGAS) nhận **(q, C, â)** và tính:

1. **Faithfulness (F):** tách answer thành các claim, đối chiếu từng claim với context → tỷ lệ claim được hỗ trợ.
2. **Answer Relevancy (AR):** từ answer sinh lại các câu hỏi giả định, so embedding với **q** gốc → độ liên quan câu trả lời.
3. **Context Relevancy (CR):** đo phần context thực sự hữu ích để trả lời **q**.

Trong thí nghiệm, bước này dùng LLM/embeddings (ví dụ `gpt-4o-mini` + `text-embedding-3-small`, temperature = 0). Chúng em **không** dùng các metric cần gold như answer_correctness lúc serve.

**Khối 4 — Đầu ra của slide này.**  
Ba số **F, AR, CR** được ghép thành vector **x**. Nếu đang xây benchmark, mỗi vector còn gắn nhãn Accept/Reject.  
**Quan trọng:** đến đây hệ thống mới có **feature**, **chưa** quyết định Accept/Reject. Việc train và suy luận nằm ở slide tiếp theo.

---

## Slide 11 — Proposed Framework: Training & Prediction (~55–75s)

> Tiếp tục chỉ tay theo sơ đồ: nhánh **Training** rồi nhánh **Prediction / Inference**.

### Mục tiêu slide

Nối feature → học classifier → dùng classifier để lọc câu trả lời mới.

### Flow cần kể

```text
[TRAINING]
  feature x + nhãn y
      → train nhiều ML classifiers
         (LogReg, RF, GB, HistGB, ExtraTrees, XGBoost, …)
      → chọn mô hình tốt nhất (theo F1 / Accuracy)
      → lưu checkpoint f*

[PREDICTION / INFERENCE]
  câu trả lời mới (q, C, â)
      → trích lại x = [F, AR, CR]
      → f*(x) → ŷ
      → ŷ = 1: Accept  |  ŷ = 0: Reject
      → chỉ trả user những câu Accept
```

### Script chi tiết từng khối

Slide này là nửa còn lại của framework: **Training & Prediction**.

**Nhánh Training (huấn luyện).**  
Đầu vào là các vector **x = [F, AR, CR]** đã trích ở bước trước, kèm nhãn **y ∈ {0, 1}**.  
Module `RagasFilterTrainer` huấn luyện nhiều **bộ phân loại cổ điển (classical ML classifiers)** trên cùng feature:

- Logistic Regression — baseline tuyến tính
- Random Forest, Extra Trees — ensemble cây
- Gradient Boosting, HistGradientBoosting, XGBoost — boosting

Mô hình được so trên tập hold-out; chọn mô hình tốt nhất (trong thí nghiệm là **Gradient Boosting**) và lưu checkpoint (`.joblib`).  
Ý tưởng: để **machine learning học đường biên quyết định (decision boundary)** trên không gian 3 chiều **(F, AR, CR)**, thay vì tự đặt ngưỡng thủ công cho từng metric.

**Nhánh Prediction (suy luận).**  
Khi có câu trả lời mới từ RAG:

1. Trích lại feature RAGAS → vector **x** mới.
2. Nạp classifier đã train (`RagasFilter`).
3. Tính **ŷ = f(x)**, kèm **độ tin cậy (confidence)** nếu có xác suất.
4. **Accept** thì trả user; **Reject** thì chặn / báo không đủ tin cậy.

**Chốt Phần 3:**  
Toàn bộ phương pháp đề xuất là một **lớp lọc cuối pipeline**:

```text
retrieve → generate → RAGAS features → ML classifier → Accept / Reject
```

Khác baseline DeBERTa (đọc thẳng text context–answer) và LLM-as-a-Judge (chấm bằng LLM): đề xuất dùng **feature có cấu trúc + classifier nhẹ**, tận dụng tín hiệu đa chiều của RAGAS.

---

# PHẦN 4 — EXPERIMENTS

*(Thực nghiệm)*

## Slide 12 — Table of contents (~25–40s)

Sang **Phần 4: Experiments**.

Chúng em trình bày lần lượt: **benchmark có nhãn** cho Answer Filtering; **chọn mô hình ML** trên feature RAGAS; **so sánh** với DeBERTa-NLI và LLM-as-a-Judge; **phân tích độ ổn định**; rồi **thảo luận** theo từng dataset và vai trò của feature RAGAS.

---

## Slide 13 — Benchmark Answer Filtering Dataset (~50–65s)

### Mục tiêu slide

Nhấn mạnh đây là **đóng góp dữ liệu**, không chỉ “lấy dataset có sẵn rồi chạy model”.

### Script

Đóng góp thực nghiệm quan trọng đầu tiên là xây **bộ dữ liệu chuẩn có nhãn (labeled benchmark)** riêng cho bài toán Answer Filtering **có giám sát (supervised)**.

**Quy mô:**

- Tổng **9.806 mẫu**
- **Cân bằng lớp (class-balanced):** 50% Accept (4.903) và 50% Reject (4.903)

**Nguồn:** gộp từ ASQA, MS MARCO và WikiEval — đủ đa dạng từ câu trả lời ngắn đến long-form. Mỗi mẫu gồm câu hỏi, ngữ cảnh, câu trả lời, nhãn Accept/Reject và tên dataset. Các cặp **hallucination** được tạo có kiểm soát để đối xứng với câu đúng.

**Vì sao cần benchmark này?**  
Không có nhãn Accept/Reject thì không train được classifier trên feature RAGAS, cũng khó so công bằng các bộ lọc. Bộ dữ liệu này vừa phục vụ **huấn luyện**, vừa là **chuẩn đo (evaluation protocol)** thống nhất cho đề xuất và các baseline.

---

## Slide 14 — Machine Learning Model Selection (~55–70s)

### Mục tiêu slide

Trả lời: *trên cùng feature RAGAS, classifier nào tốt nhất?*

### Script

Sau khi có feature **[F, AR, CR]**, chúng em so nhiều mô hình ML trên cùng protocol.

Nhìn bảng: nhóm **tree/boosting** vượt rõ **Logistic Regression**. Điều này gợi ý quan hệ giữa các metric RAGAS và nhãn **không hoàn toàn tuyến tính (non-linear)** — cần mô hình học được tương tác giữa F, AR và CR.

**Gradient Boosting** tốt nhất tổng thể:

| Metric | Giá trị | Cách nói trên sân |
|--------|---------|-------------------|
| Accuracy | **0,8943** | đúng khoảng 89% quyết định |
| Precision | **0,9317** | khi Accept thì khá chắc là đúng |
| Recall | **0,8521** | vẫn giữ được ~85% câu đúng |
| F1-score | **0,8901** | cân bằng P–R tốt nhất |
| ROC-AUC | **0,9540** | khả năng phân biệt hallucination rất mạnh |

XGBoost và HistGradientBoosting sát phía sau; Extra Trees / Random Forest kém hơn một bậc; Logistic Regression thấp nhất (Acc ≈ 0,82).

**Kết luận slide:** chọn **Gradient Boosting** làm **primary filter** — nhẹ, ổn định, Precision cao giúp hạn chế chấp nhận hallucination, Recall vẫn ở mức chấp nhận được.

---

## Slide 15 — Comparison of Filtering Approaches (~60–75s)

### Mục tiêu slide

So đề xuất với hai baseline đã nêu ở Related Works; nêu **Overall** trước, rồi 1–2 nhận xét theo dataset.

### Ba phương pháp đang so

| Method | Cách hoạt động ngắn |
|--------|---------------------|
| **DeBERTa + NLI** | Đưa `(context, answer)` vào mô hình NLI / DeBERTa → Accept/Reject |
| **LLM-as-a-Judge** | LLM đọc query/context/answer và chấm faithfulness → Accept/Reject |
| **RAGAS Filter** *(đề xuất)* | RAGAS → **[F, AR, CR]** → Gradient Boosting → Accept/Reject |

### Script

Chúng em so trên cùng bài toán lọc, báo cáo Overall rồi theo từng dataset.

**Overall — số cần nhớ:**

| Method | Accuracy | F1 | Nhận xét nói miệng |
|--------|----------|-----|---------------------|
| DeBERTa + NLI | 0,8323 | 0,8177 | Precision khá nhưng Recall thấp (~0,75) |
| LLM-as-a-Judge | 0,8541 | 0,8390 | Precision rất cao (~0,94) nhưng Recall thấp → hay **loại nhầm câu đúng (false reject)** |
| **RAGAS Filter** | **0,8943** | **0,8901** | **Best overall**; P≈0,93 và R≈0,85 cân bằng hơn |

**Theo dataset (chỉ nêu ý, không đọc hết bảng):**

- **MS MARCO:** cả ba đều mạnh; RAGAS dẫn đầu (Acc ≈ 0,94) — câu ngắn, evidence tập trung, dễ kiểm chứng.
- **ASQA:** khó nhất (long-form, nhiều nguồn); RAGAS vẫn dẫn Acc/F1 so với hai baseline.
- **WikiEval:** tập nhỏ; RAGAS ngang LLM Judge về Accuracy (~0,91), vẫn tốt hơn DeBERTa rõ rệt.

**Ba thông điệp cuối slide:**

1. **Best overall** — Acc và F1 cao nhất.
2. **LLM Judge** — Precision cao nhưng Recall thấp.
3. **RAGAS Filter** — trade-off Precision–Recall tốt hơn cho bài toán lọc tin cậy.

---

## Slide 16 — Stability Analysis (~45–60s)

### Mục tiêu slide

Chứng minh kết quả **không phải may mắn một lần chạy**.

### Script

Ngoài điểm số trung bình, chúng em kiểm tra **độ ổn định qua nhiều lần chạy (stability across repeated runs)**.

Trên **Overall**, cả LLM Judge và phương pháp đề xuất đều biến thiên rất nhỏ — cỡ khoảng **0,001**. ASQA và MS MARCO cũng dao động thấp; **WikiEval** dao động lớn nhất vì số mẫu nhỏ, nên mỗi lần sai vài mẫu đã làm tỷ lệ thay đổi mạnh.

**Ba ý chốt:**

1. **Highly stable** — cả hai phương pháp đều ổn định.
2. **Dataset effect** — WikiEval nhiễu nhiều hơn do quy mô.
3. **Robust performance** — đề xuất **duy trì lợi thế** so với LLM Judge qua các lần chạy, không chỉ thắng ở một seed hay một lần gọi API.

---

## Slide 17 — Discussion (~55–70s)

### Mục tiêu slide

Giải thích *vì sao* số liệu lại như vậy; chốt thông điệp Phần 4.

### Script

Cuối phần thực nghiệm là phần **Discussion**.

**Về hiệu năng theo dataset:**

- **MS MARCO** — tốt nhất: câu trả lời ngắn, bằng chứng tập trung → tín hiệu Faithfulness/Relevancy rõ.
- **WikiEval** — vẫn generalize tốt dù phân phối khác.
- **ASQA** — thách thức nhất: long-form và evidence đa nguồn → khó hơn cho mọi bộ lọc, kể cả đề xuất.

**Về hiệu quả của feature RAGAS:**

- Đạt Accuracy và F1 **cao nhất tổng thể** trong các phương pháp so sánh.
- Nhiều metric tạo **tín hiệu bổ trợ (complementary signals)** → **đường biên quyết định (decision boundary)** giàu thông tin hơn chỉ dùng NLI hoặc chỉ dùng LLM Judge.
- Trade-off thực tế tốt: **Precision 93,17%** và **Recall 85,21%**.

**Câu chốt:** Framework đề xuất **tổng quát hóa ổn định** trên các benchmark QA khác nhau nhờ tận dụng các metric RAGAS bổ trợ nhau cho lọc câu trả lời tin cậy.

---

## Câu chuyển tiếp sang Phần 5 — Conclusions (~20–30s)

Tóm lại trước khi sang kết luận:

1. Chúng em xây **benchmark** 9.806 mẫu cân bằng cho Answer Filtering.
2. **Tái sử dụng RAGAS** từ đánh giá **hậu kỳ (post-hoc)** thành feature cho lọc **thời gian thực (real-time)**.
3. **Gradient Boosting** trên **[F, AR, CR]** vượt DeBERTa-NLI và LLM-as-a-Judge với Accuracy **89,43%** và F1 **89,01%**.

Tiếp theo là phần Conclusions và hướng phát triển — ví dụ self-correcting RAG khi bị Reject.

---

# Phụ lục A — Sơ đồ tóm tắt để nhớ khi đứng thuyết trình

## A1. Công thức một dòng (Slide 9)

```text
(q, C, â)  --RAGAS-->  x = [F, AR, CR]  --f(·)-->  Accept / Reject
```

## A2. Hai slide framework (10 + 11)

| Slide | Nửa framework | Câu hỏi cần trả lời khi nói |
|-------|---------------|-----------------------------|
| 10 | Generation & Feature Extraction | Feature lấy từ đâu? Ai tính F/AR/CR? |
| 11 | Training & Prediction | Ai học từ feature? Lúc serve quyết định thế nào? |

## A3. Ba phương pháp trên slide so sánh (15)

```text
DeBERTa+NLI:     (C, â) text     → neural NLI     → ŷ
LLM Judge:       (q, C, â)       → LLM prompt     → ŷ
RAGAS Filter:    (q, C, â)       → [F,AR,CR] → GB → ŷ   ★ đề xuất
```

## A4. Số “neo” nên thuộc

| Hạng mục | Số |
|----------|-----|
| Benchmark size | 9.806 (50/50) |
| Best model | Gradient Boosting |
| Acc / P / R / F1 / AUC | 0,8943 / 0,9317 / 0,8521 / 0,8901 / 0,9540 |
| Overall vs Judge F1 | 0,8901 vs 0,8390 |
| Stability Overall | ≈ 0,001 |

---

# Phụ lục B — Nếu hội đồng hỏi sâu (khớp code)

| Câu hỏi | Trả lời ngắn |
|---------|----------------|
| Có cần gold lúc serve? | Không. Chỉ dùng F, AR, CR *(reference-free)*. |
| F / AR / CR tính thế nào? | RAGAS trên `(q, C, â)`; LLM/embeddings trong bước extract. |
| Classifier nằm đâu? | Train: `ragas_filter_trainer.py`; suy luận: `ragas_filter.py`. |
| DeBERTa khác gì? | DeBERTa đọc thẳng `(context, answer)` kiểu NLI; không qua vector RAGAS. |
| LLM Judge khác gì? | LLM chấm trực tiếp; Precision cao, Recall thấp, tốn chi phí/API. |
| Vì sao không chỉ threshold thủ công trên F? | Một metric dễ lệch; ba metric + ML học được tương tác và đường biên tốt hơn. |
| Retrieval sai thì sao? | Ngoài phạm vi chính; giả định retrieval đúng. CR có một phần tín hiệu liên quan context nhưng thesis không tối ưu retriever. |

---

# Phụ lục C — Thời lượng ước lượng

| Nhóm | Slide | Thời gian gợi ý |
|------|-------|-----------------|
| TOC P3 | 8 | ~30s |
| Method | 9–11 | ~3–3,5 phút |
| TOC P4 | 12 | ~30s |
| Experiments | 13–17 | ~5–6 phút |
| **Tổng P3 + P4** | **8–17** | **~9–11 phút** |

---

*File cập nhật theo slide `main.pdf` (20 slides). Dùng để ôn thuyết trình Phần 3–4. Công thức viết bằng Unicode/plain text, không dùng LaTeX.*
