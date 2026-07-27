# Counter-Argument Day — Mục lục Q&A chi tiết

**Thesis:** Answer Faithfulness Filtering for RAG  
**Primary:** RAGAS-feature → sklearn  
**Baselines:** LLM-as-judge · DeBERTa · zero-shot NLI · no-filter  
**Ngôn ngữ:** Vietnamese + English technical terms  

Bản trước gộp một file bị quá ngắn ở nhiều câu và lần generate song song bị gián đoạn.  
**Bản đầy đủ đã viết lại** nằm trong thư mục:

## Đọc theo thứ tự

| # | File | Nội dung |
|---|------|----------|
| 1 | [01-problem-pipeline-ragas.md](counter-argument-qa/01-problem-pipeline-ragas.md) | Pitch, problem/scope (Q1.x), pipeline (Q2.x), RAGAS primary (Q3.x) |
| 2 | [02-baselines-data-metrics.md](counter-argument-qa/02-baselines-data-metrics.md) | Baselines (Q4.x), data/labels (Q5.x), metrics/policy (Q6.x) |
| 3 | [03-neural-validity-related-deploy.md](counter-argument-qa/03-neural-validity-related-deploy.md) | DeBERTa/NLI (Q7.x), validity (Q8.x), related work (Q9.x), deploy (Q10.x), limitations L1–L15, future work FW1–FW14 |
| 4 | [04-discussion-flashcards-scenarios.md](counter-argument-qa/04-discussion-flashcards-scenarios.md) | Deep discussion D1–D20, flashcards F1–F40 (trả lời đủ khung), coaching C1–C10, scenarios S1–S3, cheat-sheet |

## Khung mỗi câu trả lời

1. **Trả lời trực tiếp**  
2. **Giải thích thêm**  
3. **Ưu điểm / mặt hợp lý**  
4. **Nhược điểm / giới hạn**  
5. **Vì sao chọn / Cách nói trung lập**  
6. **Nếu hỏi sâu hơn**

Giọng **không bias** “của mình luôn tốt nhất”: mọi method đều có chỗ mạnh/yếu.

## Số liệu neo nhanh

- Frozen test n=**1962** (train 6264 / val 1580), seed 42, base-ID  
- No-filter: FPR **1.0**  
- NLI: P0.889 R0.739 F1 **0.807** FPR **0.093** thr≈0.22  
- DeBERTa: P0.900 R0.749 F1 **0.818** FPR **0.084** thr≈0.62 · accept≈42%  
- LLM-judge: P≈0.940 R≈0.757 F1≈**0.839**  
- RAGAS GB: P0.932 R0.852 F1≈**0.890** — *protocol notebook, khác frozen*  
- North-star: min FPR s.t. recall ≥ **0.70**

## Gợi ý ôn

1. Đọc file 01 (pitch + primary)  
2. File 02 bảng so sánh + data caveats  
3. File 04 scenarios + flashcards  
4. File 03 limitations trước khi gặp giáo sư  

**Lưu ý:** Luôn nhắc protocol mismatch khi so RAGAS vs DeBERTa/LLM trên cùng một câu “ai tốt hơn”.
