## Retrieval benchmark (48 questions, 52 relevant passages)

| retriever | recall@1 | recall@3 | recall@5 | mrr | ndcg@5 | hit@3 | latency_ms |
|---|---|---|---|---|---|---|---|
| bm25 | 0.594 | 0.781 | 0.927 | 0.734 | 0.776 | 0.792 | 0.1 |
| tfidf | 0.625 | 0.885 | 0.938 | 0.770 | 0.803 | 0.917 | 0.5 |
| hybrid(bm25+tfidf) | 0.698 | 0.885 | 0.948 | 0.813 | 0.842 | 0.917 | 0.6 |
