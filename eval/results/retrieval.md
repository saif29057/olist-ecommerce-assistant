## Retrieval benchmark (48 questions, 52 relevant passages)

| retriever | recall@1 | recall@3 | recall@5 | mrr | ndcg@5 | hit@3 | latency_ms |
|---|---|---|---|---|---|---|---|
| bm25 | 0.594 | 0.781 | 0.927 | 0.734 | 0.776 | 0.792 | 0.3 |
| tfidf | 0.625 | 0.885 | 0.938 | 0.770 | 0.803 | 0.917 | 0.7 |
| dense | 0.615 | 0.865 | 0.906 | 0.765 | 0.791 | 0.875 | 14.3 |
| hybrid(bm25+tfidf) | 0.698 | 0.885 | 0.948 | 0.813 | 0.842 | 0.917 | 0.8 |
| hybrid(bm25+dense) | 0.729 | 0.917 | 0.969 | 0.854 | 0.878 | 0.938 | 15.6 |
