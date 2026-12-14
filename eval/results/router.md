## Router benchmark (93 questions: {'docs': 48, 'sql': 31, 'both': 8, 'general': 6})

| router | accuracy | macro-F1 | latency (ms) |
|---|---|---|---|
| keyword | 0.570 | 0.643 | 0.0 |
| classifier | 0.892 | 0.860 | 10.1 |
| llm | 0.968 | 0.935 | 6024.2 |

**Confusion matrix — keyword** (rows = gold, cols = predicted)

| gold \ pred | sql | docs | both | general |
|---|---|---|---|---|
| sql | 29 | 0 | 2 | 0 |
| docs | 33 | 12 | 3 | 0 |
| both | 0 | 0 | 8 | 0 |
| general | 2 | 0 | 0 | 4 |

**Confusion matrix — classifier** (rows = gold, cols = predicted)

| gold \ pred | sql | docs | both | general |
|---|---|---|---|---|
| sql | 27 | 0 | 4 | 0 |
| docs | 2 | 43 | 3 | 0 |
| both | 0 | 0 | 8 | 0 |
| general | 0 | 1 | 0 | 5 |

**Confusion matrix — llm** (rows = gold, cols = predicted)

| gold \ pred | sql | docs | both | general |
|---|---|---|---|---|
| sql | 31 | 0 | 0 | 0 |
| docs | 0 | 47 | 0 | 1 |
| both | 2 | 0 | 6 | 0 |
| general | 0 | 0 | 0 | 6 |
