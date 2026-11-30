# Compute cost (median over tasks and seeds, RTX 3070)

train_s = training (or embedding/retrieval preparation) seconds; infer_s_per_1k = seconds to classify 1 000 inputs.

|                                   |   train_s |   infer_s_per_1k |   peak_gpu_mem_gb |
|:----------------------------------|----------:|-----------------:|------------------:|
| e5 + LogReg @ 16                  |       0   |              0.6 |               0.7 |
| e5 + LogReg @ 64                  |       0.1 |              0.6 |               0.7 |
| e5 + LogReg @ 256                 |       0.2 |              0.6 |               0.7 |
| e5 + LogReg @ 1024                |       0.7 |              0.6 |               0.7 |
| BERTurk full FT @ 16              |      26.5 |              0.7 |               2.2 |
| BERTurk full FT @ 64              |      28.2 |              0.7 |               2.3 |
| BERTurk full FT @ 256             |      28.2 |              0.7 |               2.3 |
| BERTurk full FT @ 1024            |      28.2 |              0.7 |               2.4 |
| ICL 16 random @ 16                |       0   |            356.5 |               2.7 |
| ICL 16 random (EN prompt) @ 16    |       0   |            352.2 |               3.2 |
| ICL 16 similar @ 16               |       0.7 |            361.6 |               3.2 |
| ICL 16 similar @ 64               |       0.7 |            323.2 |               3.3 |
| ICL 16 similar @ 256              |       0.8 |            312.3 |               3.4 |
| ICL 16 similar @ 1024             |       1.4 |            316.2 |               3.4 |
| ICL 16 similar (EN prompt) @ 16   |       0.6 |            317.2 |               3.2 |
| ICL 16 similar (EN prompt) @ 64   |       0.7 |            271.3 |               3.2 |
| ICL 16 similar (EN prompt) @ 256  |       0.8 |            274.4 |               3.3 |
| ICL 16 similar (EN prompt) @ 1024 |       1.3 |            271.3 |               3.3 |
| ICL zero-shot @ 0                 |       0   |            144.6 |               2.8 |
| QLoRA (Qwen2.5-3B) @ 16           |     299.6 |             33.2 |               4.8 |
| QLoRA (Qwen2.5-3B) @ 64           |     370.2 |             32.7 |               5.1 |
| QLoRA (Qwen2.5-3B) @ 256          |     339.4 |             31.5 |               4.8 |
| QLoRA (Qwen2.5-3B) @ 1024         |     357.9 |             33.4 |               4.8 |
