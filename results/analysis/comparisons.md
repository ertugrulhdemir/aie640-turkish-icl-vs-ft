# Crossover

| task       | method             |   vs ICL-similar (TR prompt) | vs ICL-similar (EN prompt)   |
|:-----------|:-------------------|-----------------------------:|:-----------------------------|
| massive    | QLoRA (Qwen2.5-3B) |                         1024 | not run                      |
| massive    | BERTurk full FT    |                          256 | not run                      |
| offenseval | QLoRA (Qwen2.5-3B) |                          256 | 1024                         |
| offenseval | BERTurk full FT    |                           16 | 64                           |
| xnli       | QLoRA (Qwen2.5-3B) |                           16 | 256                          |
| xnli       | BERTurk full FT    |                           16 | none ≤ 1024                  |

# Paired comparisons (macro-F1 difference, seeds shared by both methods, test items bootstrapped)

| task       |   budget | comparison                   |   seeds |   diff | 95% CI           | significant   |
|:-----------|---------:|:-----------------------------|--------:|-------:|:-----------------|:--------------|
| massive    |       16 | lora − icl_similar           |       3 | -0.358 | [-0.373, -0.320] | True          |
| massive    |       16 | encoder_ft − icl_similar     |       3 | -0.335 | [-0.351, -0.298] | True          |
| massive    |       16 | lora − encoder_ft            |       3 | -0.023 | [-0.028, -0.018] | True          |
| massive    |       16 | lora − embed_lr              |       3 | -0.042 | [-0.048, -0.036] | True          |
| massive    |       16 | icl_similar − embed_lr       |       5 |  0.303 | [+0.271, +0.316] | True          |
| massive    |       64 | lora − icl_similar           |       3 | -0.258 | [-0.274, -0.228] | True          |
| massive    |       64 | encoder_ft − icl_similar     |       3 | -0.121 | [-0.144, -0.092] | True          |
| massive    |       64 | lora − encoder_ft            |       3 | -0.136 | [-0.150, -0.117] | True          |
| massive    |       64 | lora − embed_lr              |       3 | -0.237 | [-0.253, -0.212] | True          |
| massive    |       64 | icl_similar − embed_lr       |       5 |  0.027 | [+0.002, +0.049] | True          |
| massive    |      256 | lora − icl_similar           |       3 | -0.183 | [-0.207, -0.153] | True          |
| massive    |      256 | encoder_ft − icl_similar     |       3 |  0.104 | [+0.073, +0.133] | True          |
| massive    |      256 | lora − encoder_ft            |       3 | -0.287 | [-0.308, -0.257] | True          |
| massive    |      256 | lora − embed_lr              |       3 | -0.294 | [-0.315, -0.265] | True          |
| massive    |      256 | icl_similar − embed_lr       |       5 | -0.115 | [-0.142, -0.088] | True          |
| massive    |     1024 | lora − icl_similar           |       3 |  0.168 | [+0.140, +0.195] | True          |
| massive    |     1024 | encoder_ft − icl_similar     |       3 |  0.179 | [+0.148, +0.208] | True          |
| massive    |     1024 | lora − encoder_ft            |       3 | -0.011 | [-0.032, +0.014] | False         |
| massive    |     1024 | lora − embed_lr              |       3 | -0.028 | [-0.051, -0.005] | True          |
| massive    |     1024 | icl_similar − embed_lr       |       5 | -0.189 | [-0.216, -0.161] | True          |
| offenseval |       16 | lora − icl_similar           |       3 |  0.013 | [-0.011, +0.036] | False         |
| offenseval |       16 | encoder_ft − icl_similar     |       3 |  0.046 | [+0.024, +0.070] | True          |
| offenseval |       16 | lora − icl_similar_en        |       3 | -0.101 | [-0.133, -0.071] | True          |
| offenseval |       16 | encoder_ft − icl_similar_en  |       3 | -0.067 | [-0.099, -0.036] | True          |
| offenseval |       16 | lora − encoder_ft            |       3 | -0.033 | [-0.058, -0.008] | True          |
| offenseval |       16 | lora − embed_lr              |       3 | -0.016 | [-0.039, +0.005] | False         |
| offenseval |       16 | icl_similar − embed_lr       |       5 | -0.013 | [-0.029, +0.004] | False         |
| offenseval |       16 | icl_similar_en − icl_similar |       3 |  0.114 | [+0.086, +0.140] | True          |
| offenseval |       64 | lora − icl_similar           |       3 |  0.017 | [-0.008, +0.042] | False         |
| offenseval |       64 | encoder_ft − icl_similar     |       3 |  0.146 | [+0.118, +0.171] | True          |
| offenseval |       64 | lora − icl_similar_en        |       3 | -0.084 | [-0.115, -0.053] | True          |
| offenseval |       64 | encoder_ft − icl_similar_en  |       3 |  0.045 | [+0.011, +0.077] | True          |
| offenseval |       64 | lora − encoder_ft            |       3 | -0.128 | [-0.153, -0.103] | True          |
| offenseval |       64 | lora − embed_lr              |       3 | -0.058 | [-0.083, -0.034] | True          |
| offenseval |       64 | icl_similar − embed_lr       |       5 | -0.067 | [-0.088, -0.047] | True          |
| offenseval |       64 | icl_similar_en − icl_similar |       3 |  0.101 | [+0.071, +0.130] | True          |
| offenseval |      256 | lora − icl_similar           |       3 |  0.08  | [+0.055, +0.106] | True          |
| offenseval |      256 | encoder_ft − icl_similar     |       3 |  0.236 | [+0.207, +0.264] | True          |
| offenseval |      256 | lora − icl_similar_en        |       3 | -0.002 | [-0.034, +0.030] | False         |
| offenseval |      256 | encoder_ft − icl_similar_en  |       3 |  0.154 | [+0.120, +0.186] | True          |
| offenseval |      256 | lora − encoder_ft            |       3 | -0.156 | [-0.179, -0.133] | True          |
| offenseval |      256 | lora − embed_lr              |       3 | -0.053 | [-0.076, -0.030] | True          |
| offenseval |      256 | icl_similar − embed_lr       |       5 | -0.11  | [-0.133, -0.088] | True          |
| offenseval |      256 | icl_similar_en − icl_similar |       3 |  0.082 | [+0.052, +0.112] | True          |
| offenseval |     1024 | lora − icl_similar           |       3 |  0.231 | [+0.204, +0.261] | True          |
| offenseval |     1024 | encoder_ft − icl_similar     |       3 |  0.301 | [+0.272, +0.332] | True          |
| offenseval |     1024 | lora − icl_similar_en        |       3 |  0.11  | [+0.077, +0.142] | True          |
| offenseval |     1024 | encoder_ft − icl_similar_en  |       3 |  0.18  | [+0.146, +0.213] | True          |
| offenseval |     1024 | lora − encoder_ft            |       3 | -0.07  | [-0.093, -0.048] | True          |
| offenseval |     1024 | lora − embed_lr              |       3 |  0.069 | [+0.046, +0.093] | True          |
| offenseval |     1024 | icl_similar − embed_lr       |       5 | -0.145 | [-0.168, -0.122] | True          |
| offenseval |     1024 | icl_similar_en − icl_similar |       3 |  0.121 | [+0.094, +0.151] | True          |
| xnli       |       16 | lora − icl_similar           |       3 |  0.138 | [+0.120, +0.154] | True          |
| xnli       |       16 | encoder_ft − icl_similar     |       3 |  0.165 | [+0.144, +0.186] | True          |
| xnli       |       16 | lora − icl_similar_en        |       3 | -0.114 | [-0.133, -0.096] | True          |
| xnli       |       16 | encoder_ft − icl_similar_en  |       3 | -0.087 | [-0.113, -0.062] | True          |
| xnli       |       16 | lora − encoder_ft            |       3 | -0.027 | [-0.049, -0.005] | True          |
| xnli       |       16 | lora − embed_lr              |       3 | -0.107 | [-0.131, -0.084] | True          |
| xnli       |       16 | icl_similar − embed_lr       |       5 | -0.221 | [-0.240, -0.200] | True          |
| xnli       |       16 | icl_similar_en − icl_similar |       3 |  0.252 | [+0.233, +0.271] | True          |
| xnli       |       64 | lora − icl_similar           |       3 |  0.189 | [+0.166, +0.210] | True          |
| xnli       |       64 | encoder_ft − icl_similar     |       3 |  0.106 | [+0.084, +0.128] | True          |
| xnli       |       64 | lora − icl_similar_en        |       3 |  0.006 | [-0.016, +0.030] | False         |
| xnli       |       64 | encoder_ft − icl_similar_en  |       3 | -0.076 | [-0.101, -0.052] | True          |
| xnli       |       64 | lora − encoder_ft            |       3 |  0.083 | [+0.057, +0.107] | True          |
| xnli       |       64 | lora − embed_lr              |       3 | -0.057 | [-0.081, -0.032] | True          |
| xnli       |       64 | icl_similar − embed_lr       |       5 | -0.243 | [-0.265, -0.221] | True          |
| xnli       |       64 | icl_similar_en − icl_similar |       3 |  0.182 | [+0.162, +0.204] | True          |
| xnli       |      256 | lora − icl_similar           |       3 |  0.333 | [+0.308, +0.359] | True          |
| xnli       |      256 | encoder_ft − icl_similar     |       3 |  0.1   | [+0.077, +0.121] | True          |
| xnli       |      256 | lora − icl_similar_en        |       3 |  0.156 | [+0.130, +0.182] | True          |
| xnli       |      256 | encoder_ft − icl_similar_en  |       3 | -0.077 | [-0.104, -0.052] | True          |
| xnli       |      256 | lora − encoder_ft            |       3 |  0.233 | [+0.209, +0.260] | True          |
| xnli       |      256 | lora − embed_lr              |       3 |  0.104 | [+0.077, +0.130] | True          |
| xnli       |      256 | icl_similar − embed_lr       |       5 | -0.233 | [-0.256, -0.210] | True          |
| xnli       |      256 | icl_similar_en − icl_similar |       3 |  0.177 | [+0.156, +0.200] | True          |
| xnli       |     1024 | lora − icl_similar           |       3 |  0.288 | [+0.266, +0.309] | True          |
| xnli       |     1024 | encoder_ft − icl_similar     |       3 |  0.151 | [+0.122, +0.178] | True          |
| xnli       |     1024 | lora − icl_similar_en        |       3 |  0.121 | [+0.099, +0.143] | True          |
| xnli       |     1024 | encoder_ft − icl_similar_en  |       3 | -0.016 | [-0.043, +0.011] | False         |
| xnli       |     1024 | lora − encoder_ft            |       3 |  0.137 | [+0.112, +0.163] | True          |
| xnli       |     1024 | lora − embed_lr              |       3 |  0.025 | [+0.001, +0.049] | True          |
| xnli       |     1024 | icl_similar − embed_lr       |       5 | -0.26  | [-0.282, -0.239] | True          |
| xnli       |     1024 | icl_similar_en − icl_similar |       3 |  0.167 | [+0.145, +0.190] | True          |
