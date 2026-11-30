# Ablations (macro-F1, mean over seeds)

## Prompt language (16 random demonstrations)

| task       |   ('bc_macro_f1', 'icl_random') |   ('bc_macro_f1', 'icl_random_en') |   ('macro_f1', 'icl_random') |   ('macro_f1', 'icl_random_en') |
|:-----------|--------------------------------:|-----------------------------------:|-----------------------------:|--------------------------------:|
| massive    |                           0.394 |                              0.259 |                        0.357 |                           0.103 |
| offenseval |                           0.53  |                              0.587 |                        0.328 |                           0.604 |
| xnli       |                           0.341 |                              0.575 |                        0.168 |                           0.417 |

## Demonstration selection at budget 16

| task       |   icl_random |   icl_similar |
|:-----------|-------------:|--------------:|
| massive    |        0.357 |         0.358 |
| offenseval |        0.328 |         0.49  |
| xnli       |        0.168 |         0.175 |

## Batch calibration: gain in macro-F1 (bc − raw)

|                                  |   mean |    min |    max |
|:---------------------------------|-------:|-------:|-------:|
| ('massive', 'icl_random')        |  0.037 | -0.001 |  0.073 |
| ('massive', 'icl_random_en')     |  0.157 |  0.117 |  0.189 |
| ('massive', 'icl_similar')       | -0     | -0.044 |  0.043 |
| ('massive', 'icl_zero')          |  0.102 |  0.102 |  0.102 |
| ('offenseval', 'icl_random')     |  0.203 | -0.015 |  0.386 |
| ('offenseval', 'icl_random_en')  | -0.017 | -0.065 |  0.077 |
| ('offenseval', 'icl_similar')    | -0.037 | -0.07  |  0.088 |
| ('offenseval', 'icl_similar_en') | -0.042 | -0.112 |  0.019 |
| ('offenseval', 'icl_zero')       | -0.044 | -0.044 | -0.044 |
| ('xnli', 'icl_random')           |  0.173 |  0.16  |  0.2   |
| ('xnli', 'icl_random_en')        |  0.158 |  0.127 |  0.193 |
| ('xnli', 'icl_similar')          |  0.12  |  0.066 |  0.189 |
| ('xnli', 'icl_similar_en')       |  0.119 |  0.098 |  0.152 |
| ('xnli', 'icl_zero')             |  0.157 |  0.157 |  0.157 |

## Training schedule (seeds 0–2)

|                                    |   v1: max(100 steps, k epochs) |   v2: 400 steps |
|:-----------------------------------|-------------------------------:|----------------:|
| ('massive', 'encoder_ft', 16)      |                          0.034 |           0.041 |
| ('massive', 'encoder_ft', 64)      |                          0.06  |           0.212 |
| ('massive', 'encoder_ft', 256)     |                          0.034 |           0.518 |
| ('massive', 'encoder_ft', 1024)    |                          0.57  |           0.643 |
| ('massive', 'lora', 16)            |                          0.02  |           0.019 |
| ('massive', 'lora', 64)            |                          0.081 |           0.076 |
| ('massive', 'lora', 256)           |                          0.164 |           0.231 |
| ('massive', 'lora', 1024)          |                          0.632 |           0.632 |
| ('offenseval', 'encoder_ft', 16)   |                          0.511 |           0.503 |
| ('offenseval', 'encoder_ft', 64)   |                          0.613 |           0.643 |
| ('offenseval', 'encoder_ft', 256)  |                          0.715 |           0.714 |
| ('offenseval', 'encoder_ft', 1024) |                          0.759 |           0.763 |
| ('offenseval', 'lora', 16)         |                          0.45  |           0.47  |
| ('offenseval', 'lora', 64)         |                          0.543 |           0.515 |
| ('offenseval', 'lora', 256)        |                          0.585 |           0.558 |
| ('offenseval', 'lora', 1024)       |                          0.683 |           0.693 |
| ('xnli', 'encoder_ft', 16)         |                          0.332 |           0.34  |
| ('xnli', 'encoder_ft', 64)         |                          0.34  |           0.347 |
| ('xnli', 'encoder_ft', 256)        |                          0.356 |           0.349 |
| ('xnli', 'encoder_ft', 1024)       |                          0.391 |           0.4   |
| ('xnli', 'lora', 16)               |                          0.259 |           0.313 |
| ('xnli', 'lora', 64)               |                          0.373 |           0.43  |
| ('xnli', 'lora', 256)              |                          0.399 |           0.582 |
| ('xnli', 'lora', 1024)             |                          0.69  |           0.536 |
