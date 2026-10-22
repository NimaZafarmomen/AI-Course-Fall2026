# Baseline results

Generated from completed model outputs. Values are fractions (0–1).
Classification accuracy is shared across the two box-prompt rows; box-presence accuracy is a separate measure.

| Model | Prompt | Bin | n | Classification accuracy | Box-presence accuracy | mIoU (smoke positives) | Strict-schema mIoU |
|---|---|---|---:|---:|---:|---:|---:|
| Qwen2.5-VL-3B-Instruct | smokebench | Overall | 500 | 0.7740 | 0.6180 | 0.0784 | 0.0784 |
| Qwen2.5-VL-3B-Instruct | smokebench | Very Small | 50 | 0.4400 | 0.0200 | 0.0054 | 0.0054 |
| Qwen2.5-VL-3B-Instruct | smokebench | Small | 50 | 0.6000 | 0.1000 | 0.0093 | 0.0093 |
| Qwen2.5-VL-3B-Instruct | smokebench | Medium | 50 | 0.7000 | 0.2800 | 0.0938 | 0.0938 |
| Qwen2.5-VL-3B-Instruct | smokebench | Large | 50 | 0.7400 | 0.2400 | 0.1132 | 0.1132 |
| Qwen2.5-VL-3B-Instruct | smokebench | Very Large | 50 | 0.9200 | 0.5800 | 0.1702 | 0.1702 |
| Qwen2.5-VL-3B-Instruct | smokebench | No smoke | 250 | 0.8680 | 0.9920 | — | — |
| Qwen2.5-VL-3B-Instruct | native | Overall | 500 | 0.7740 | 0.7840 | 0.1406 | 0.1406 |
| Qwen2.5-VL-3B-Instruct | native | Very Small | 50 | 0.4400 | 0.2600 | 0.0198 | 0.0198 |
| Qwen2.5-VL-3B-Instruct | native | Small | 50 | 0.6000 | 0.5800 | 0.0739 | 0.0739 |
| Qwen2.5-VL-3B-Instruct | native | Medium | 50 | 0.7000 | 0.6800 | 0.1975 | 0.1975 |
| Qwen2.5-VL-3B-Instruct | native | Large | 50 | 0.7400 | 0.7200 | 0.2098 | 0.2098 |
| Qwen2.5-VL-3B-Instruct | native | Very Large | 50 | 0.9200 | 0.9200 | 0.2018 | 0.2018 |
| Qwen2.5-VL-3B-Instruct | native | No smoke | 250 | 0.8680 | 0.9360 | — | — |
| Qwen2.5-VL-7B-Instruct | smokebench | Overall | 500 | 0.7500 | 0.8020 | 0.1455 | 0.1455 |
| Qwen2.5-VL-7B-Instruct | smokebench | Very Small | 50 | 0.1800 | 0.3400 | 0.0747 | 0.0747 |
| Qwen2.5-VL-7B-Instruct | smokebench | Small | 50 | 0.4800 | 0.5200 | 0.1249 | 0.1249 |
| Qwen2.5-VL-7B-Instruct | smokebench | Medium | 50 | 0.6000 | 0.6400 | 0.1679 | 0.1679 |
| Qwen2.5-VL-7B-Instruct | smokebench | Large | 50 | 0.5400 | 0.7200 | 0.2033 | 0.2033 |
| Qwen2.5-VL-7B-Instruct | smokebench | Very Large | 50 | 0.7000 | 0.8600 | 0.1566 | 0.1566 |
| Qwen2.5-VL-7B-Instruct | smokebench | No smoke | 250 | 1.0000 | 0.9880 | — | — |
| Qwen2.5-VL-7B-Instruct | native | Overall | 500 | 0.7500 | 0.7960 | 0.1395 | 0.1395 |
| Qwen2.5-VL-7B-Instruct | native | Very Small | 50 | 0.1800 | 0.3200 | 0.0617 | 0.0617 |
| Qwen2.5-VL-7B-Instruct | native | Small | 50 | 0.4800 | 0.5600 | 0.1555 | 0.1555 |
| Qwen2.5-VL-7B-Instruct | native | Medium | 50 | 0.6000 | 0.6600 | 0.1606 | 0.1606 |
| Qwen2.5-VL-7B-Instruct | native | Large | 50 | 0.5400 | 0.6400 | 0.1949 | 0.1949 |
| Qwen2.5-VL-7B-Instruct | native | Very Large | 50 | 0.7000 | 0.8200 | 0.1246 | 0.1246 |
| Qwen2.5-VL-7B-Instruct | native | No smoke | 250 | 1.0000 | 0.9920 | — | — |
