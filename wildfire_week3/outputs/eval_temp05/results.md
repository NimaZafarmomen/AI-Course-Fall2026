# Baseline results

Generated from completed model outputs. Values are fractions (0–1).
Classification accuracy is shared across the two box-prompt rows; box-presence accuracy is a separate measure.

| Model | Prompt | Bin | n | Classification accuracy | Box-presence accuracy | mIoU (smoke positives) | Strict-schema mIoU |
|---|---|---|---:|---:|---:|---:|---:|
| Qwen2.5-VL-3B-Instruct | smokebench | Overall | 500 | 0.7480 | 0.6180 | 0.0672 | 0.0646 |
| Qwen2.5-VL-3B-Instruct | smokebench | Very Small | 50 | 0.4800 | 0.0200 | 0.0050 | 0.0050 |
| Qwen2.5-VL-3B-Instruct | smokebench | Small | 50 | 0.5600 | 0.1600 | 0.0246 | 0.0217 |
| Qwen2.5-VL-3B-Instruct | smokebench | Medium | 50 | 0.7400 | 0.2600 | 0.0788 | 0.0788 |
| Qwen2.5-VL-3B-Instruct | smokebench | Large | 50 | 0.7600 | 0.2600 | 0.0683 | 0.0671 |
| Qwen2.5-VL-3B-Instruct | smokebench | Very Large | 50 | 0.8800 | 0.5200 | 0.1595 | 0.1502 |
| Qwen2.5-VL-3B-Instruct | smokebench | No smoke | 250 | 0.8120 | 0.9920 | — | — |
| Qwen2.5-VL-3B-Instruct | native | Overall | 500 | 0.7480 | 0.7880 | 0.1413 | 0.1413 |
| Qwen2.5-VL-3B-Instruct | native | Very Small | 50 | 0.4800 | 0.3800 | 0.0239 | 0.0239 |
| Qwen2.5-VL-3B-Instruct | native | Small | 50 | 0.5600 | 0.5400 | 0.0878 | 0.0878 |
| Qwen2.5-VL-3B-Instruct | native | Medium | 50 | 0.7400 | 0.6800 | 0.1811 | 0.1811 |
| Qwen2.5-VL-3B-Instruct | native | Large | 50 | 0.7600 | 0.7000 | 0.2178 | 0.2178 |
| Qwen2.5-VL-3B-Instruct | native | Very Large | 50 | 0.8800 | 0.9200 | 0.1958 | 0.1958 |
| Qwen2.5-VL-3B-Instruct | native | No smoke | 250 | 0.8120 | 0.9320 | — | — |
| Qwen2.5-VL-7B-Instruct | smokebench | Overall | 500 | 0.7540 | 0.7840 | 0.1404 | 0.1404 |
| Qwen2.5-VL-7B-Instruct | smokebench | Very Small | 50 | 0.2400 | 0.2600 | 0.0750 | 0.0750 |
| Qwen2.5-VL-7B-Instruct | smokebench | Small | 50 | 0.4600 | 0.5200 | 0.0860 | 0.0860 |
| Qwen2.5-VL-7B-Instruct | smokebench | Medium | 50 | 0.5800 | 0.6200 | 0.1638 | 0.1638 |
| Qwen2.5-VL-7B-Instruct | smokebench | Large | 50 | 0.5800 | 0.7000 | 0.2049 | 0.2049 |
| Qwen2.5-VL-7B-Instruct | smokebench | Very Large | 50 | 0.6800 | 0.8200 | 0.1724 | 0.1724 |
| Qwen2.5-VL-7B-Instruct | smokebench | No smoke | 250 | 1.0000 | 0.9840 | — | — |
| Qwen2.5-VL-7B-Instruct | native | Overall | 500 | 0.7540 | 0.7720 | 0.1378 | 0.1378 |
| Qwen2.5-VL-7B-Instruct | native | Very Small | 50 | 0.2400 | 0.3400 | 0.0752 | 0.0752 |
| Qwen2.5-VL-7B-Instruct | native | Small | 50 | 0.4600 | 0.5800 | 0.1388 | 0.1388 |
| Qwen2.5-VL-7B-Instruct | native | Medium | 50 | 0.5800 | 0.6600 | 0.1686 | 0.1686 |
| Qwen2.5-VL-7B-Instruct | native | Large | 50 | 0.5800 | 0.6600 | 0.1769 | 0.1769 |
| Qwen2.5-VL-7B-Instruct | native | Very Large | 50 | 0.6800 | 0.8000 | 0.1296 | 0.1296 |
| Qwen2.5-VL-7B-Instruct | native | No smoke | 250 | 1.0000 | 0.9360 | — | — |
