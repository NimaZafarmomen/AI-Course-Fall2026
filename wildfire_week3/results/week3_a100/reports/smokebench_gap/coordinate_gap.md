# Saved-response coordinate sensitivity

Counterfactual scoring of the original temperature-0.5 SmokeBench-prompt replies. These are deliberately incorrect coordinate interpretations. A drop toward zero makes a hypothesis plausible; it does not establish which code or coordinate convention the SmokeBench authors used. No model was rerun. The near-zero threshold of 0.01 is a declared diagnostic convention.

| Model | Population | Interpretation | Clipping | Positive n | mIoU |
|---|---|---|---|---:|---:|
| 3b | all | correct_mapping | unclipped | 250 | 0.067165 |
| 3b | all | correct_mapping | clipped | 250 | 0.067239 |
| 3b | all | mistake_normalized_0_1 | unclipped | 250 | 0.000000 |
| 3b | all | mistake_normalized_0_1 | clipped | 250 | 0.000000 |
| 3b | all | mistake_normalized_0_1000 | unclipped | 250 | 0.000000 |
| 3b | all | mistake_normalized_0_1000 | clipped | 250 | 0.000000 |
| 3b | all | mistake_resized_not_mapped | unclipped | 250 | 0.067289 |
| 3b | all | mistake_resized_not_mapped | clipped | 250 | 0.067356 |
| 3b | without_nonwildfire | correct_mapping | unclipped | 232 | 0.070393 |
| 3b | without_nonwildfire | correct_mapping | clipped | 232 | 0.070472 |
| 3b | without_nonwildfire | mistake_normalized_0_1 | unclipped | 232 | 0.000000 |
| 3b | without_nonwildfire | mistake_normalized_0_1 | clipped | 232 | 0.000000 |
| 3b | without_nonwildfire | mistake_normalized_0_1000 | unclipped | 232 | 0.000000 |
| 3b | without_nonwildfire | mistake_normalized_0_1000 | clipped | 232 | 0.000000 |
| 3b | without_nonwildfire | mistake_resized_not_mapped | unclipped | 232 | 0.070506 |
| 3b | without_nonwildfire | mistake_resized_not_mapped | clipped | 232 | 0.070578 |
| 7b | all | correct_mapping | unclipped | 250 | 0.140396 |
| 7b | all | correct_mapping | clipped | 250 | 0.140400 |
| 7b | all | mistake_normalized_0_1 | unclipped | 250 | 0.000000 |
| 7b | all | mistake_normalized_0_1 | clipped | 250 | 0.000000 |
| 7b | all | mistake_normalized_0_1000 | unclipped | 250 | 0.000000 |
| 7b | all | mistake_normalized_0_1000 | clipped | 250 | 0.000000 |
| 7b | all | mistake_resized_not_mapped | unclipped | 250 | 0.139139 |
| 7b | all | mistake_resized_not_mapped | clipped | 250 | 0.139141 |
| 7b | without_nonwildfire | correct_mapping | unclipped | 232 | 0.148703 |
| 7b | without_nonwildfire | correct_mapping | clipped | 232 | 0.148706 |
| 7b | without_nonwildfire | mistake_normalized_0_1 | unclipped | 232 | 0.000000 |
| 7b | without_nonwildfire | mistake_normalized_0_1 | clipped | 232 | 0.000000 |
| 7b | without_nonwildfire | mistake_normalized_0_1000 | unclipped | 232 | 0.000000 |
| 7b | without_nonwildfire | mistake_normalized_0_1000 | clipped | 232 | 0.000000 |
| 7b | without_nonwildfire | mistake_resized_not_mapped | unclipped | 232 | 0.147329 |
| 7b | without_nonwildfire | mistake_resized_not_mapped | clipped | 232 | 0.147331 |
