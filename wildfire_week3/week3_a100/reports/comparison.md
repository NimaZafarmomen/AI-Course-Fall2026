# Week 3 temporal comparison

Step A complete: **True**. Step B complete: **True**.

All own comparisons use greedy decoding. Time bins are minutes since visible plume. CIs are 95% percentile intervals from resampling event groups with replacement, preserving all frames and cluster multiplicities.

Main comparison rows use common eligible cohorts. Available-at-k rows are descriptive and may contain different images.

| Stage/cohort | Population | Model | Condition | k | n | Recall [95% CI] | False alarms / negatives | mIoU [95% CI] | Hit rate [95% CI] |
|---|---|---|---|---:|---:|---|---|---|---|
| A/matched_k3 | all | 3b | two_image | 3 | 479 | 0.6320 [0.5299, 0.7285] | 21 / 229 | 0.0740 [0.0447, 0.1011] | 0.2920 [0.2090, 0.3713] |
| A/matched_k3 | without_nonwildfire | 3b | two_image | 3 | 448 | 0.6422 [0.5356, 0.7422] | 21 / 216 | 0.0753 [0.0439, 0.1042] | 0.2802 [0.1878, 0.3660] |
| A/matched_k3 | all | 3b | composite | 3 | 479 | 0.0160 [0.0000, 0.0437] | 6 / 229 | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| A/matched_k3 | without_nonwildfire | 3b | composite | 3 | 448 | 0.0172 [0.0000, 0.0451] | 6 / 216 | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| A/matched_k3 | all | 3b | overlay | 3 | 479 | 0.0320 [0.0116, 0.0605] | 9 / 229 | 0.0059 [0.0000, 0.0138] | 0.0120 [0.0000, 0.0253] |
| A/matched_k3 | without_nonwildfire | 3b | overlay | 3 | 448 | 0.0345 [0.0098, 0.0627] | 9 / 216 | 0.0063 [0.0000, 0.0144] | 0.0129 [0.0000, 0.0260] |
| A/matched_k3 | all | 3b | single | 3 | 479 | 0.0720 [0.0273, 0.1196] | 4 / 229 | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| A/matched_k3 | without_nonwildfire | 3b | single | 3 | 448 | 0.0776 [0.0312, 0.1265] | 4 / 216 | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| control/full_frozen | all | 3b | single | 0 | 500 | 0.0720 [0.0273, 0.1196] | 4 / 250 | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| control/full_frozen | without_nonwildfire | 3b | single | 0 | 465 | 0.0776 [0.0312, 0.1265] | 4 / 233 | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| A/matched_k3 | all | 3b | same_twice | 3 | 479 | 0.2840 [0.1841, 0.3957] | 2 / 229 | 0.0465 [0.0223, 0.0791] | 0.1720 [0.1036, 0.2510] |
| A/matched_k3 | without_nonwildfire | 3b | same_twice | 3 | 448 | 0.2845 [0.1741, 0.3975] | 2 / 216 | 0.0483 [0.0210, 0.0811] | 0.1638 [0.0853, 0.2439] |
| control/full_frozen | all | 3b | same_twice | 0 | 500 | 0.2840 [0.1841, 0.3957] | 2 / 250 | 0.0465 [0.0223, 0.0791] | 0.1720 [0.1036, 0.2510] |
| control/full_frozen | without_nonwildfire | 3b | same_twice | 0 | 465 | 0.2845 [0.1741, 0.3975] | 2 / 233 | 0.0483 [0.0210, 0.0811] | 0.1638 [0.0853, 0.2439] |
| A/matched_k3 | all | 7b | two_image | 3 | 479 | 0.3960 [0.2783, 0.5211] | 2 / 229 | 0.0585 [0.0326, 0.0888] | 0.2880 [0.1938, 0.3855] |
| A/matched_k3 | without_nonwildfire | 7b | two_image | 3 | 448 | 0.4095 [0.2837, 0.5259] | 2 / 216 | 0.0626 [0.0364, 0.0914] | 0.2974 [0.1990, 0.3887] |
| A/matched_k3 | all | 7b | composite | 3 | 479 | 0.3400 [0.2192, 0.4618] | 2 / 229 | 0.0491 [0.0238, 0.0788] | 0.1920 [0.1050, 0.2857] |
| A/matched_k3 | without_nonwildfire | 7b | composite | 3 | 448 | 0.3534 [0.2267, 0.4725] | 2 / 216 | 0.0529 [0.0262, 0.0831] | 0.2069 [0.1194, 0.2934] |
| A/matched_k3 | all | 7b | overlay | 3 | 479 | 0.0120 [0.0000, 0.0242] | 0 / 229 | 0.0036 [0.0000, 0.0082] | 0.0120 [0.0000, 0.0242] |
| A/matched_k3 | without_nonwildfire | 7b | overlay | 3 | 448 | 0.0086 [0.0000, 0.0207] | 0 / 216 | 0.0035 [0.0000, 0.0084] | 0.0086 [0.0000, 0.0207] |
| A/matched_k3 | all | 7b | single | 3 | 479 | 0.1440 [0.0792, 0.2149] | 0 / 229 | 0.0398 [0.0163, 0.0682] | 0.1360 [0.0711, 0.2063] |
| A/matched_k3 | without_nonwildfire | 7b | single | 3 | 448 | 0.1379 [0.0714, 0.2126] | 0 / 216 | 0.0421 [0.0182, 0.0695] | 0.1336 [0.0652, 0.2101] |
| control/full_frozen | all | 7b | single | 0 | 500 | 0.1440 [0.0792, 0.2149] | 0 / 250 | 0.0398 [0.0163, 0.0682] | 0.1360 [0.0711, 0.2063] |
| control/full_frozen | without_nonwildfire | 7b | single | 0 | 465 | 0.1379 [0.0714, 0.2126] | 0 / 233 | 0.0421 [0.0182, 0.0695] | 0.1336 [0.0652, 0.2101] |
| A/matched_k3 | all | 7b | same_twice | 3 | 479 | 0.2120 [0.1388, 0.2941] | 0 / 229 | 0.0386 [0.0170, 0.0639] | 0.1680 [0.1000, 0.2470] |
| A/matched_k3 | without_nonwildfire | 7b | same_twice | 3 | 448 | 0.2198 [0.1434, 0.3050] | 0 / 216 | 0.0416 [0.0201, 0.0664] | 0.1767 [0.1050, 0.2559] |
| control/full_frozen | all | 7b | same_twice | 0 | 500 | 0.2120 [0.1388, 0.2941] | 0 / 250 | 0.0386 [0.0170, 0.0639] | 0.1680 [0.1000, 0.2470] |
| control/full_frozen | without_nonwildfire | 7b | same_twice | 0 | 465 | 0.2198 [0.1434, 0.3050] | 0 / 233 | 0.0416 [0.0201, 0.0664] | 0.1767 [0.1050, 0.2559] |
| B/available_at_k | all | 3b | two_image | 1 | 493 | 0.5600 [0.4516, 0.6704] | 12 / 243 | 0.0673 [0.0373, 0.1025] | 0.2240 [0.1468, 0.3099] |
| B/available_at_k | without_nonwildfire | 3b | two_image | 1 | 459 | 0.5733 [0.4570, 0.6780] | 12 / 227 | 0.0722 [0.0412, 0.1058] | 0.2371 [0.1528, 0.3182] |
| B/matched_all_k | all | 3b | two_image | 1 | 431 | 0.5600 [0.4516, 0.6704] | 8 / 181 | 0.0673 [0.0373, 0.1025] | 0.2240 [0.1468, 0.3099] |
| B/matched_all_k | without_nonwildfire | 3b | two_image | 1 | 404 | 0.5733 [0.4570, 0.6780] | 8 / 172 | 0.0722 [0.0412, 0.1058] | 0.2371 [0.1528, 0.3182] |
| B/available_at_k | all | 3b | two_image | 3 | 479 | 0.6320 [0.5299, 0.7285] | 21 / 229 | 0.0740 [0.0447, 0.1011] | 0.2920 [0.2090, 0.3713] |
| B/available_at_k | without_nonwildfire | 3b | two_image | 3 | 448 | 0.6422 [0.5356, 0.7422] | 21 / 216 | 0.0753 [0.0439, 0.1042] | 0.2802 [0.1878, 0.3660] |
| B/matched_all_k | all | 3b | two_image | 3 | 431 | 0.6320 [0.5299, 0.7285] | 14 / 181 | 0.0740 [0.0447, 0.1011] | 0.2920 [0.2090, 0.3713] |
| B/matched_all_k | without_nonwildfire | 3b | two_image | 3 | 404 | 0.6422 [0.5356, 0.7422] | 14 / 172 | 0.0753 [0.0439, 0.1042] | 0.2802 [0.1878, 0.3660] |
| B/available_at_k | all | 3b | two_image | 5 | 466 | 0.6200 [0.5127, 0.7192] | 24 / 216 | 0.0598 [0.0349, 0.0889] | 0.2360 [0.1571, 0.3111] |
| B/available_at_k | without_nonwildfire | 3b | two_image | 5 | 437 | 0.6336 [0.5245, 0.7347] | 24 / 205 | 0.0620 [0.0361, 0.0896] | 0.2241 [0.1434, 0.2996] |
| B/matched_all_k | all | 3b | two_image | 5 | 431 | 0.6200 [0.5127, 0.7192] | 17 / 181 | 0.0598 [0.0349, 0.0889] | 0.2360 [0.1571, 0.3111] |
| B/matched_all_k | without_nonwildfire | 3b | two_image | 5 | 404 | 0.6336 [0.5245, 0.7347] | 17 / 172 | 0.0620 [0.0361, 0.0896] | 0.2241 [0.1434, 0.2996] |
| B/available_at_k | all | 3b | two_image | 10 | 431 | 0.6600 [0.5550, 0.7540] | 13 / 181 | 0.0598 [0.0353, 0.0875] | 0.2400 [0.1632, 0.3197] |
| B/available_at_k | without_nonwildfire | 3b | two_image | 10 | 404 | 0.6724 [0.5619, 0.7655] | 13 / 172 | 0.0620 [0.0354, 0.0892] | 0.2284 [0.1498, 0.3087] |
| B/matched_all_k | all | 3b | two_image | 10 | 431 | 0.6600 [0.5550, 0.7540] | 13 / 181 | 0.0598 [0.0353, 0.0875] | 0.2400 [0.1632, 0.3197] |
| B/matched_all_k | without_nonwildfire | 3b | two_image | 10 | 404 | 0.6724 [0.5619, 0.7655] | 13 / 172 | 0.0620 [0.0354, 0.0892] | 0.2284 [0.1498, 0.3087] |
| B/available_at_k | all | 7b | two_image | 1 | 493 | 0.3520 [0.2420, 0.4655] | 2 / 243 | 0.0516 [0.0295, 0.0773] | 0.2840 [0.1875, 0.3964] |
| B/available_at_k | without_nonwildfire | 7b | two_image | 1 | 459 | 0.3578 [0.2408, 0.4725] | 2 / 227 | 0.0552 [0.0331, 0.0795] | 0.2931 [0.1867, 0.4024] |
| B/matched_all_k | all | 7b | two_image | 1 | 431 | 0.3520 [0.2420, 0.4655] | 2 / 181 | 0.0516 [0.0295, 0.0773] | 0.2840 [0.1875, 0.3964] |
| B/matched_all_k | without_nonwildfire | 7b | two_image | 1 | 404 | 0.3578 [0.2408, 0.4725] | 2 / 172 | 0.0552 [0.0331, 0.0795] | 0.2931 [0.1867, 0.4024] |
| B/available_at_k | all | 7b | two_image | 3 | 479 | 0.3960 [0.2783, 0.5211] | 2 / 229 | 0.0585 [0.0326, 0.0888] | 0.2880 [0.1938, 0.3855] |
| B/available_at_k | without_nonwildfire | 7b | two_image | 3 | 448 | 0.4095 [0.2837, 0.5259] | 2 / 216 | 0.0626 [0.0364, 0.0914] | 0.2974 [0.1990, 0.3887] |
| B/matched_all_k | all | 7b | two_image | 3 | 431 | 0.3960 [0.2783, 0.5211] | 2 / 181 | 0.0585 [0.0326, 0.0888] | 0.2880 [0.1938, 0.3855] |
| B/matched_all_k | without_nonwildfire | 7b | two_image | 3 | 404 | 0.4095 [0.2837, 0.5259] | 2 / 172 | 0.0626 [0.0364, 0.0914] | 0.2974 [0.1990, 0.3887] |
| B/available_at_k | all | 7b | two_image | 5 | 466 | 0.3880 [0.2745, 0.5020] | 2 / 216 | 0.0568 [0.0326, 0.0848] | 0.3040 [0.2038, 0.4048] |
| B/available_at_k | without_nonwildfire | 7b | two_image | 5 | 437 | 0.4009 [0.2863, 0.5119] | 2 / 205 | 0.0604 [0.0355, 0.0859] | 0.3190 [0.2161, 0.4142] |
| B/matched_all_k | all | 7b | two_image | 5 | 431 | 0.3880 [0.2745, 0.5020] | 2 / 181 | 0.0568 [0.0326, 0.0848] | 0.3040 [0.2038, 0.4048] |
| B/matched_all_k | without_nonwildfire | 7b | two_image | 5 | 404 | 0.4009 [0.2863, 0.5119] | 2 / 172 | 0.0604 [0.0355, 0.0859] | 0.3190 [0.2161, 0.4142] |
| B/available_at_k | all | 7b | two_image | 10 | 431 | 0.4360 [0.3279, 0.5379] | 1 / 181 | 0.0581 [0.0339, 0.0889] | 0.2960 [0.2067, 0.3898] |
| B/available_at_k | without_nonwildfire | 7b | two_image | 10 | 404 | 0.4440 [0.3244, 0.5513] | 1 / 172 | 0.0619 [0.0361, 0.0909] | 0.3017 [0.2018, 0.3944] |
| B/matched_all_k | all | 7b | two_image | 10 | 431 | 0.4360 [0.3279, 0.5379] | 1 / 181 | 0.0581 [0.0339, 0.0889] | 0.2960 [0.2067, 0.3898] |
| B/matched_all_k | without_nonwildfire | 7b | two_image | 10 | 404 | 0.4440 [0.3244, 0.5513] | 1 / 172 | 0.0619 [0.0361, 0.0909] | 0.3017 [0.2018, 0.3944] |

Detailed size/time breakdowns and invalid-output rates are in `temporal_comparison.csv`; paired temporal-minus-control intervals are in `paired_differences.csv`.

A localization hit means box-union IoU ≥ 0.1 OR at least one predicted box centre inside a ground-truth box. Invalid localization outputs score zero on annotated positives. Classification uses the separately parsed smoke decision. Invalid classification is counted incorrect; on negatives it is reported separately and included in `false_alarm_or_invalid_rate`, never called a correct rejection.

Any incomplete runs are listed in `run_status.csv`. Missing model outputs are not treated as missing temporal references.
