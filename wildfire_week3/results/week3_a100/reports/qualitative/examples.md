# Qualitative examples

Selection is deterministic and descriptive: successes are smoke positives with a correct smoke decision and localization hit; failures include missed/poorly localized smoke, false alarms, and invalid negative decisions. Models are alternated and event diversity preferred. These selected examples do not estimate a population success rate.

## 1. success: 3b, two_image

Image: figlib:20160722_FIRE_mw-e-mobo-c/1469223961_+00840.jpg; 14.0 minutes since visible plume; IoU=0.2240; smoke decision=True.

![success](01_success_3b.png)

Full visible model response: [01_success_3b_full_response.txt](01_success_3b_full_response.txt)

```text
In the NOW image, there is a small plume of smoke visible on the right side of the landscape, rising from a point near the ground. The smoke appears to be expanding slightly, indicating it might be a persistent plume.

SMOKE_PRESENT: true

FINAL_JSON: [{"bbox_2d": [1684, 973, 1895, 1190], "label": "smoke"}]
```

## 2. success: 7b, two_image

Image: figlib:20160722_FIRE_mw-e-mobo-c/1469224021_+00900.jpg; 15.0 minutes since visible plume; IoU=0.1813; smoke decision=True.

![success](02_success_7b.png)

Full visible model response: [02_success_7b_full_response.txt](02_success_7b_full_response.txt)

```text
The NOW image shows a faint, wispy plume of smoke rising from a point near the ground on the right side of the image, consistent with the appearance of smoke.

SMOKE_PRESENT: true
FINAL_JSON: [{"bbox_2d": [1745, 893, 1916, 1016], "label": "smoke"}]
```

## 3. success: 3b, two_image

Image: figlib:20170520_FIRE_lp-s-iqeye/1495305014_+00660.jpg; 11.0 minutes since visible plume; IoU=0.1666; smoke decision=True.

![success](03_success_3b.png)

Full visible model response: [03_success_3b_full_response.txt](03_success_3b_full_response.txt)

```text
SMOKE_PRESENT: true
FINAL_JSON: [{"bbox_2d": [1384, 506, 1595, 747], "label": "smoke"}]
```

## 4. success: 7b, two_image

Image: figlib:20170520_FIRE_lp-s-iqeye/1495305254_+00900.jpg; 15.0 minutes since visible plume; IoU=0.4664; smoke decision=True.

![success](04_success_7b.png)

Full visible model response: [04_success_7b_full_response.txt](04_success_7b_full_response.txt)

```text
The smoke appears to have grown slightly more visible in the NOW image compared to the BEFORE image, suggesting an increase in the amount of smoke present.

SMOKE_PRESENT: true
FINAL_JSON: [{"bbox_2d": [1378, 534, 1596, 640], "label": "smoke"}]
```

## 5. success: 3b, two_image

Image: figlib:20170722_FIRE_bm-n-mobo-c/1500762153_+00840.jpg; 14.0 minutes since visible plume; IoU=0.1737; smoke decision=True.

![success](05_success_3b.png)

Full visible model response: [05_success_3b_full_response.txt](05_success_3b_full_response.txt)

```text
SMOKE_PRESENT: true
FINAL_JSON: [{"bbox_2d": [1674, 583, 1900, 680], "label": "smoke"}]
```

## 6. failure: 3b, two_image

Image: figlib:20160722_FIRE_mg-s-iqeye/1469226858_+00360.jpg; 6.0 minutes since visible plume; IoU=0.0000; smoke decision=False.

![failure](06_failure_3b.png)

Full visible model response: [06_failure_3b_full_response.txt](06_failure_3b_full_response.txt)

```text
SMOKE_PRESENT: false
FINAL_JSON: []
```

## 7. failure: 7b, two_image

Image: figlib:20160722_FIRE_mg-s-iqeye/1469227338_+00840.jpg; 14.0 minutes since visible plume; IoU=0.0168; smoke decision=True.

![failure](07_failure_7b.png)

Full visible model response: [07_failure_7b_full_response.txt](07_failure_7b_full_response.txt)

```text
The NOW image shows a faint, hazy area on the horizon that could be interpreted as smoke, but it's difficult to determine definitively due to the uniformity of the haze and lack of distinct shape or movement. However, given the context and the possibility of smoke, we cannot rule out its presence.

SMOKE_PRESENT: true
FINAL_JSON: [{"bbox_2d": [350, 478, 1595, 600], "label": "smoke"}]
```

## 8. failure: 3b, two_image

Image: figlib:20170520_FIRE_lp-s-iqeye/1495304354_+00000.jpg; 0.0 minutes since visible plume; IoU=0.0000; smoke decision=False.

![failure](08_failure_3b.png)

Full visible model response: [08_failure_3b_full_response.txt](08_failure_3b_full_response.txt)

```text
SMOKE_PRESENT: false
FINAL_JSON: []
```

## 9. failure: 7b, two_image

Image: figlib:20170520_FIRE_pi-s-mobo-c/1495302247_+00420.jpg; 7.0 minutes since visible plume; IoU=0.0000; smoke decision=False.

![failure](09_failure_7b.png)

Full visible model response: [09_failure_7b_full_response.txt](09_failure_7b_full_response.txt)

```text
There is no visible evidence of a smoke plume in the NOW image. The sky appears clear without any signs of a plume expanding or rising from a fixed point near the ground.

SMOKE_PRESENT: false
FINAL_JSON: []
```

## 10. failure: 3b, two_image

Image: figlib:20170722_FIRE_bm-n-mobo-c/1500761733_+00420.jpg; 7.0 minutes since visible plume; IoU=0.0000; smoke decision=False.

![failure](10_failure_3b.png)

Full visible model response: [10_failure_3b_full_response.txt](10_failure_3b_full_response.txt)

```text
SMOKE_PRESENT: false
FINAL_JSON: []
```
