# Deliverables checklist (due Mon Dec 14)  — [ ] open, [x] done

## Part 1 — close Week 5  (`part1_close_week5/`)
- [ ] Find which 186 negatives the trained arms used vs matched 183; explain why (`negatives_audit/`)
- [ ] Rescore adapters A, B, D, E on matched 383 dev IDs, k=3, 2.01 MP; commit per-image predictions (`rescore_matched383/predictions/`)
- [ ] Metrics: accuracy, recall, false alarms, mIoU, hit rate, early (0-10 min) hits (`rescore_matched383/metrics/`)
- [ ] Paired event-bootstrap intervals: B-A, D-B, E-B (`paired_bootstrap/`)
- [ ] Decision-rule outcome for D and E, one sentence each (`decision_rule/`)
- [ ] Export counts: per change x smoke case, plus hard negatives, for A and for B/D/E (`export_counts/`)
- [ ] Review timing: tool, zoom, seed-frame comparison; are 1.2 s save intervals batch-saving or review speed? (`review_timing/`)

## Release manifest  (`release_manifest/`)
- [ ] Third reviewer (Nima or Clement) settles the 109 disagreements (`adjudication/`)
- [ ] Resolve frames 34 and 100 (`frames_34_100/`)
- [ ] Publish manifest: image ID, final box, verdict, reviewer; counts of accepted / adjusted / rejected (`final/`)

## Stream 1 — training and decision, dev only until step 4  (`stream1_training/`)
- [ ] Steps so B/D/E data is seen ~once (1 epoch); same steps for every arm (`steps_calc/`)
- [ ] Train B seed 42, B seed 2, D seed 42, D seed 2; then A, E one seed (`runs/`)
- [ ] Each run has adapter + config + log + dev predictions
- [ ] Dev eval on matched 383 IDs; B vs D mean +/- range over seeds + paired intervals (`dev_eval/`)
- [ ] Control: shuffled reference (BEFORE from a different sequence) (`controls/shuffled_reference/`)
- [ ] Control: NOW twice (`controls/now_twice/`)
- [ ] Decision note to teacher by Fri Dec 11 (`decision_note/`)

## Stream 2 — baselines, dev now, test later  (`stream2_baselines/`)
- [ ] YOLOv8n/11n trained on our train split with human boxes; dev numbers by Wed Dec 9
- [ ] YOLO confidence threshold chosen on dev to match final model's false-alarm rate; compare recall, hit rate, early hits, time-to-detection
- [ ] ForestFireVLM-7B zero-shot
- [ ] Grounding DINO, prompt "smoke"

## Final test  (`final_test/`, after Fri confirmation)
- [ ] 479 matched test targets, scored once: final model, B reference, zero-shot NOW, three baselines
- [ ] All metrics with paired intervals

## Time-to-detection  (`time_to_detection/`)
- [ ] Write definition FIRST (`definition/`): detected = first frame with smoke decision AND localization hit; missed if never in window (-10 to +20 min); no-image frames skipped; count pre-plume false alarms per sequence; median with misses = "+20 or later", plus number missed
- [ ] Run for the same models on test sequences (`results/`)

## Stream 3 — paper in Word  (`stream3_paper/`)
- [ ] Shared Word doc (OneDrive), CVPR structure: intro, related work, data & protocol, zero-shot, fine-tuning, temporal results, baselines, limitations, conclusion
- [ ] Related work full draft from Week 1 lit review; differentiate each cited paper (`related_work/`, `references/`)
- [ ] Data & protocol full draft (FIgLib splits, frozen manifests, minutes-since-plume anchor, metrics, label review + agreement/kappa 0.195)
- [ ] Section 4 zero-shot full draft (prompt format/SmokeBench gap, 2 MP vs native, reference frame hurts)
- [ ] Fig 1 teaser, Fig 2 method diagram, Fig 3 time-to-detection plot script (PNG + PDF, consistent fonts/colors) (`figures/`, `scripts/`)
- [ ] Marked placeholders for tables/figures that await results (`tables/`)
- [ ] Send Word + PDF to teacher
