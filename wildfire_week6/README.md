# Week 6 — final training, temporal decision, test results, paper draft

Deadline: **Mon Dec 14 2026**. Instructions: teacher's Week 5 feedback.

## Evidence rule (from this week on)
A result counts only if all four are in the repo:
`predictions (with image IDs)` + `config` + `log` + `adapter`.
Every run folder under `stream1_training/runs/` must contain them.

## Milestones
| Date | Item | Folder |
|---|---|---|
| Wed Dec 9 | YOLO dev numbers | `stream2_baselines/yolo/dev` |
| Fri Dec 11 | Decision note (D vs B); teacher confirms final model | `stream1_training/decision_note` |
| Mon Dec 14 | Test table, time-to-detection, paper (Word + PDF), all deliverables | `final_test`, `time_to_detection`, `stream3_paper`, `deliverables` |

## Layout
- `shared/` — ONE scoring code, hit rule, bootstrap library and manifest copies, used by every stream.
- `part1_close_week5/` — rescore four existing adapters on matched 383 dev IDs (k=3, 2.01 MP); negatives audit (186 vs 183); export counts; review timing.
- `release_manifest/` — third-reviewer adjudication (109 disagreements, frames 34 and 100) -> single release manifest. All training uses it.
- `stream1_training/` — one-epoch step count, B/D seeds (42 + one more), then A/E; dev eval; D controls; decision note.
- `stream2_baselines/` — YOLO (first), ForestFireVLM-7B zero-shot, Grounding DINO "smoke".
- `time_to_detection/` — definition written BEFORE running; results after.
- `final_test/` — 479 matched test targets, scored once, only after Friday confirmation.
- `stream3_paper/` — shared Word draft, related work, figures + scripts, references.
- `deliverables/` — final checklist and handoff bundle.

See `deliverables/CHECKLIST.md` for the task-by-task list.
