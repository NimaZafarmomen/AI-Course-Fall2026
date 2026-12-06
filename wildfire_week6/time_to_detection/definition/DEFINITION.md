# Time-to-detection definition (write down and freeze BEFORE running)
- Window: -10 to +20 min since visible plume.
- Detected: first frame with a smoke decision AND a localization hit.
- Missed: never happens within the window.
- Frames with no image are skipped, not counted as misses.
- Pre-plume false alarms counted per sequence.
- Report median over all sequences (misses = "+20 or later") and number missed. No "indeterminate" sequences.
