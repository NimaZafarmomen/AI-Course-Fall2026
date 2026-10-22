import os, sys, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from temporal import TemporalLoader


def make(frames):
    d = tempfile.mkdtemp(); os.makedirs(f"{d}/S")
    for ts, off in frames:
        open(f"{d}/S/{ts}_{off:+06d}.jpg", "w").close()
    return d


class T(unittest.TestCase):
    def test_exact_substitute_skip(self):
        base = 1_600_000_000
        # minutes 0..9 present except minute 4 (missing), jitter on minute 6
        mins = [m for m in range(10) if m != 4]
        d = make([(base + 60 * m + (5 if m == 6 else 0), 60 * m - 300) for m in mins])
        L = TemporalLoader(d)
        now = f"S/{base + 540}_+00240.jpg"                       # minute 9, t=+4 min
        s = L.get(now, 1, "S"); self.assertEqual(s.status, "exact")
        self.assertEqual(s.minutes_since_visible_plume, 4.0)
        s = L.get(now, 5, "S")                                    # target minute 4 is missing
        self.assertEqual(s.status, "substituted"); self.assertEqual(s.actual_gap_s, 360)
        self.assertEqual(L.get(now, 10, "S"), None)               # target minute -1: nothing earlier
        self.assertEqual(L.counts[(5, "substituted")], 1); self.assertEqual(L.counts[(10, "skipped")], 1)
        self.assertEqual([e["event"] for e in L.log], ["substituted", "skipped"])

    def test_jitter_is_exact(self):
        base = 1_600_000_000
        d = make([(base, 0), (base + 63, 63), (base + 120, 120)])
        s = TemporalLoader(d).get(f"S/{base+120}_+00120.jpg", 1, "S")
        self.assertEqual((s.status, s.actual_gap_s), ("exact", 57))


if __name__ == "__main__":
    unittest.main()
