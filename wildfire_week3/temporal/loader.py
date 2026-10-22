"""Temporal data loader for FIgLib frames (Week 3).

For a frame at time t it returns NOW, a BEFORE reference from k minutes earlier,
the ground-truth boxes (if any) and the minutes since visible plume.

Time anchor: t = 0 is the first visible plume (the FIgLib filename offset), NOT ignition.
Frames are named ``<unix_ts>_<offset_s>.jpg``; offset is seconds relative to that anchor.
Elapsed time between frames is measured with the unix timestamps; ``minutes_since_visible_plume``
is offset/60. Cadence is nominally 60 s with a few seconds of jitter, so "exact" means the
frame whose gap to NOW is 60*k seconds +- ``tol_s``.

Reference selection for k:
  1. exact:       a frame with |gap - 60k| <= tol_s  (closest one wins)
  2. substituted: otherwise the nearest EARLIER frame, i.e. the latest frame with
                  60k + tol_s < gap <= 60k + 60  (within one minute before the target time)
  3. skipped:     none of the above -> the sample is skipped for that k.
Every substitution and skip is appended to ``loader.log`` (list of dicts) and tallied in
``loader.counts``.
"""
from __future__ import annotations
import bisect, json, os, re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

KS = (1, 3, 5, 10)
DEFAULT_TOL_S = 10.0     # cadence jitter tolerated for an "exact" match
MAX_BACK_S = 60.0        # substitution window: up to one minute earlier than the target time
FRAME_RE = re.compile(r"^(?P<ts>\d{10})_(?P<off>[+-]\d+)\.(?:jpg|jpeg|png)$", re.I)


@dataclass
class TemporalSample:
    image_id: str
    sequence_id: str
    k: int
    now_path: str
    before_path: str
    boxes: list                    # ground-truth boxes for NOW (original-image px), [] if none
    minutes_since_visible_plume: float   # of NOW
    before_minutes_since_visible_plume: float
    actual_gap_s: float            # real elapsed seconds between BEFORE and NOW
    status: str                    # "exact" | "substituted"
    smoke: bool | None = None
    meta: dict = field(default_factory=dict)

    def load_images(self):
        from PIL import Image
        return Image.open(self.now_path).convert("RGB"), Image.open(self.before_path).convert("RGB")


class TemporalLoader:
    def __init__(self, seq_root, annotations=None, ks=KS, tol_s=DEFAULT_TOL_S, max_back_s=MAX_BACK_S):
        """seq_root: directory holding one sub-folder per FIgLib sequence.
        annotations: optional iterable of manifest rows (dicts with image_id, boxes, smoke, ...)."""
        self.root, self.ks, self.tol_s, self.max_back_s = Path(seq_root), tuple(ks), tol_s, max_back_s
        self._frames = {}          # sequence -> (sorted unix ts list, [(ts, offset_s, filename)])
        self.rows = {}             # image_id -> manifest row
        for r in annotations or []:
            self.rows[r["image_id"]] = r
        self.log, self.counts = [], Counter()

    def frames(self, sequence_id):
        if sequence_id not in self._frames:
            d = self.root / sequence_id
            fr = []
            for f in os.listdir(d):
                m = FRAME_RE.match(f)
                if m:
                    fr.append((int(m["ts"]), int(m["off"]), f))
            fr.sort()
            self._frames[sequence_id] = ([x[0] for x in fr], fr)
        return self._frames[sequence_id][1]

    @staticmethod
    def parse(image_id_or_name):
        name = image_id_or_name.rsplit("/", 1)[-1]
        m = FRAME_RE.match(name)
        if not m:
            raise ValueError(f"Not a FIgLib frame name: {image_id_or_name}")
        return int(m["ts"]), int(m["off"])

    def reference(self, sequence_id, ts, k):
        """Return (frame tuple | None, status) for NOW at unix time ts and reference offset k minutes."""
        fr = self.frames(sequence_id)
        stamps = self._frames[sequence_id][0]
        target = ts - 60 * k
        i = bisect.bisect_right(stamps, ts - 1)        # only frames strictly before NOW
        exact = [f for f in fr[:i] if abs(f[0] - target) <= self.tol_s]
        if exact:
            return min(exact, key=lambda f: abs(f[0] - target)), "exact"
        lo, hi = target - self.max_back_s, target - self.tol_s
        cand = [f for f in fr[:i] if lo <= f[0] < hi]
        if cand:
            return cand[-1], "substituted"
        return None, "skipped"

    def get(self, image_id, k, sequence_id=None):
        """TemporalSample for NOW=image_id and reference k minutes earlier, or None if skipped."""
        row = self.rows.get(image_id, {})
        seq = sequence_id or row.get("sequence_id") or image_id.split(":", 1)[-1].split("/")[0]
        ts, off = self.parse(image_id)
        self.counts[(k, "total")] += 1
        ref, status = self.reference(seq, ts, k)
        if ref is None:
            self.counts[(k, "skipped")] += 1
            self.log.append({"image_id": image_id, "k": k, "event": "skipped",
                             "reason": f"no frame within {self.max_back_s:.0f}s before t-{k}min"})
            return None
        self.counts[(k, status)] += 1
        gap = ts - ref[0]
        if status == "substituted":
            self.log.append({"image_id": image_id, "k": k, "event": "substituted",
                             "before_file": ref[2], "actual_gap_s": gap,
                             "requested_gap_s": 60 * k})
        return TemporalSample(
            image_id=image_id, sequence_id=seq, k=k,
            now_path=str(self.root / seq / image_id.rsplit("/", 1)[-1]),
            before_path=str(self.root / seq / ref[2]), boxes=row.get("boxes", []),
            minutes_since_visible_plume=off / 60, before_minutes_since_visible_plume=ref[1] / 60,
            actual_gap_s=gap, status=status, smoke=row.get("smoke"),
            meta={k_: row[k_] for k_ in ("event_id", "smoke_bin", "split", "width", "height") if k_ in row})

    def summary(self):
        out = {}
        for k in self.ks:
            t = self.counts[(k, "total")]
            out[f"k={k}"] = {"total": t, "exact": self.counts[(k, "exact")],
                             "substituted": self.counts[(k, "substituted")],
                             "skipped": self.counts[(k, "skipped")]}
        return out


def read_manifest(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]
