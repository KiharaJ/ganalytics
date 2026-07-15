"""Presence / dwell tracking.

The object tracker (ByteTrack) churns IDs — a stationary car or loitering person
gets new IDs over time and would be re-counted. This layer collapses detections
into stable *presences*: the same object (matched by track-ID continuity AND
spatial overlap) is counted once, accrues a dwell time (first_seen → last_seen),
and is flagged if it moves. Presences expire after they stop being seen.
"""
from __future__ import annotations

from dataclasses import dataclass, field


def _iou(a: tuple, b: tuple) -> float:
    """IoU of two boxes given as (x, y, w, h)."""
    ax2, ay2 = a[0] + a[2], a[1] + a[3]
    bx2, by2 = b[0] + b[2], b[1] + b[3]
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def _levenshtein(a: str, b: str) -> int:
    """Edit distance between two short strings (iterative, O(len(a)*len(b)))."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def plates_match(a: str | None, b: str | None, max_dist: int = 1) -> bool:
    """Do two plate reads denote the same vehicle? True when equal or within
    ``max_dist`` edits (OCR jitter). Unknown (empty) plates never *contradict* —
    they're treated as "no evidence" and return False so callers fall back to
    spatial matching rather than asserting a difference."""
    if not a or not b:
        return False
    a, b = a.upper(), b.upper()
    if a == b:
        return True
    if abs(len(a) - len(b)) > max_dist:
        return False
    return _levenshtein(a, b) <= max_dist


@dataclass
class Presence:
    pid: int
    object_type: str
    label: str
    first_seen: float
    last_seen: float
    first_centroid: tuple[float, float]
    last_bbox: tuple[float, float, float, float]
    track_ids: set[str] = field(default_factory=set)
    moved: bool = False
    # The plate that first identified this presence — its stable identity. Once set,
    # a member track reading a *different* plate means a different vehicle took the
    # spot, and the presence is retired rather than silently re-labelled.
    anchor_plate: str | None = None

    def dwell(self, now: float) -> float:
        return round(now - self.first_seen, 1)


class DwellTracker:
    def __init__(self, iou_match: float = 0.2, expiry_s: float = 20.0,
                 move_frac: float = 0.6, center_frac: float = 0.6,
                 require_continuity: bool = True, plate_max_dist: int = 1):
        self.presences: dict[int, Presence] = {}
        self._next = 1
        self._iou_match = iou_match          # min box overlap to call it the same object
        # A parked object that shifts a little (or whose box jitters) drops in IoU but its centre
        # barely moves — match when the centroid is within center_frac × the box diagonal, so small
        # movements keep the SAME presence (dwell keeps counting; no new detection).
        self._center_frac = center_frac
        # Survive brief detection dropouts / occlusions before declaring the object gone. On CPU
        # inference is ~1 fps, so keep this generous so a momentary miss doesn't reset dwell.
        self._expiry_s = expiry_s
        self._move_frac = move_frac
        # Require identity (plate) continuity for a centroid-only re-match, and the plate
        # edit-distance below which two reads are the same vehicle (see plates_match).
        self._require_continuity = require_continuity
        self._plate_max_dist = plate_max_dist

    @staticmethod
    def _presence_plate(pr: Presence, plate_of: dict) -> str | None:
        """This presence's identifying plate: its locked anchor, else the first
        plate read among its member tracks."""
        if pr.anchor_plate:
            return pr.anchor_plate
        for t in pr.track_ids:
            if plate_of.get(t):
                return plate_of[t]
        return None

    def update(self, objects, now: float, plate_of: dict | None = None) -> list[tuple[str, Presence]]:
        """Fold detections into presences. Returns ('arrived'|'moved'|'left', p).

        ``plate_of`` maps track_id → best plate read so far. It lets the tracker keep
        vehicle identity straight across ByteTrack ID churn: a detection won't be
        merged into a presence whose plate it contradicts, and a presence whose
        member track later reads a different plate is retired (a bay takeover)."""
        plate_of = plate_of or {}
        events: list[tuple[str, Presence]] = []
        matched: set[int] = set()

        for obj in objects:
            bbox = tuple(float(v) for v in obj.bbox)
            cx, cy = bbox[0] + bbox[2] / 2, bbox[1] + bbox[3] / 2
            tid = obj.track_id
            obj_plate = plate_of.get(tid) if tid else None

            p = None
            # 1) same ByteTrack id we've already linked to a presence
            if tid:
                for pr in self.presences.values():
                    if tid in pr.track_ids:
                        p = pr
                        break
            # 2) else match by object type + spatial overlap OR centroid proximity — this survives
            #    ByteTrack ID churn AND small movements (a slight shift drops IoU but not the centre).
            if p is None:
                best, best_score = None, 0.0
                for pr in self.presences.values():
                    if pr.object_type != obj.object_type or pr.pid in matched:
                        continue
                    pr_plate = self._presence_plate(pr, plate_of)
                    # A known plate that contradicts the presence's identity is a
                    # *different* vehicle — never merge, regardless of overlap.
                    if obj_plate and pr_plate and not plates_match(
                            obj_plate, pr_plate, self._plate_max_dist):
                        continue
                    i = _iou(bbox, pr.last_bbox)
                    pcx = pr.last_bbox[0] + pr.last_bbox[2] / 2
                    pcy = pr.last_bbox[1] + pr.last_bbox[3] / 2
                    pdiag = (pr.last_bbox[2] ** 2 + pr.last_bbox[3] ** 2) ** 0.5 or 1.0
                    cdist = ((cx - pcx) ** 2 + (cy - pcy) ** 2) ** 0.5 / pdiag
                    overlaps = i >= self._iou_match
                    near = cdist <= self._center_frac
                    # Continuity guard: a centroid-only re-match (no real overlap) may
                    # sustain a presence only when identity doesn't contradict it — the
                    # plate agrees, or neither side has a plate yet. This stops one bay's
                    # presence being kept alive forever by a parade of different cars.
                    if near and not overlaps and self._require_continuity:
                        if obj_plate and pr_plate and not plates_match(
                                obj_plate, pr_plate, self._plate_max_dist):
                            near = False
                    if overlaps or near:
                        # Prefer the strongest overlap / closest centre.
                        score = i + max(0.0, 1.0 - cdist)
                        if score > best_score:
                            best, best_score = pr, score
                p = best

            if p is None:
                p = Presence(self._next, obj.object_type, obj.label, now, now,
                             (cx, cy), bbox, {tid} if tid else set(),
                             anchor_plate=obj_plate)
                self.presences[self._next] = p
                self._next += 1
                events.append(("arrived", p))
            else:
                p.last_seen = now
                p.last_bbox = bbox
                p.label = obj.label
                if tid:
                    p.track_ids.add(tid)
                diag = (bbox[2] ** 2 + bbox[3] ** 2) ** 0.5 or 1.0
                dist = ((cx - p.first_centroid[0]) ** 2 + (cy - p.first_centroid[1]) ** 2) ** 0.5
                if not p.moved and dist > diag * self._move_frac:
                    p.moved = True
                    events.append(("moved", p))
            matched.add(p.pid)

        # Identity reconciliation: lock each presence's anchor plate once known, and
        # retire one whose current occupant reads a contradicting plate (a takeover) —
        # its departure is recorded and the newcomer re-forms as its own presence.
        for pid in list(self.presences):
            pr = self.presences[pid]
            if pr.anchor_plate is None:
                anchor = next((plate_of[t] for t in pr.track_ids if plate_of.get(t)), None)
                if anchor:
                    pr.anchor_plate = anchor
                continue
            if pid in matched and any(
                    plate_of.get(t) and not plates_match(
                        plate_of[t], pr.anchor_plate, self._plate_max_dist)
                    for t in pr.track_ids):
                events.append(("left", pr))
                del self.presences[pid]
                matched.discard(pid)

        # Collapse duplicate presences of ONE vehicle: the same plate identity on two
        # OVERLAPPING boxes is a single car detected twice (e.g. car/truck class flicker).
        # Fold the younger into the older — no spurious arrive/leave, one registration.
        plated = [pr for pr in self.presences.values() if pr.anchor_plate]
        for i in range(len(plated)):
            a = plated[i]
            if a.pid not in self.presences:
                continue
            for b in plated[i + 1:]:
                if b.pid not in self.presences:
                    continue
                if (a.object_type == b.object_type
                        and plates_match(a.anchor_plate, b.anchor_plate, self._plate_max_dist)
                        and _iou(a.last_bbox, b.last_bbox) >= self._iou_match):
                    keep, drop = (a, b) if a.first_seen <= b.first_seen else (b, a)
                    keep.track_ids |= drop.track_ids
                    keep.first_seen = min(keep.first_seen, drop.first_seen)
                    keep.last_seen = max(keep.last_seen, drop.last_seen)
                    keep.moved = keep.moved or drop.moved
                    matched.discard(drop.pid)
                    del self.presences[drop.pid]
                    if drop is a:
                        break  # `a` is gone; move to the next outer presence

        # Expire presences not seen recently.
        for pid in list(self.presences):
            pr = self.presences[pid]
            if pid not in matched and (now - pr.last_seen) > self._expiry_s:
                events.append(("left", pr))
                del self.presences[pid]

        return events

    def snapshot(self, now: float) -> dict:
        """Active presences + counts, for the API/dashboard."""
        items = []
        by_type: dict[str, int] = {}
        for p in sorted(self.presences.values(), key=lambda x: x.first_seen):
            by_type[p.object_type] = by_type.get(p.object_type, 0) + 1
            items.append({
                "id": p.pid, "object_type": p.object_type, "label": p.label,
                "dwell_seconds": p.dwell(now), "moved": p.moved,
                "track_count": len(p.track_ids),
            })
        return {
            "active": items,
            "counts": by_type,
            "people_present": by_type.get("human", 0),
            "total_present": len(items),
        }
