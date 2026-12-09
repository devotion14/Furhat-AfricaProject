"""Camera hint for WHO is speaking (mouth movement), to link voices to faces.

Wraps devotion14's audio-visual speaker detector (nuru/avsd.py): the Furhat
camera feed + MediaPipe face landmarks tell which calibrated seat has a moving
mouth while the microphone hears speech. We keep a short timeline of those
decisions and, for each utterance, return the seat that was speaking for most
of it, mapped to the camera person (Furhat face id) in the same left-right
position.

Optional: needs mediapipe + opencv + pyzmq and 'Camera feed' / 'Audio feed'
enabled on the robot. If anything fails, `available` is False and the
discussion runs on voiceprints alone.
"""

from __future__ import annotations

import collections
import logging
import threading
import time

log = logging.getLogger("nuru.speaker_cam")


def stable_faces(frames: list[list[float]], min_share: float = 0.3, gap: float = 0.06) -> list[float]:
    """Group face x positions over several frames; keep groups seen often enough."""
    xs = sorted(x for f in frames for x in f)
    groups: list[list[float]] = []
    for x in xs:
        if groups and x - groups[-1][-1] <= gap:
            groups[-1].append(x)
        else:
            groups.append([x])
    return [sum(g) / len(g) for g in groups if len(g) >= min_share * len(frames)]


class CameraSpeakerHint:
    def __init__(self, cfg, D: dict):
        from .avsd import AVSDRunner, calibrated_seats
        self.seats = calibrated_seats(cfg.seats)      # however many chairs were calibrated (2-6)
        self.flip = bool(D.get("camera_flip", False))
        self.events = collections.deque(maxlen=4000)      # (time, seat or None)
        self._lock = threading.Lock()
        self.det = AVSDRunner(seats=self.seats, camera=0, furhat_ip=cfg.host, furhat_audio=True,
                              threshold_db=float(D.get("camera_threshold_db", 9.0)), on_change=self._on)
        self.det.min_face_h = float(D.get("camera_min_face_h", 0.11))   # ignore small background faces
        self.det.start()

    @property
    def available(self) -> bool:
        return not self.det.error

    def _on(self, seat):
        with self._lock:
            self.events.append((time.time(), seat))

    def seat_during(self, start: float, end: float) -> str | None:
        """Seat whose mouth moved for at least half of [start, end]."""
        with self._lock:
            ev = list(self.events)
        if end <= start:
            return None
        totals: dict = {}
        for i, (t, seat) in enumerate(ev):
            t_next = ev[i + 1][0] if i + 1 < len(ev) else end
            a, b = max(t, start), min(t_next, end)
            if seat and b > a:
                totals[seat] = totals.get(seat, 0.0) + (b - a)
        if not totals:
            return None
        seat, secs = max(totals.items(), key=lambda kv: kv[1])
        return seat if secs >= 0.5 * (end - start) else None

    def faces_x(self, window_s: float = 1.5, min_share: float = 0.3) -> list[float] | None:
        """Faces the camera sees now, as image x (0 = left, 1 = right).
        A face counts if it was found in at least min_share of the frames of the last
        window_s (single frames miss faces). None = no recent frames."""
        now = time.time()
        frames = [xs for t, xs in list(self.det.face_frames) if now - t <= window_s]
        if not frames:
            return None
        return stable_faces(frames, min_share)

    def occupied(self, within_s: float = 2.0) -> list:
        """Calibrated seats that have a face right now, left to right."""
        from .avsd import occupied_seats
        return occupied_seats(dict(self.det.seat_seen_t), self.det.decider.seat_x, within_s)

    def person_for(self, seat: str | None, people) -> str | None:
        """Map a camera seat to a Furhat face id by left-right order among the OCCUPIED
        seats, so 3 people in 4 calibrated chairs work. Needs as many occupied seats
        as people the robot tracks (otherwise we do not guess)."""
        occ = self.occupied()
        if not seat or seat not in occ or len(occ) != len(people):
            return None
        if self.flip:
            occ = list(reversed(occ))
        ppl = sorted(people, key=lambda x: x.location[0])
        return ppl[occ.index(seat)].id

    def stop(self):
        self.det.stop()
