import json
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class RoiConfig:
    bounds: tuple[float, float, float, float]
    dwell_seconds: float

    @classmethod
    def load(cls, path):
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("ROI config must be a JSON object.")
        bounds = data.get("bounds")
        dwell_seconds = data.get("dwell_seconds")
        if not isinstance(bounds, list) or len(bounds) != 4:
            raise ValueError("bounds must contain four numbers.")
        if any(type(value) not in (int, float) or not 0 <= value <= 1 for value in bounds):
            raise ValueError("bounds must be normalized to [0, 1].")
        x_min, y_min, x_max, y_max = bounds
        if x_min >= x_max or y_min >= y_max:
            raise ValueError("ROI minimum coordinates must precede maximum coordinates.")
        if type(dwell_seconds) not in (int, float) or not 0 < dwell_seconds or not isfinite(dwell_seconds):
            raise ValueError("dwell_seconds must be finite and positive.")
        return cls((x_min, y_min, x_max, y_max), dwell_seconds)

    def pixel_bounds(self, width, height):
        x_min, y_min, x_max, y_max = self.bounds
        return x_min * (width - 1), y_min * (height - 1), x_max * (width - 1), y_max * (height - 1)


@dataclass
class Visit:
    entered_frame: int
    dwell_emitted: bool = False


class RoiEvents:
    def __init__(self, bounds, dwell_seconds, fps):
        self.bounds = bounds
        self.dwell_seconds = dwell_seconds
        self.fps = fps
        self.visits = {}

    def observe(self, track_id, center_x, center_y, frame_index):
        x_min, y_min, x_max, y_max = self.bounds
        inside = x_min <= center_x <= x_max and y_min <= center_y <= y_max
        visit = self.visits.get(track_id)
        if not inside:
            if visit is not None:
                del self.visits[track_id]
                return "exit"
        elif visit is None:
            self.visits[track_id] = Visit(frame_index)
            return "enter"
        elif not visit.dwell_emitted and (frame_index - visit.entered_frame) / self.fps >= self.dwell_seconds:
            visit.dwell_emitted = True
            return "dwell"
        return None
