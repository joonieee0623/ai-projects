import cv2


class VehicleCounter:
    def __init__(self, line_x):
        self.line_x = line_x
        self.last_side = {}
        self.counted_ids = set()
        self.totals = {"left_to_right": 0, "right_to_left": 0}

    def observe(self, track_id, center_x):
        # Wait until the center is clear of the line before deciding its side.
        if track_id in self.counted_ids or abs(center_x - self.line_x) <= 4:
            return None

        side = "left" if center_x < self.line_x else "right"
        previous_side = self.last_side.get(track_id)
        self.last_side[track_id] = side
        if previous_side is None or previous_side == side:
            return None

        direction = f"{previous_side}_to_{side}"
        self.totals[direction] += 1
        self.counted_ids.add(track_id)
        return direction

    def draw(self, frame):
        cv2.line(frame, (self.line_x, 0), (self.line_x, frame.shape[0] - 1), (0, 255, 255), 2)
        cv2.rectangle(frame, (8, 8), (290, 78), (0, 0, 0), -1)
        for index, (direction, total) in enumerate(self.totals.items()):
            label = direction.replace("_to_", " -> ").title()
            cv2.putText(frame, f"{label}: {total}", (18, 34 + index * 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
