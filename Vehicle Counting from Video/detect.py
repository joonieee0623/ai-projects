import argparse
import csv
from contextlib import ExitStack
from pathlib import Path

import cv2
from ultralytics import YOLO

from vehicle_counter import VehicleCounter


def main():
    parser = argparse.ArgumentParser(description="Draw vehicle detections on a video.")
    parser.add_argument("input", type=Path, nargs="?", default=Path("traffic.mp4"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--count", action="store_true", help="Track vehicles and count line crossings.")
    parser.add_argument("--line-x", type=float, default=0.5, help="Vertical line position as a fraction of frame width.")
    args = parser.parse_args()
    if args.output is None:
        args.output = Path("traffic_counted.mp4" if args.count else "traffic_detected.mp4")
    csv_path = args.output.with_suffix(".csv") if args.count else None
    paths = [args.input, args.output] + ([csv_path] if csv_path is not None else [])
    if len({path.resolve() for path in paths}) != len(paths):
        parser.error("Input, output video, and crossing CSV must be different files.")
    if args.seconds is not None and args.seconds <= 0:
        parser.error("--seconds must be positive.")
    if not 0 < args.line_x < 1:
        parser.error("--line-x must be between 0 and 1.")

    capture = cv2.VideoCapture(str(args.input))
    writer = None
    files = ExitStack()
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        ok, frame = capture.read()
        if not ok or fps <= 0:
            raise RuntimeError(f"Could not read video: {args.input}")

        model = YOLO("yolo11n.pt")
        vehicle_names = {"car", "motorcycle", "bus", "truck"}
        classes = [index for index, name in model.names.items() if name in vehicle_names]
        height, width = frame.shape[:2]
        scale = min(1.0, 1280 / max(width, height))
        size = (max(2, int(width * scale) // 2 * 2), max(2, int(height * scale) // 2 * 2))
        writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not writer.isOpened():
            raise RuntimeError(f"Could not write video: {args.output}")

        counter = None
        if csv_path is not None:
            counter = VehicleCounter(round((size[0] - 1) * args.line_x))
            crossing_log = csv.writer(files.enter_context(csv_path.open("w", newline="", encoding="utf-8")))
            crossing_log.writerow(["time_seconds", "track_id", "vehicle_type", "direction"])

        frames_written = 0
        limit = max(1, round(args.seconds * fps)) if args.seconds is not None else None
        while ok:
            resized = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            if counter is None:
                result = model.predict(resized, classes=classes, verbose=False)[0]
                annotated = result.plot()
            else:
                result = model.track(resized, persist=True, tracker="bytetrack.yaml",
                                     classes=classes, verbose=False)[0]
                if result.boxes.id is not None:
                    track_ids = result.boxes.id.int().tolist()
                    vehicle_classes = result.boxes.cls.int().tolist()
                    centers_x = result.boxes.xywh[:, 0].tolist()
                    for track_id, vehicle_class, center_x in zip(track_ids, vehicle_classes, centers_x):
                        direction = counter.observe(track_id, center_x)
                        if direction is not None:
                            crossing_log.writerow([f"{frames_written / fps:.3f}", track_id,
                                                   model.names[vehicle_class], direction])
                annotated = result.plot()
                counter.draw(annotated)
            writer.write(annotated)
            frames_written += 1
            if limit is not None and frames_written >= limit:
                break
            ok, frame = capture.read()
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        files.close()

    print(f"Saved {frames_written} frames to {args.output}")
    if counter is not None:
        print(f"Saved {counter.totals} to {csv_path}")


if __name__ == "__main__":
    main()
