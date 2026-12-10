import argparse
import csv
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import cv2
from ultralytics import YOLO

from roi_events import RoiConfig, RoiEvents
from vehicle_counter import VehicleCounter


def main():
    parser = argparse.ArgumentParser(description="Draw vehicle detections on a video.")
    parser.add_argument("input", type=Path, nargs="?", default=Path("traffic.mp4"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--device", choices=("cpu", "mps"), help="Inference device.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--count", action="store_true", help="Track vehicles and count line crossings.")
    mode.add_argument("--roi-config", type=Path, help="Track vehicles and record ROI events using this JSON file.")
    parser.add_argument("--line-x", type=float, default=0.5, help="Vertical line position as a fraction of frame width.")
    args = parser.parse_args()
    if args.output is None:
        output_name = "traffic_counted.mp4" if args.count else "traffic_detected.mp4"
        args.output = Path("traffic_roi.mp4" if args.roi_config else output_name)
    csv_path = args.output.with_suffix(".csv") if args.count else None
    events_path = args.output.with_suffix(".events.csv") if args.roi_config else None
    paths = [path for path in (args.input, args.output, csv_path, events_path, args.roi_config) if path is not None]
    if len({path.resolve() for path in paths}) != len(paths):
        parser.error("Input, configuration, and output paths must be different files.")
    if args.seconds is not None and args.seconds <= 0:
        parser.error("--seconds must be positive.")
    if not 0 < args.line_x < 1:
        parser.error("--line-x must be between 0 and 1.")
    try:
        roi_config = RoiConfig.load(args.roi_config) if args.roi_config else None
    except (OSError, ValueError, OverflowError) as error:
        parser.error(f"Invalid ROI configuration: {error}")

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
        roi = None
        if csv_path is not None:
            counter = VehicleCounter(round((size[0] - 1) * args.line_x))
            crossing_log = csv.writer(files.enter_context(csv_path.open("w", newline="", encoding="utf-8")))
            crossing_log.writerow(["time_seconds", "track_id", "vehicle_type", "direction"])
        if roi_config is not None:
            roi = RoiEvents(roi_config.pixel_bounds(*size), roi_config.dwell_seconds, fps)
            event_log = csv.writer(files.enter_context(events_path.open("w", newline="", encoding="utf-8")))
            event_log.writerow(["time_seconds", "frame_index", "track_id", "vehicle_type", "event"])

        frames_written = 0
        limit = max(1, round(args.seconds * fps)) if args.seconds is not None else None
        processing_started = perf_counter()
        while ok:
            resized = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            if counter is None and roi is None:
                result = model.predict(resized, classes=classes, device=args.device, verbose=False)[0]
            else:
                result = model.track(resized, persist=True, tracker="bytetrack.yaml",
                                     classes=classes, device=args.device, verbose=False)[0]
                if result.boxes.id is not None:
                    track_ids = result.boxes.id.int().tolist()
                    vehicle_classes = result.boxes.cls.int().tolist()
                    centers = result.boxes.xywh[:, :2].tolist()
                    time_seconds = f"{frames_written / fps:.3f}"
                    for track_id, vehicle_class, (center_x, center_y) in zip(track_ids, vehicle_classes, centers):
                        vehicle_name = model.names[vehicle_class]
                        if counter is not None:
                            direction = counter.observe(track_id, center_x)
                            if direction is not None:
                                crossing_log.writerow([time_seconds, track_id, vehicle_name, direction])
                        else:
                            event = roi.observe(track_id, center_x, center_y, frames_written)
                            if event is not None:
                                event_log.writerow([time_seconds, frames_written, track_id, vehicle_name, event])
            annotated = result.plot()
            if counter is not None:
                counter.draw(annotated)
            if roi is not None:
                x_min, y_min, x_max, y_max = map(round, roi.bounds)
                cv2.rectangle(annotated, (x_min, y_min), (x_max, y_max), (0, 255, 255), 2)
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

    elapsed = perf_counter() - processing_started
    print(f"Saved {frames_written} frames to {args.output} at {fps:.3f} playback FPS")
    print(f"Processing: {frames_written / elapsed:.2f} FPS ({elapsed:.2f} s)")
    if counter is not None:
        print(f"Saved {counter.totals} to {csv_path}")
    if events_path is not None:
        print(f"Saved ROI events to {events_path}")


if __name__ == "__main__":
    main()
