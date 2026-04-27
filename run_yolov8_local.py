from pathlib import Path
import argparse
import os
from datetime import datetime

import cv2
import mysql.connector
from ultralytics import YOLO
from dotenv import load_dotenv
from salon_vision_db import DetectionRow, get_connection, save_model_result


def parse_source(value: str):
    """Convert webcam sources like '0' to int, keep file paths/URLs as str."""
    if value.isdigit():
        return int(value)
    return value


def run_inference(
    model_path: Path,
    source,
    conf: float,
    show: bool,
    save: bool,
    person_only: bool,
    line_width: int,
):
    model = YOLO(str(model_path))
    # Always restrict yolov8s to person class (COCO class 0).
    classes_arg = [0] if model_path.name.lower() == "yolov8s.pt" or person_only else None
    model.predict(
        source=source,
        conf=conf,
        show=show,
        save=save,
        classes=classes_arg,
        name=f"predict_{model_path.stem}",
        line_width=line_width,
    )


def draw_boxes(frame, result, names, color, label_prefix, line_width: int, font_scale: float):
    """Draw YOLO boxes on a frame."""
    if result.boxes is None:
        return
    for box in result.boxes:
        xyxy = box.xyxy[0].tolist()
        x1, y1, x2, y2 = [int(v) for v in xyxy]
        cls_id = int(box.cls[0].item()) if box.cls is not None else -1
        conf = float(box.conf[0].item()) if box.conf is not None else 0.0
        class_name = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
        label = f"{label_prefix}:{class_name} {conf:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, line_width)
        cv2.putText(
            frame,
            label,
            (x1, max(0, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            max(1, line_width - 1),
            cv2.LINE_AA,
        )


def _collect_labels(result, names, min_conf: float) -> list[str]:
    labels: list[str] = []
    if result.boxes is None:
        return labels
    for box in result.boxes:
        conf = float(box.conf[0].item()) if box.conf is not None else 0.0
        if conf < min_conf:
            continue
        cls_id = int(box.cls[0].item()) if box.cls is not None else -1
        label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
        normalized = str(label).strip().lower().replace("_", " ").replace("-", " ")
        labels.append(normalized)
    return labels


def _has_any_label(result, names, target_labels: set[str], min_conf: float) -> bool:
    if result.boxes is None:
        return False
    for box in result.boxes:
        conf = float(box.conf[0].item()) if box.conf is not None else 0.0
        if conf < min_conf:
            continue
        cls_id = int(box.cls[0].item()) if box.cls is not None else -1
        label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
        normalized = str(label).strip().lower().replace("_", " ").replace("-", " ")
        if normalized in target_labels:
            return True
    return False


def _find_service_ids() -> dict[str, int]:
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute("SELECT id, name FROM services")
        rows = cur.fetchall()
    finally:
        cur.close()
        conn.close()

    out: dict[str, int] = {}
    for sid, name in rows:
        normalized = str(name).strip().lower().replace("-", " ")
        if normalized in {"brushing"}:
            out["brushing"] = int(sid)
        if normalized in {"hair cut", "haircut"}:
            out["hair cut"] = int(sid)
    return out


def _save_confirmed_services(
    confirmed: dict[str, float],
    source,
    total_frames: int,
):
    if not os.environ.get("MYSQL_USER"):
        print("MYSQL_USER not set; skipping DB save for confirmed services.")
        return

    service_ids = _find_service_ids()
    if not service_ids:
        print("No matching services found in DB. Expected names: 'brushing', 'hair cut'.")
        return

    conn = get_connection()
    try:
        for service_name, detected_seconds in confirmed.items():
            service_id = service_ids.get(service_name)
            if service_id is None:
                print(f"Service '{service_name}' not found in services table; skipping.")
                continue
            row = DetectionRow(
                service_id=service_id,
                event_datetime=datetime.now(),
                image_path=str(source),
                label=f"confirmed_service:{service_name}",
                confidence=detected_seconds,
                bbox={"rule_detected_seconds": round(detected_seconds, 3), "total_frames": total_frames},
            )
            try:
                save_model_result(conn, row, extended_columns=True, commit=True)
                print(
                    f"Saved to model_results (extended) -> service='{service_name}', detected_seconds={detected_seconds:.2f}"
                )
            except mysql.connector.Error as e:
                conn.rollback()
                if "unknown column" in str(e).lower():
                    # Current table schema has only service_id + datetime.
                    minimal_row = DetectionRow(
                        service_id=service_id,
                        event_datetime=row.event_datetime,
                    )
                    save_model_result(conn, minimal_row, extended_columns=False, commit=True)
                    print(
                        f"Saved to model_results (minimal) -> service='{service_name}', detected_seconds={detected_seconds:.2f}"
                    )
                else:
                    raise
    except mysql.connector.Error as e:
        conn.rollback()
        print(f"Failed to save service result to DB: {e}")
    finally:
        conn.close()


def run_combined_inference(
    source,
    conf: float,
    show: bool,
    save: bool,
    person_only: bool,
    line_width: int,
    font_scale: float,
    display_scale: float,
    max_frames: int,
    min_service_seconds: float,
):
    best_model_path = Path("best.pt")
    y8s_model_path = Path("yolov8s.pt")
    missing = [str(path) for path in [best_model_path, y8s_model_path] if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required models for --both-models: " + ", ".join(missing))

    best_model = YOLO(str(best_model_path))
    y8s_model = YOLO(str(y8s_model_path))

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {source}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps > 0 else 25

    writer = None
    output_path = None
    if save:
        output_dir = Path("runs") / "detect" / "predict_combined"
        output_dir.mkdir(parents=True, exist_ok=True)
        source_name = "webcam.mp4" if isinstance(source, int) else f"{Path(source).stem}_combined.mp4"
        output_path = output_dir / source_name

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )

    frames_total = 0
    brushing_frames = 0
    haircut_frames = 0
    min_conf_for_person_rule = max(conf, 0.5)
    min_conf_for_hair_dryer_rule = 0.5
    min_conf_for_scissors_rule = 0.4
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames_total += 1
        if max_frames > 0 and frames_total > max_frames:
            break

        best_result = best_model.predict(frame, conf=conf, verbose=False)[0]
        y8s_result = y8s_model.predict(
            frame,
            conf=conf,
            classes=[0],
            verbose=False,
        )[0]

        y8s_labels = _collect_labels(y8s_result, y8s_model.names, min_conf_for_person_rule)
        person_count = y8s_labels.count("person")
        has_hair_dryer = _has_any_label(
            best_result,
            best_model.names,
            {"hair drier", "hair dryer"},
            min_conf=min_conf_for_hair_dryer_rule,
        )
        has_scissors = _has_any_label(
            best_result,
            best_model.names,
            {"scissors", "scissor"},
            min_conf=min_conf_for_scissors_rule,
        )
        if person_count >= 2 and has_hair_dryer:
            brushing_frames += 1
        if person_count >= 2 and has_scissors:
            haircut_frames += 1

        combined = frame.copy()
        draw_boxes(combined, best_result, best_model.names, (0, 255, 0), "best", line_width, font_scale)
        draw_boxes(combined, y8s_result, y8s_model.names, (0, 0, 255), "y8s", line_width, font_scale)

        if show:
            view_frame = combined
            if display_scale != 1.0:
                view_frame = cv2.resize(combined, None, fx=display_scale, fy=display_scale)
            cv2.imshow("Combined Detection (best + yolov8s)", view_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        if writer is not None:
            writer.write(combined)

    cap.release()
    if writer is not None:
        writer.release()
    if show:
        cv2.destroyAllWindows()

    if output_path is not None:
        print(f"Saved combined output to: {output_path}")
    if frames_total == 0:
        print("No frames processed; skipping service confirmation.")
        return

    brushing_seconds = brushing_frames / fps
    haircut_seconds = haircut_frames / fps
    print(
        f"Service detected durations -> brushing: {brushing_seconds:.2f}s, hair cut: {haircut_seconds:.2f}s"
    )

    confirmed_services: dict[str, float] = {}
    if brushing_seconds >= min_service_seconds:
        confirmed_services["brushing"] = brushing_seconds
    if haircut_seconds >= min_service_seconds:
        confirmed_services["hair cut"] = haircut_seconds

    if confirmed_services:
        print("Confirmed services:", ", ".join(confirmed_services.keys()))
        _save_confirmed_services(confirmed_services, source=source, total_frames=frames_total)
    else:
        print(f"No service confirmed (requires >={min_service_seconds:.1f}s qualifying detections).")


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Run local inference with a trained YOLOv8 model."
    )
    parser.add_argument(
        "--model",
        default="best.pt",
        help="Path to YOLO model weights (default: best.pt)",
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Input source: webcam index (e.g. 0), image path, video path, or folder",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="Confidence threshold (default: 0.35)",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show live preview window",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save inference outputs to runs/detect",
    )
    parser.add_argument(
        "--person-only",
        action="store_true",
        help="Detect only person class (useful with COCO models like yolov8s.pt)",
    )
    parser.add_argument(
        "--both-models",
        action="store_true",
        help="Run on both best.pt and yolov8s.pt using the same source",
    )
    parser.add_argument(
        "--line-width",
        type=int,
        default=4,
        help="Bounding box thickness for better visibility (default: 4)",
    )
    parser.add_argument(
        "--font-scale",
        type=float,
        default=0.8,
        help="Label text size for better visibility (default: 0.8)",
    )
    parser.add_argument(
        "--display-scale",
        type=float,
        default=1.4,
        help="Preview window scale factor when --show is used (default: 1.4)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Stop after N frames for quick tests (0 means no limit)",
    )
    parser.add_argument(
        "--min-service-seconds",
        type=float,
        default=3.0,
        help="Confirm a service if qualifying detections last at least this many seconds (default: 3.0)",
    )

    args = parser.parse_args()
    if args.line_width < 1:
        raise ValueError("--line-width must be >= 1")
    if args.font_scale <= 0:
        raise ValueError("--font-scale must be > 0")
    if args.display_scale <= 0:
        raise ValueError("--display-scale must be > 0")
    if args.max_frames < 0:
        raise ValueError("--max-frames must be >= 0")
    if args.min_service_seconds <= 0:
        raise ValueError("--min-service-seconds must be > 0")

    source = parse_source(args.source)
    if args.both_models:
        run_combined_inference(
            source=source,
            conf=args.conf,
            show=args.show,
            save=args.save,
            person_only=args.person_only,
            line_width=args.line_width,
            font_scale=args.font_scale,
            display_scale=args.display_scale,
            max_frames=args.max_frames,
            min_service_seconds=args.min_service_seconds,
        )
    else:
        model_path = Path(args.model)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}. Make sure it exists "
                "or pass --model with the correct path."
            )
        run_inference(
            model_path=model_path,
            source=source,
            conf=args.conf,
            show=args.show,
            save=args.save,
            person_only=args.person_only,
            line_width=args.line_width,
        )


if __name__ == "__main__":
    main()
