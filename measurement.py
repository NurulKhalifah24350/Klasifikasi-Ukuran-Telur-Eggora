from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / "pribadi" / "multi telur"
MODEL_PATH = ROOT / "models" / "best.pt"
MEASUREMENT_DIR = ROOT / "measurement"
DEBUG_DIR = ROOT / "measurement_debug"
CSV_PATH = MEASUREMENT_DIR / "measurements.csv"
MARKER_SIDE_CM = 5.0
ARUCO_DICTIONARY_NAME = "DICT_4X4_50"
MIN_MARKER_SIDE_PX = 20.0
MIN_MARKER_SIDE_RATIO = 0.35
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
CSV_FIELDS = [
    "image_name",
    "marker_id",
    "marker_dictionary",
    "marker_corners_px",
    "marker_side_cm",
    "marker_side_lengths_px",
    "marker_side_px",
    "pixels_per_cm",
    "egg_width_px",
    "egg_height_px",
    "egg_diameter_px",
    "egg_diameter_cm",
    "measurement_status",
    "review_reason",
    "detection_confidence",
]


@dataclass
class Marker:
    marker_id: int
    corners: np.ndarray
    side_lengths: list[float]
    side_px: float
    valid: bool
    reason: str


def detect_marker(image: np.ndarray, detector: cv2.aruco.ArucoDetector) -> tuple[Marker | None, str]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None or len(ids) == 0:
        return None, "No ArUco marker detected with DICT_4X4_50"

    candidates: list[Marker] = []
    for marker_id, corner_array in zip(ids.flatten(), corners):
        points = corner_array.reshape(4, 2).astype(float)
        lengths = np.linalg.norm(points - np.roll(points, -1, axis=0), axis=1)
        side_px = float(np.mean(lengths))
        min_ratio = float(np.min(lengths) / np.max(lengths)) if np.max(lengths) else 0.0
        area = abs(float(cv2.contourArea(points.astype(np.float32))))
        valid = (
            np.isfinite(lengths).all()
            and float(np.min(lengths)) >= MIN_MARKER_SIDE_PX
            and min_ratio >= MIN_MARKER_SIDE_RATIO
            and area > 0
        )
        reason = "" if valid else "Marker quadrilateral too small, degenerate, or strongly distorted"
        candidates.append(
            Marker(
                marker_id=int(marker_id),
                corners=points,
                side_lengths=[float(value) for value in lengths],
                side_px=side_px,
                valid=valid,
                reason=reason,
            )
        )

    valid_candidates = [candidate for candidate in candidates if candidate.valid]
    if not valid_candidates:
        return candidates[0], candidates[0].reason
    valid_candidates.sort(key=lambda candidate: candidate.side_px, reverse=True)
    chosen = valid_candidates[0]
    if len(valid_candidates) > 1 and len({candidate.marker_id for candidate in valid_candidates}) > 1:
        return chosen, "Multiple valid markers with different IDs; scale is ambiguous"
    return chosen, ""


def segment_egg(
    image: np.ndarray, box: tuple[float, float, float, float]
) -> tuple[np.ndarray | None, tuple[int, int, int, int] | None, float | None, tuple[tuple[int, int], tuple[int, int]] | None, str]:
    image_height, image_width = image.shape[:2]
    bx1, by1, bx2, by2 = box
    box_width = bx2 - bx1
    box_height = by2 - by1
    if box_width <= 0 or box_height <= 0:
        return None, None, None, None, "Detection box has non-positive dimensions"
    padding = max(4, int(max(box_width, box_height) * 0.06))
    x1 = max(0, int(math.floor(bx1)) - padding)
    y1 = max(0, int(math.floor(by1)) - padding)
    x2 = min(image_width, int(math.ceil(bx2)) + padding)
    y2 = min(image_height, int(math.ceil(by2)) + padding)
    if x1 == 0 or y1 == 0 or x2 == image_width or y2 == image_height:
        return None, None, None, None, "Detection ROI is clipped by the image boundary"

    crop = image[y1:y2, x1:x2]
    crop_height, crop_width = crop.shape[:2]
    margin = max(2, int(min(crop_width, crop_height) * 0.04))
    rect_width = crop_width - 2 * margin
    rect_height = crop_height - 2 * margin
    if rect_width < 2 or rect_height < 2:
        return None, None, None, None, "Detection ROI is too small for segmentation"

    mask = np.zeros((crop_height, crop_width), dtype=np.uint8)
    background_model = np.zeros((1, 65), dtype=np.float64)
    foreground_model = np.zeros((1, 65), dtype=np.float64)
    try:
        cv2.grabCut(
            crop,
            mask,
            (margin, margin, rect_width, rect_height),
            background_model,
            foreground_model,
            5,
            cv2.GC_INIT_WITH_RECT,
        )
    except cv2.error as error:
        return None, None, None, None, f"GrabCut failed: {error.err}"

    binary = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None, None, None, "Segmentation produced no foreground contour"
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 3 or cv2.contourArea(contour) <= 0:
        return None, None, None, None, "Foreground contour is degenerate"

    local_x, local_y, width_px, height_px = cv2.boundingRect(contour)
    right = local_x + width_px - 1
    bottom = local_y + height_px - 1
    if (
        local_x <= margin
        or local_y <= margin
        or right >= crop_width - margin - 1
        or bottom >= crop_height - margin - 1
    ):
        return None, None, None, None, "Foreground contour touches GrabCut initialization boundary"

    hull = cv2.convexHull(contour).reshape(-1, 2).astype(float)
    max_distance_squared = -1.0
    endpoints: tuple[tuple[int, int], tuple[int, int]] | None = None
    for index, point in enumerate(hull):
        distances = np.sum((hull - point) ** 2, axis=1)
        farthest = int(np.argmax(distances))
        if float(distances[farthest]) > max_distance_squared:
            max_distance_squared = float(distances[farthest])
            first = (int(round(point[0] + x1)), int(round(point[1] + y1)))
            second = (int(round(hull[farthest, 0] + x1)), int(round(hull[farthest, 1] + y1)))
            endpoints = (first, second)

    diameter_px = math.sqrt(max_distance_squared)
    bbox = (x1 + local_x, y1 + local_y, width_px, height_px)
    full_contour = contour + np.array([[[x1, y1]]], dtype=contour.dtype)
    return full_contour, bbox, diameter_px, endpoints, ""


def empty_row(image_name: str, marker: Marker | None, reason: str) -> dict[str, str | int | float]:
    return {
        "image_name": image_name,
        "marker_id": "" if marker is None else marker.marker_id,
        "marker_dictionary": ARUCO_DICTIONARY_NAME if marker is not None else "",
        "marker_corners_px": "" if marker is None else json_compact(marker.corners.round(2).tolist()),
        "marker_side_cm": MARKER_SIDE_CM if marker is not None else "",
        "marker_side_lengths_px": "" if marker is None else json_compact([round(value, 3) for value in marker.side_lengths]),
        "marker_side_px": "" if marker is None else round(marker.side_px, 3),
        "pixels_per_cm": "" if marker is None or not marker.valid else round(marker.side_px / MARKER_SIDE_CM, 6),
        "egg_width_px": "",
        "egg_height_px": "",
        "egg_diameter_px": "",
        "egg_diameter_cm": "",
        "measurement_status": "NEEDS_REVIEW",
        "review_reason": reason,
        "detection_confidence": "",
    }


def json_compact(value: object) -> str:
    import json

    return json.dumps(value, separators=(",", ":"), ensure_ascii=True)


def process_image(path: Path, model: YOLO, detector: cv2.aruco.ArucoDetector) -> tuple[list[dict[str, str | int | float]], np.ndarray, Marker | None, bool, int]:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        return [empty_row(path.name, None, "Image could not be decoded by OpenCV")], np.zeros((480, 640, 3), np.uint8), None, False, 0

    preview = image.copy()
    marker, marker_reason = detect_marker(image, detector)
    marker_valid = marker is not None and marker.valid and not marker_reason
    if marker is not None:
        points = np.rint(marker.corners).astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(preview, [points], True, (255, 180, 0) if marker_valid else (0, 165, 255), 2)
        for index, point in enumerate(marker.corners):
            xy = tuple(np.rint(point).astype(int))
            cv2.circle(preview, xy, 4, (255, 180, 0), -1)
            cv2.putText(preview, str(index + 1), (xy[0] + 4, xy[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 180, 0), 1)
        marker_text = f"ArUco {marker.marker_id} side={marker.side_px:.1f}px" if marker_valid else f"ArUco REVIEW: {marker_reason}"
        cv2.putText(preview, marker_text, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 180, 0), 2)
    else:
        cv2.putText(preview, "ArUco NEEDS_REVIEW", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)

    result = model.predict(source=image, imgsz=640, save=False, show=False, verbose=False)[0]
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        reason = marker_reason or "YOLO found no candidate egg bounding boxes"
        row = empty_row(path.name, marker, reason)
        return [row], preview, marker, marker_valid, 0

    rows: list[dict[str, str | int | float]] = []
    for index, detection in enumerate(boxes):
        box = tuple(float(value) for value in detection.xyxy[0].tolist())
        confidence = float(detection.conf[0].item())
        contour, bbox, diameter_px, endpoints, segmentation_reason = segment_egg(image, box)
        reasons = [reason for reason in (marker_reason, segmentation_reason if contour is None else "") if reason]
        status = "MEASURED" if marker_valid and contour is not None else "NEEDS_REVIEW"
        pixels_per_cm = marker.side_px / MARKER_SIDE_CM if marker_valid and marker is not None else None
        diameter_cm = diameter_px / pixels_per_cm if diameter_px is not None and pixels_per_cm else None

        if bbox is not None:
            x, y, width, height = bbox
            cv2.rectangle(preview, (x, y), (x + width, y + height), (0, 200, 255), 1)
        else:
            x1, y1, x2, y2 = (int(round(value)) for value in box)
            cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 165, 255), 1)

        if contour is not None and bbox is not None and diameter_px is not None:
            color = (0, 255, 0) if status == "MEASURED" else (0, 165, 255)
            cv2.drawContours(preview, [contour], -1, color, 2)
            if endpoints is not None:
                cv2.line(preview, endpoints[0], endpoints[1], (0, 0, 255), 2)
            label = f"{diameter_px:.1f}px"
            if diameter_cm is not None:
                label += f" {diameter_cm:.2f}cm"
            cv2.putText(preview, label, (bbox[0], max(18, bbox[1] - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        width_value = bbox[2] if bbox is not None and contour is not None else ""
        height_value = bbox[3] if bbox is not None and contour is not None else ""
        diameter_value = round(diameter_px, 3) if diameter_px is not None and contour is not None else ""
        rows.append(
            {
                "image_name": path.name,
                "marker_id": "" if marker is None else marker.marker_id,
                "marker_dictionary": ARUCO_DICTIONARY_NAME if marker is not None else "",
                "marker_corners_px": "" if marker is None else json_compact(marker.corners.round(2).tolist()),
                "marker_side_cm": MARKER_SIDE_CM if marker is not None else "",
                "marker_side_lengths_px": "" if marker is None else json_compact([round(value, 3) for value in marker.side_lengths]),
                "marker_side_px": "" if marker is None else round(marker.side_px, 3),
                "pixels_per_cm": "" if pixels_per_cm is None else round(pixels_per_cm, 6),
                "egg_width_px": width_value,
                "egg_height_px": height_value,
                "egg_diameter_px": diameter_value,
                "egg_diameter_cm": round(diameter_cm, 4) if diameter_cm is not None else "",
                "measurement_status": status,
                "review_reason": "; ".join(reasons),
                "detection_confidence": round(confidence, 6),
            }
        )
        box_label = f"candidate {index + 1}: {status}"
        cv2.putText(preview, box_label, (int(box[0]), max(40, int(box[1]) - 22)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 165, 255), 1)

    return rows, preview, marker, marker_valid, len(boxes)


def main() -> None:
    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(f"Input folder not found: {IMAGE_DIR}")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"YOLO model not found: {MODEL_PATH}")
    if not hasattr(cv2, "aruco"):
        raise RuntimeError("OpenCV ArUco module is unavailable")

    image_paths = sorted(path for path in IMAGE_DIR.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    if not image_paths:
        raise FileNotFoundError(f"No supported images found in: {IMAGE_DIR}")

    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, ARUCO_DICTIONARY_NAME))
    detector = cv2.aruco.ArucoDetector(dictionary)
    model = YOLO(str(MODEL_PATH))
    if model.task != "detect":
        raise RuntimeError(f"Expected object detection model, received task={model.task}")

    all_rows: list[dict[str, str | int | float]] = []
    image_statuses: list[tuple[str, bool, int]] = []
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    MEASUREMENT_DIR.mkdir(parents=True, exist_ok=True)

    for image_path in image_paths:
        try:
            rows, preview, marker, marker_valid, detections = process_image(image_path, model, detector)
        except Exception as error:
            rows = [empty_row(image_path.name, None, f"Processing failed: {type(error).__name__}: {error}")]
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            preview = image if image is not None else np.zeros((480, 640, 3), np.uint8)
            marker = None
            marker_valid = False
            detections = 0
            cv2.putText(preview, "NEEDS_REVIEW", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        all_rows.extend(rows)
        image_statuses.append((image_path.name, marker_valid, detections))
        debug_path = DEBUG_DIR / f"{image_path.stem}_measurement.jpg"
        if not cv2.imwrite(str(debug_path), preview):
            print(f"WARNING: Could not write debug preview: {debug_path}")

    with CSV_PATH.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)

    measured = [row for row in all_rows if row["measurement_status"] == "MEASURED"]
    diameters = [float(row["egg_diameter_cm"]) for row in measured]
    marker_count = sum(1 for _, valid, _ in image_statuses if valid)
    marker_image_count = len({str(row["image_name"]) for row in all_rows if row["marker_id"] != ""})
    review_rows = [row for row in all_rows if row["measurement_status"] == "NEEDS_REVIEW"]
    review_image_count = len({str(row["image_name"]) for row in review_rows})
    detected_eggs = sum(detections for _, _, detections in image_statuses)

    print("=== AUDIT ===")
    print(f"Jumlah foto: {len(image_paths)}")
    print(f"Jumlah ArUco terdeteksi: {marker_image_count}")
    print(f"Jumlah foto valid (marker): {marker_count}")
    print(f"Jumlah foto dengan NEEDS_REVIEW: {review_image_count}")
    print(f"Jumlah objek NEEDS_REVIEW: {len(review_rows)}")
    print(f"Dictionary: {ARUCO_DICTIONARY_NAME} (marker ID 0 juga terdeteksi identik pada DICT_4X4_100/250/1000)")
    ids = sorted({int(row["marker_id"]) for row in all_rows if row["marker_id"] != ""})
    print(f"Marker ID: {ids}")
    print("=== PENGUKURAN ===")
    print(f"Jumlah telur kandidat YOLO: {detected_eggs}")
    print(f"Jumlah diameter terukur: {len(diameters)}")
    if diameters:
        print(f"Diameter minimum (cm): {min(diameters):.4f}")
        print(f"Diameter maksimum (cm): {max(diameters):.4f}")
        print(f"Diameter rata-rata (cm): {sum(diameters) / len(diameters):.4f}")
        print(f"Diameter median (cm): {float(np.median(diameters)):.4f}")
    else:
        print("Diameter minimum/maksimum/rata-rata/median: Tidak tersedia; segmentasi atau kalibrasi belum lolos review")
    print(f"CSV: {CSV_PATH}")
    print(f"Debug previews: {DEBUG_DIR}")


if __name__ == "__main__":
    main()