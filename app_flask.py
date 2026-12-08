import os
import socket
import uuid
import math
import json
import sqlite3
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, redirect, render_template, request, url_for
from PIL import Image, ImageOps
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best.pt"
UPLOAD_FOLDER = ROOT / "uploads"
RESULT_FOLDER = ROOT / "static" / "results"
DB_PATH = ROOT / "histori.db"
UPLOAD_FOLDER.mkdir(exist_ok=True, parents=True)
RESULT_FOLDER.mkdir(exist_ok=True, parents=True)

EXPECTED_NAMES = {
    0: "Ekstra Besar",
    1: "Jumbo",
    2: "Besar",
    3: "Sedang",
    4: "Kecil",
}

CLASS_COLORS_BGR = {
    0: (255, 0, 255),
    1: (0, 165, 255),
    2: (0, 255, 255),
    3: (255, 0, 0),
    4: (0, 200, 0),
}
DISPLAY_BOX_PADDING_RATIO = 0.04


def box_iou_xyxy(box_a: list[float], box_b: list[float]) -> float:
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
    area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
    union = area_a + area_b - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union


def filter_duplicate_boxes(boxes) -> object:
    if boxes is None or len(boxes) <= 1:
        return boxes

    sorted_indices = np.argsort(boxes.conf.cpu().numpy().flatten())[::-1].tolist()
    selected_indices: list[int] = []
    for index in sorted_indices:
        current_xyxy = boxes[index].xyxy[0].tolist()
        duplicate = False
        for kept_index in selected_indices:
            kept_xyxy = boxes[kept_index].xyxy[0].tolist()
            overlap = box_iou_xyxy(current_xyxy, kept_xyxy)
            if overlap >= 0.85 and float(boxes[index].conf[0]) <= float(boxes[kept_index].conf[0]):
                duplicate = True
                break
        if not duplicate:
            selected_indices.append(index)

    return boxes[selected_indices]


def tighten_detection_box(image: np.ndarray, box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = [float(value) for value in box]
    if x2 <= x1 or y2 <= y1:
        return box

    margin = 0.12
    shrink_box = (
        x1 + (x2 - x1) * margin,
        y1 + (y2 - y1) * margin,
        x2 - (x2 - x1) * margin,
        y2 - (y2 - y1) * margin,
    )

    image_h, image_w = image.shape[:2]
    pad = 6
    x0 = max(0, int(math.floor(x1)) - pad)
    y0 = max(0, int(math.floor(y1)) - pad)
    x_end = min(image_w, int(math.ceil(x2)) + pad)
    y_end = min(image_h, int(math.ceil(y2)) + pad)
    crop = image[y0:y_end, x0:x_end]
    if crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 8:
        return shrink_box

    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    if gray.size == 0:
        return shrink_box

    threshold_value = max(30, int(np.median(gray) * 0.9))
    _, mask = cv2.threshold(gray, threshold_value, 255, cv2.THRESH_BINARY_INV)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return shrink_box

    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) <= 10:
        return shrink_box

    local_x, local_y, local_w, local_h = cv2.boundingRect(contour)
    tight_x1 = float(x0 + local_x)
    tight_y1 = float(y0 + local_y)
    tight_x2 = float(x0 + local_x + local_w)
    tight_y2 = float(y0 + local_y + local_h)

    tight_x1 = max(float(x1), min(float(image_w - 1), tight_x1))
    tight_y1 = max(float(y1), min(float(image_h - 1), tight_y1))
    tight_x2 = min(float(x2), max(float(x1) + 1.0, tight_x2))
    tight_y2 = min(float(y2), max(float(y1) + 1.0, tight_y2))

    final_box = (tight_x1, tight_y1, tight_x2, tight_y2)
    if final_box[2] <= final_box[0] or final_box[3] <= final_box[1]:
        return shrink_box

    width = final_box[2] - final_box[0]
    height = final_box[3] - final_box[1]
    if width <= 0 or height <= 0:
        return shrink_box
    if width < (x2 - x1) * 0.35 and height < (y2 - y1) * 0.35:
        return shrink_box
    if width < 12 or height < 12:
        return shrink_box
    if (final_box[2] - final_box[0]) < (x2 - x1) and (final_box[3] - final_box[1]) < (y2 - y1):
        return final_box
    return shrink_box


def detect_aruco_scale(image_rgb: np.ndarray) -> float | None:
    if not hasattr(cv2, "aruco"):
        return None

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    detector = cv2.aruco.ArucoDetector(dictionary)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None or len(ids) == 0:
        return None

    best_side_px = 0.0
    for marker_corners in corners:
        pts = marker_corners[0].astype(float)
        lengths = np.linalg.norm(pts - np.roll(pts, -1, axis=0), axis=1)
        if lengths.size == 0:
            continue
        side_px = float(np.mean(lengths))
        if side_px > best_side_px:
            best_side_px = side_px
    if best_side_px <= 20:
        return None
    return best_side_px / 5.0


# ---------------------------------------------------------------------------
# Penyaring objek bukan telur (dipakai setelah YOLO, sebelum hasil ditampilkan)
# Ubah angka di bawah ini jika telur asli ikut tertolak (longgarkan)
# atau objek bukan telur masih lolos (perketat).
# ---------------------------------------------------------------------------
CONF_THRESHOLD = 0.10
MIN_ACCEPT_CONF = CONF_THRESHOLD
FALLBACK_CONF_THRESHOLD = 0.15
FALLBACK_CONFIRMATION_IOU = 0.5
USE_EGG_FILTER = False        # Heuristik bentuk/permukaan dapat menolak telur yang sudah dikenali YOLO.
MIN_BOX_AREA_RATIO = 0.002    # luas kotak minimal terhadap luas gambar
MIN_BOX_ASPECT = 0.50         # sisi pendek / sisi panjang kotak
MAX_EDGE_DENSITY = 0.08       # telur permukaannya halus (sekitar 0.00-0.03); teks/ilustrasi 0.10-0.20
CHECK_MAX_SIDE = 100          # area dalam kotak diperkecil ke maksimal sisi ini agar tidak tergantung resolusi foto
# Pemeriksaan bentuk hanya MENOLAK jika bentuknya jelas bukan telur.
# Jika segmentasi tidak meyakinkan (telur putih di meja putih, telur bersentuhan) dianggap lolos.
REJECT_FILL_BELOW = 0.42      # luas objek / luas kotak (elips ideal = 0.785)
REJECT_SOLIDITY_BELOW = 0.80  # telur cembung, tidak bergerigi
DEBUG_VALIDATION = True       # cetak alasan penolakan di terminal


def _reject(reason: str) -> bool:
    if DEBUG_VALIDATION:
        print("Ditolak (bukan telur):", reason)
    return False


def looks_like_egg(image_rgb: np.ndarray, box: tuple[float, float, float, float]) -> bool:
    image_h, image_w = image_rgb.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    width, height = x2 - x1, y2 - y1
    if width <= 0 or height <= 0:
        return _reject("kotak tidak valid")

    if (width * height) / float(image_w * image_h) < MIN_BOX_AREA_RATIO:
        return _reject("objek terlalu kecil")
    aspect = min(width, height) / max(width, height)
    if aspect < MIN_BOX_ASPECT:
        return _reject(f"rasio kotak {aspect:.2f} tidak seperti telur")

    bx1, by1 = max(0, int(round(x1))), max(0, int(round(y1)))
    bx2, by2 = min(image_w, int(round(x2))), min(image_h, int(round(y2)))
    if bx2 - bx1 < 12 or by2 - by1 < 12:
        return _reject("kotak terlalu sempit")

    # 1) Kehalusan permukaan. Bagian tengah kotak diperkecil ke ukuran tetap supaya noise kamera
    #    dan resolusi foto tidak berpengaruh. Teks, pola, dan ilustrasi penuh tepi tajam.
    inner_x, inner_y = int((bx2 - bx1) * 0.15), int((by2 - by1) * 0.15)
    inner = image_rgb[by1 + inner_y:by2 - inner_y, bx1 + inner_x:bx2 - inner_x]
    if inner.size == 0:
        return _reject("area dalam kosong")
    inner_gray = cv2.cvtColor(inner, cv2.COLOR_RGB2GRAY)
    longest = max(inner_gray.shape)
    if longest > CHECK_MAX_SIDE:
        factor = CHECK_MAX_SIDE / longest
        inner_gray = cv2.resize(inner_gray, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    inner_gray = cv2.GaussianBlur(inner_gray, (3, 3), 0)
    edge_density = float(np.count_nonzero(cv2.Canny(inner_gray, 60, 150))) / inner_gray.size
    if edge_density > MAX_EDGE_DENSITY:
        return _reject(f"permukaan terlalu banyak tepi ({edge_density:.2f})")

    # 2) Bentuk. Pisahkan objek dari latar sekitarnya; tolak hanya jika jelas bukan elips.
    pad_x, pad_y = int(width * 0.35), int(height * 0.35)
    ex1, ey1 = max(0, bx1 - pad_x), max(0, by1 - pad_y)
    ex2, ey2 = min(image_w, bx2 + pad_x), min(image_h, by2 + pad_y)
    region = image_rgb[ey1:ey2, ex1:ex2]
    shrink = 160.0 / max(region.shape[:2])
    if shrink < 1.0:
        region = cv2.resize(region, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
    else:
        shrink = 1.0
    rx1, ry1 = (bx1 - ex1) * shrink, (by1 - ey1) * shrink
    rx2, ry2 = (bx2 - ex1) * shrink, (by2 - ey1) * shrink
    box_w, box_h = rx2 - rx1, ry2 - ry1

    lab = cv2.cvtColor(region, cv2.COLOR_RGB2LAB).astype(np.float32)
    ring = np.ones(region.shape[:2], dtype=bool)
    ring[int(ry1):int(ry2), int(rx1):int(rx2)] = False
    if np.count_nonzero(ring) < 80:
        return True  # tidak ada latar untuk dibandingkan, lolos
    background = np.median(lab[ring], axis=0)
    distance = cv2.GaussianBlur(np.linalg.norm(lab - background, axis=2), (5, 5), 0)
    scaled = np.clip(distance * 4.0, 0, 255).astype(np.uint8)
    otsu, mask = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if otsu < 28:
        _, mask = cv2.threshold(scaled, 28, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    center = (float((rx1 + rx2) / 2), float((ry1 + ry2) / 2))
    candidates = [c for c in contours if cv2.pointPolygonTest(c, center, False) >= 0]
    if not candidates:
        return True  # kontras rendah, segmentasi tidak meyakinkan -> andalkan YOLO + kehalusan permukaan
    contour = max(candidates, key=cv2.contourArea)
    _, _, cw, ch = cv2.boundingRect(contour)
    if cw > box_w * 1.35 or ch > box_h * 1.35:
        return True  # objek menyatu dengan telur lain / alas, tidak bisa dinilai

    area = float(cv2.contourArea(contour))
    fill = area / (box_w * box_h)
    if fill < REJECT_FILL_BELOW:
        return _reject(f"isi kotak {fill:.2f} tidak seperti elips")
    hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
    solidity = area / hull_area if hull_area > 0 else 1.0
    if solidity < REJECT_SOLIDITY_BELOW:
        return _reject(f"kontur tidak cembung ({solidity:.2f})")
    return True


def validate_egg_candidate(image_rgb: np.ndarray, box: tuple[float, float, float, float]) -> dict[str, float] | None:
    if USE_EGG_FILTER and not looks_like_egg(image_rgb, box):
        return None
    bbox = tighten_detection_box(image_rgb, box)
    x1, y1, x2, y2 = [float(value) for value in bbox]
    width = x2 - x1
    height = y2 - y1
    if width <= 0 or height <= 0:
        return None
    if min(width, height) < 12:
        return None

    ratio = min(width, height) / max(width, height) if max(width, height) > 0 else 0.0
    if ratio < 0.35:
        return None

    image_h, image_w = image_rgb.shape[:2]
    x0 = max(0, int(math.floor(x1)))
    y0 = max(0, int(math.floor(y1)))
    x1i = min(image_w, int(math.ceil(x2)))
    y1i = min(image_h, int(math.ceil(y2)))
    crop = image_rgb[y0:y1i, x0:x1i]
    if crop.size == 0:
        return None

    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    if gray.size == 0:
        return None

    if gray.shape[0] < 8 or gray.shape[1] < 8:
        return None

    threshold_value = max(30, int(np.median(gray) * 0.85))
    _, mask = cv2.threshold(gray, threshold_value, 255, cv2.THRESH_BINARY_INV)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour_area = 0.0
    diameter_px = max(width, height)
    if contours:
        contour = max(contours, key=cv2.contourArea)
        contour_area = float(cv2.contourArea(contour))
        if contour_area > 80:
            local_x, local_y, local_w, local_h = cv2.boundingRect(contour)
            contour_ratio = min(local_w, local_h) / max(local_w, local_h) if max(local_w, local_h) > 0 else 0.0
            if contour_ratio > 0:
                ratio = max(ratio, contour_ratio)

            hull = cv2.convexHull(contour)
            if len(hull) >= 3:
                hull_points = hull.reshape(-1, 2).astype(np.float64)
                differences = hull_points[:, None, :] - hull_points[None, :, :]
                distances_squared = np.sum(differences ** 2, axis=2)
                farthest_distance_squared = float(np.max(distances_squared))

                if farthest_distance_squared > 0:
                    diameter_px = math.sqrt(farthest_distance_squared)


    if ratio < 0.35 or diameter_px <= 0:
        return None

    if contour_area > 0 and contour_area < 30:
        return None

    return {
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "width": width,
        "height": height,
        "diameter_px": float(diameter_px),
        "ratio": float(ratio),
        "area": contour_area,
    }


def build_detail_row(
    number: int,
    class_name: str,
    confidence: str,
    diameter_px: float,
    pixels_per_cm: float | None,
) -> dict[str, int | str]:
    row: dict[str, int | str] = {
        "Telur": number,
        "Kelas": class_name,
        "Confidence": confidence,
    }
    if pixels_per_cm is not None and pixels_per_cm > 0:
        row["Diameter"] = f"{diameter_px / pixels_per_cm:.2f} cm"
    return row


app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024


@lru_cache(maxsize=1)
def load_model() -> YOLO:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model tidak ditemukan: {MODEL_PATH}")
    model = YOLO(str(MODEL_PATH))
    if model.task != "detect":
        raise RuntimeError(f"Model harus object detection, tetapi task={model.task!r}")
    return model


# ---------------------------------------------------------------------------
# Model verifikator (model hasil latih dengan data negatif).
# Detektor utama (best.pt) tetap mencari semua telur; kotak yang confidence-nya
# ragu-ragu hanya dipertahankan jika model verifikator juga melihat objek di situ.
# ---------------------------------------------------------------------------
VERIFIER_PATH = ROOT / "models" / "best_negatif.pt"
VERIFY_CONF = 0.01           # ambang prediksi verifikator (sangat rendah, hanya untuk mengambil kandidat)
VERIFY_MIN_CONF = 0.05       # confidence minimal verifikator agar kotak yang ragu dianggap telur
TRUST_DETECTOR_CONF = 0.50   # confidence detektor >= ini langsung dipercaya tanpa verifikasi
VERIFY_IOU = 0.4             # minimal tumpang tindih kotak detektor dengan kotak verifikator


@lru_cache(maxsize=1)
def load_verifier() -> YOLO:
    if not VERIFIER_PATH.is_file():
        raise FileNotFoundError(f"Model verifikator tidak ditemukan: {VERIFIER_PATH}")
    return YOLO(str(VERIFIER_PATH))


def verifier_boxes(image: Image.Image) -> list[tuple[tuple[float, float, float, float], float]]:
    result = load_verifier().predict(
        source=image,
        conf=VERIFY_CONF,
        iou=IOU_THRESHOLD,
        imgsz=640,
        max_det=MAX_DET,
        verbose=False,
    )[0]
    return [
        (tuple(float(v) for v in b.xyxy[0].tolist()), float(b.conf[0]))
        for b in result.boxes
    ]


def draw_filtered_boxes(image: Image.Image, boxes, names: dict[int, str]) -> np.ndarray:
    rgb_image = np.asarray(image.convert("RGB"))
    canvas = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    image_h, image_w = rgb_image.shape[:2]
    for box in boxes:
        original_box = tuple(float(value) for value in box.xyxy[0].tolist())
        x1, y1, x2, y2 = original_box
        pad_x = max(2, int(round((x2 - x1) * DISPLAY_BOX_PADDING_RATIO)))
        pad_y = max(2, int(round((y2 - y1) * DISPLAY_BOX_PADDING_RATIO)))
        x1 = max(0, int(math.floor(x1)) - pad_x)
        y1 = max(0, int(math.floor(y1)) - pad_y)
        x2 = min(image_w - 1, int(math.ceil(x2)) + pad_x)
        y2 = min(image_h - 1, int(math.ceil(y2)) + pad_y)
        cls_id = int(box.cls[0].item())
        conf = float(box.conf[0].item())
        label = f"{names.get(cls_id, cls_id)} {conf:.1%}"
        color = CLASS_COLORS_BGR.get(cls_id, (0, 255, 0))
        top_left = (x1, y1)
        bottom_right = (x2, y2)
        label_origin = (top_left[0], max(18, top_left[1] - 10))

        cv2.rectangle(canvas, top_left, bottom_right, color, 4, cv2.LINE_AA)
        cv2.putText(
            canvas,
            label,
            label_origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 0),
            5,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            label,
            label_origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            3,
            cv2.LINE_AA,
        )
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


IOU_THRESHOLD = 0.7
MAX_DET = 300


def analyze_image(image: Image.Image) -> dict[str, object] | None:
    model = load_model()
    rgb_image = np.asarray(image.convert("RGB"))
    pixels_per_cm = detect_aruco_scale(rgb_image)

    low_confidence_boxes: list[tuple[float, float, float, float]] = []
    attempts = (
        (False, CONF_THRESHOLD, 640),
        (True, CONF_THRESHOLD, 640),
        (False, FALLBACK_CONF_THRESHOLD, 960),
    )
    for attempt_index, (use_augmentation, confidence_threshold, image_size) in enumerate(attempts):
        if attempt_index == 1:
            print("Deteksi awal kosong; mencoba ulang dengan augmentasi.")
        elif attempt_index == 2:
            if not low_confidence_boxes:
                break
            print("Memverifikasi kandidat confidence rendah pada resolusi lebih tinggi.")

        result = model.predict(
            source=image,
            conf=confidence_threshold,
            iou=IOU_THRESHOLD,
            max_det=MAX_DET,
            imgsz=image_size,
            agnostic_nms=False,
            augment=use_augmentation,
            save=False,
            verbose=False,
        )[0]
        print("Jumlah deteksi mentah YOLO:", len(result.boxes))

        filtered_boxes = filter_duplicate_boxes(result.boxes)
        candidate_boxes = filtered_boxes if filtered_boxes is not None and len(filtered_boxes) > 0 else result.boxes
        confs = sorted((round(float(b.conf[0]), 2) for b in candidate_boxes), reverse=True)
        print("Skor semua kandidat:", confs)

        valid_boxes = []
        n_conf_rendah = 0
        n_ditolak = 0
        acceptance_threshold = (
            FALLBACK_CONF_THRESHOLD if attempt_index in {1, 2} else MIN_ACCEPT_CONF
        )
        for box in candidate_boxes:
            conf = float(box.conf[0])
            if conf < acceptance_threshold:
                if attempt_index == 1 and conf >= MIN_ACCEPT_CONF:
                    low_confidence_boxes.append(
                        tuple(float(value) for value in box.xyxy[0].tolist())
                    )
                n_conf_rendah += 1
                continue
            original_box = tuple(float(v) for v in box.xyxy[0].tolist())
            metrics = validate_egg_candidate(rgb_image, original_box)
            if metrics is None:
                n_ditolak += 1
                print(f"  ^ kotak conf={conf:.2f} di {tuple(int(v) for v in original_box)} ditolak")
                continue
            if attempt_index == 2 and not any(
                box_iou_xyxy(original_box, low_confidence_box) >= FALLBACK_CONFIRMATION_IOU
                for low_confidence_box in low_confidence_boxes
            ):
                n_ditolak += 1
                print(f"  ^ kotak conf={conf:.2f} tidak cocok dengan kandidat sebelumnya")
                continue
            valid_boxes.append((box, metrics))

        print(
            f"RINGKASAN: mentah={len(result.boxes)}, setelah dedup={len(candidate_boxes)}, "
            f"conf<{acceptance_threshold}={n_conf_rendah}, ditolak filter={n_ditolak}, lolos={len(valid_boxes)}"
        )
        if valid_boxes or attempt_index == 2:
            break

    if valid_boxes:
        confirmed = verifier_boxes(image)
        before = len(valid_boxes)
        kept = []
        for box, metrics in valid_boxes:
            det_conf = float(box.conf[0])
            box_xyxy = tuple(float(v) for v in box.xyxy[0].tolist())
            best = max(
                (c for vb, c in confirmed if box_iou_xyxy(box_xyxy, vb) >= VERIFY_IOU),
                default=0.0,
            )
            lolos = det_conf >= TRUST_DETECTOR_CONF or best >= VERIFY_MIN_CONF
            print(f"  detektor={det_conf:.2f} verifikator={best:.2f} -> {'LOLOS' if lolos else 'dibuang'}")
            if lolos:
                kept.append((box, metrics))
        valid_boxes = kept
        print(f"Verifikasi model baru: {before} -> {len(valid_boxes)} kotak lolos")

    if not valid_boxes:
        return None

    annotated = draw_filtered_boxes(image, [box for box, _ in valid_boxes], model.names)
    output_name = f"result_{uuid.uuid4().hex}.png"
    Image.fromarray(annotated).save(RESULT_FOLDER / output_name)
    result_file = f"results/{output_name}"
    result_image = url_for("static", filename=result_file)

    counts = {class_id: 0 for class_id in EXPECTED_NAMES}
    detail_rows = []
    for box, metrics in valid_boxes:
        class_id = int(box.cls[0].item())
        confidence = float(box.conf[0].item())
        counts[class_id] = counts.get(class_id, 0) + 1
        detail_rows.append(
            build_detail_row(
                len(detail_rows) + 1,
                model.names.get(class_id, str(class_id)),
                f"{confidence:.1%}",
                metrics["diameter_px"],
                pixels_per_cm,
            )
        )

    summary = [
        {"label": class_name, "count": counts.get(class_id, 0)}
        for class_id, class_name in EXPECTED_NAMES.items()
    ]
    dominant = max(summary, key=lambda item: item["count"])
    return {
        "result_image": result_image,
        "result_file": result_file,
        "summary": summary,
        "detail_rows": detail_rows,
        "total_detected": len(detail_rows),
        "dominant_label": dominant["label"] if dominant["count"] else "-",
        "pixels_per_cm": pixels_per_cm,
        "scale_mode": (
            "calibrated"
            if pixels_per_cm is not None and pixels_per_cm > 0
            else "relative"
        ),
    }


def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS histori (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                waktu TEXT NOT NULL,
                sumber TEXT NOT NULL,
                total INTEGER NOT NULL,
                dominan TEXT NOT NULL,
                skala TEXT NOT NULL,
                gambar TEXT NOT NULL,
                detail TEXT NOT NULL,
                ringkasan TEXT NOT NULL
            )
            """
        )


def save_history(source: str, analysis: dict) -> int:
    with get_db() as conn:
        cursor = conn.execute(
            """
            INSERT INTO histori (waktu, sumber, total, dominan, skala, gambar, detail, ringkasan)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                source,
                int(analysis["total_detected"]),
                str(analysis["dominant_label"]),
                str(analysis["scale_mode"]),
                str(analysis["result_file"]),
                json.dumps(analysis["detail_rows"], ensure_ascii=False),
                json.dumps(analysis["summary"], ensure_ascii=False),
            ),
        )
        return int(cursor.lastrowid)


@app.route("/scan", methods=["POST"])
def scan():
    """Dipakai oleh upload gambar maupun kamera. Dipanggil saat tombol Mulai Klasifikasi ditekan."""
    uploaded_file = request.files.get("file")
    if uploaded_file is None or uploaded_file.filename == "":
        return jsonify({"error": "Pilih gambar atau ambil foto dari kamera terlebih dahulu."}), 400

    source = "Kamera" if request.form.get("source") == "camera" else "Upload"
    if source == "Upload":
        extension = os.path.splitext(uploaded_file.filename)[1].lower()
        if extension not in {".jpg", ".jpeg", ".png"}:
            return jsonify({"error": "Format file harus JPG, JPEG, atau PNG."}), 400

    try:
        image = ImageOps.exif_transpose(Image.open(uploaded_file.stream)).convert("RGB")
        analysis = analyze_image(image)
        if analysis is None:
            return jsonify({"error": "Tidak ada telur yang terdeteksi. Coba gunakan foto lain atau atur posisi kamera."}), 422
        analysis["history_id"] = save_history(source, analysis)
        analysis.pop("result_file", None)
        return jsonify(analysis)
    except Exception as exc:  # pragma: no cover - UI safety
        return jsonify({"error": f"Terjadi kesalahan saat memproses gambar: {exc}"}), 500


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/klasifikasi")
def klasifikasi():
    return render_template("klasifikasi.html")


@app.route("/histori")
def histori():
    with get_db() as conn:
        rows = conn.execute("SELECT * FROM histori ORDER BY id DESC").fetchall()
    items = []
    for row in rows:
        items.append(
            {
                "id": row["id"],
                "waktu": datetime.strptime(row["waktu"], "%Y-%m-%d %H:%M:%S").strftime("%d %b %Y, %H:%M"),
                "sumber": row["sumber"],
                "total": row["total"],
                "dominan": row["dominan"],
                "skala": "Terkalibrasi (cm)" if row["skala"] == "calibrated" else "Relatif",
                "ada_marker": row["skala"] == "calibrated",
                "gambar": row["gambar"],
                "detail": json.loads(row["detail"]),
                "ringkasan": [s for s in json.loads(row["ringkasan"]) if s["count"] > 0],
            }
        )
    return render_template("histori.html", items=items)


@app.route("/histori/<int:item_id>/hapus", methods=["POST"])
def hapus_histori(item_id: int):
    with get_db() as conn:
        row = conn.execute("SELECT gambar FROM histori WHERE id = ?", (item_id,)).fetchone()
        conn.execute("DELETE FROM histori WHERE id = ?", (item_id,))
    if row:
        (ROOT / "static" / row["gambar"]).unlink(missing_ok=True)
    return redirect(url_for("histori"))


@app.route("/histori/hapus-semua", methods=["POST"])
def hapus_semua_histori():
    with get_db() as conn:
        rows = conn.execute("SELECT gambar FROM histori").fetchall()
        conn.execute("DELETE FROM histori")
    for row in rows:
        (ROOT / "static" / row["gambar"]).unlink(missing_ok=True)
    return redirect(url_for("histori"))


def ensure_local_ssl_certificate() -> tuple[str, str] | None:
    cert_path = ROOT / "cert.pem"
    key_path = ROOT / "key.pem"
    if cert_path.exists() and key_path.exists():
        return str(cert_path), str(key_path)

    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import NameOID
        import ipaddress
        import datetime
    except ModuleNotFoundError:
        return None

    ips = ["127.0.0.1"]
    for family, _, _, _, sockaddr in socket.getaddrinfo(socket.gethostname(), None):
        if family == socket.AF_INET:
            ip = sockaddr[0]
            if not ip.startswith("127.") and not ip.startswith("169.254."):
                ips.append(ip)

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    san_ips = [x509.IPAddress(ipaddress.ip_address(ip)) for ip in ips]
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=1))
        .not_valid_after(datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=365))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName("localhost")] + san_ips), critical=False)
        .sign(key, hashes.SHA256())
    )

    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption(),
        )
    )
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return str(cert_path), str(key_path)


init_db()


if __name__ == "__main__":
    ssl_context = ensure_local_ssl_certificate()
    app.run(host="0.0.0.0", port=5000, debug=False, ssl_context=ssl_context)