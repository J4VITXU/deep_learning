"""
gui/pipeline.py
===============
Lógica de procesamiento de los 4 modelos del proyecto Futsal AI.

Cada función procesa el vídeo entero por separado (decisión de diseño):
- run_detector(video_in, video_out, progress_cb)
- run_classifier(video_in, video_out, progress_cb)
- run_lstm(video_in, video_out, progress_cb)
- run_vlm(video_in, txt_out, progress_cb)

Las funciones devuelven dicts con stats simples para mostrar en la GUI.

Esto se importa desde app.py. No tiene ningún side effect al importarlo.
"""

from __future__ import annotations

import subprocess
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
import imageio_ffmpeg


# ============================================================================
# Rutas comunes — replican la estructura del proyecto
# ============================================================================
# gui/pipeline.py vive en gui/. La raíz está un nivel arriba.
PROJECT_DIR = Path(__file__).resolve().parent.parent

DETECTOR_WEIGHTS = PROJECT_DIR / "detector" / "weights" / "best.pt"
CLASSIFIER_WEIGHTS = PROJECT_DIR / "classifier" / "weights" / "best.pt"
LSTM_WEIGHTS = PROJECT_DIR / "lstm" / "weights" / "best.pt"

GUI_OUTPUTS_DIR = PROJECT_DIR / "gui" / "outputs"
GUI_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================================
# Modelos PyTorch (copiados literal de los notebooks)
# ============================================================================
class TeamMLP(nn.Module):
    """MLP del clasificador de equipos. Mismo que classifier/02_train_classifier.ipynb celda 14."""
    def __init__(self, input_dim=3072, num_classes=2, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 64),        nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class TrajectoryLSTM(nn.Module):
    """LSTM de predicción de trayectorias. Mismo que lstm/03_train_lstm.ipynb celda 19."""
    def __init__(self, input_size=2, hidden_size=64, num_layers=2,
                 output_len=15, output_size=2, dropout=0.2):
        super().__init__()
        self.output_len = output_len
        self.output_size = output_size
        self.lstm = nn.LSTM(
            input_size=input_size, hidden_size=hidden_size,
            num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_size, output_len * output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        last_hidden = out[:, -1, :]
        return self.fc(last_hidden).view(-1, self.output_len, self.output_size)


# ============================================================================
# Helpers
# ============================================================================
def _open_ffmpeg_writer(out_path: Path, W: int, H: int, fps: float, crf: int = 20):
    """Crea un subprocess de ffmpeg que escribe MP4 H.264.

    Devuelve el proceso para hacer proc.stdin.write(frame.tobytes()).
    """
    ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_path, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
        "-an", "-vcodec", "libx264", "-preset", "veryfast", "-crf", str(crf),
        "-pix_fmt", "yuv420p", str(out_path),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)


def _get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _classify_crop(crop_rgb_uint8, classifier_model, device, class_names, crop_size=32):
    """Igual que classify_crop del notebook del clasificador."""
    pil = Image.fromarray(crop_rgb_uint8).resize((crop_size, crop_size), Image.LANCZOS)
    arr = np.asarray(pil, dtype=np.float32) / 255.0
    x = torch.from_numpy(arr.flatten()).unsqueeze(0).to(device)
    classifier_model.eval()
    with torch.no_grad():
        probs = torch.softmax(classifier_model(x), dim=1)[0].cpu().numpy()
    idx = int(np.argmax(probs))
    return class_names[idx], float(probs[idx])


# ============================================================================
# 1. DETECTOR
# ============================================================================
def run_detector(
    video_in: Path,
    video_out: Path,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> dict:
    """Procesa un vídeo con el detector YOLO y dibuja las cajas.

    Args:
        video_in: ruta al vídeo de entrada
        video_out: ruta donde guardar el .mp4 anotado
        progress_cb: callback opcional(fraction_0_to_1, message)

    Returns:
        dict con stats: {"frames": N, "detections_by_class": {...}}
    """
    from ultralytics import YOLO

    if not DETECTOR_WEIGHTS.exists():
        raise FileNotFoundError(f"No encuentro pesos del detector en {DETECTOR_WEIGHTS}")

    if progress_cb: progress_cb(0.0, "Cargando detector...")
    detector = YOLO(str(DETECTOR_WEIGHTS))

    # Umbrales y colores — copiados del notebook 01 celda 16
    GLOBAL_CONF = 0.25
    IOU_THRESH = 0.45
    VIDEO_IMG_SIZE = 1280
    CLASS_THRESHOLDS = {
        0: 0.10,    # ball
        1: 0.70,    # goalkeeper
        2: 0.50,    # player
        3: 0.40,    # referee
    }
    CLASS_COLORS = {
        0: (0, 255, 255),     # amarillo
        1: (0, 100, 255),     # naranja
        2: (255, 200, 0),     # cian
        3: (0, 255, 0),       # verde
    }

    cap = cv2.VideoCapture(str(video_in))
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir {video_in}")
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    proc = _open_ffmpeg_writer(video_out, W, H, fps, crf=18)
    detections_total = Counter()

    device = "0" if torch.cuda.is_available() else "cpu"

    with torch.no_grad():
        for i in range(n_frames):
            ret, frame = cap.read()
            if not ret:
                break

            result = detector.predict(
                source=frame, conf=GLOBAL_CONF, iou=IOU_THRESH,
                imgsz=VIDEO_IMG_SIZE, device=device, half=False,
                max_det=120, verbose=False
            )[0]

            annotated = frame.copy()
            if result.boxes is not None and len(result.boxes) > 0:
                boxes = result.boxes.xyxy.cpu().numpy()
                scores = result.boxes.conf.cpu().numpy()
                classes = result.boxes.cls.cpu().numpy().astype(int)

                for box, score, cls in zip(boxes, scores, classes):
                    if score < CLASS_THRESHOLDS.get(int(cls), 0.30):
                        continue
                    detections_total[detector.names.get(int(cls), str(cls))] += 1
                    x1, y1, x2, y2 = map(int, box)
                    color = CLASS_COLORS.get(int(cls), (255, 255, 255))
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(annotated, f"{detector.names[int(cls)]} {score:.2f}",
                                (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                                0.5, color, 2, cv2.LINE_AA)

            proc.stdin.write(annotated.tobytes())

            if progress_cb and i % 5 == 0:
                progress_cb(i / n_frames, f"Detector — frame {i}/{n_frames}")

    cap.release()
    proc.stdin.close()
    proc.wait()
    if progress_cb: progress_cb(1.0, "Detector terminado")

    return {"frames": n_frames, "detections_by_class": dict(detections_total)}


# ============================================================================
# 2. CLASSIFIER (equipos)
# ============================================================================
def run_classifier(
    video_in: Path,
    video_out: Path,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> dict:
    """Procesa un vídeo con detector + clasificador (asigna equipo a cada jugador)."""
    from ultralytics import YOLO

    if not DETECTOR_WEIGHTS.exists():
        raise FileNotFoundError(f"No encuentro pesos del detector en {DETECTOR_WEIGHTS}")
    if not CLASSIFIER_WEIGHTS.exists():
        raise FileNotFoundError(f"No encuentro pesos del clasificador en {CLASSIFIER_WEIGHTS}")

    if progress_cb: progress_cb(0.0, "Cargando detector y clasificador...")
    device = _get_device()

    detector = YOLO(str(DETECTOR_WEIGHTS))

    # Cargar el MLP — el .pt guarda state_dict + class_names + crop_size
    ckpt = torch.load(CLASSIFIER_WEIGHTS, map_location=device, weights_only=False)
    class_names = ckpt.get("class_names", ["equipo_rojo", "equipo_verde"])
    crop_size = ckpt.get("crop_size", 32)
    input_dim = ckpt.get("input_dim", 3072)
    num_classes = ckpt.get("num_classes", len(class_names))

    classifier = TeamMLP(input_dim=input_dim, num_classes=num_classes).to(device)
    classifier.load_state_dict(ckpt["model_state_dict"])
    classifier.eval()

    # Umbrales — del notebook 02 celda 25
    DETECTOR_CONF = 0.10
    VIDEO_IMG_SIZE = 960
    IOU_THRESH = 0.45
    CLASS_CONF_THRESHOLDS = {
        "ball": 0.10,
        "player": 0.30,
        "goalpost": 0.30,
        "goalkeeper": 0.30,
        "referee": 0.30,
    }

    # Colores BGR
    TEAM_COLORS_BGR = {
        "equipo_rojo":  (40, 40, 220),
        "equipo_verde": (40, 200, 40),
    }
    DEFAULT_TEAM_COLOR = (200, 200, 200)
    COLOR_BALL = (0, 255, 255)
    COLOR_GOALPOST = (255, 200, 0)

    cap = cv2.VideoCapture(str(video_in))
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir {video_in}")
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    proc = _open_ffmpeg_writer(video_out, W, H, fps, crf=20)
    stats = Counter()

    with torch.no_grad():
        for i in range(n_frames):
            ret, frame = cap.read()
            if not ret:
                break

            result = detector.predict(
                source=frame, conf=DETECTOR_CONF, iou=IOU_THRESH,
                imgsz=VIDEO_IMG_SIZE, verbose=False,
            )[0]

            annotated = frame.copy()
            if result.boxes is not None and len(result.boxes) > 0:
                boxes = result.boxes.xyxy.cpu().numpy()
                scores = result.boxes.conf.cpu().numpy()
                classes = result.boxes.cls.cpu().numpy().astype(int)

                for box, score, cls_id in zip(boxes, scores, classes):
                    class_name = detector.names.get(int(cls_id), str(cls_id))
                    if score < CLASS_CONF_THRESHOLDS.get(class_name, 0.30):
                        continue

                    x1, y1, x2, y2 = map(int, box)

                    if class_name == "player":
                        crop_bgr = frame[y1:y2, x1:x2]
                        if crop_bgr.size == 0:
                            continue
                        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                        team_name, team_conf = _classify_crop(
                            crop_rgb, classifier, device, class_names, crop_size
                        )
                        color = TEAM_COLORS_BGR.get(team_name, DEFAULT_TEAM_COLOR)
                        label = f"{team_name} {team_conf:.2f}"
                        stats[team_name] += 1

                    # elif class_name == "goalpost":
                    #     color = COLOR_GOALPOST
                    #     label = f"goalpost {score:.2f}"
                    #     stats["goalpost"] += 1

                    # elif class_name == "ball":
                    #     color = COLOR_BALL
                    #     label = f"ball {score:.2f}"
                    #     stats["ball"] += 1
                    else:
                        continue

                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    cv2.rectangle(annotated,
                                  (x1, max(0, y1 - th - 6)),
                                  (x1 + tw + 4, y1),
                                  color, -1)
                    cv2.putText(annotated, label, (x1 + 2, y1 - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

            proc.stdin.write(annotated.tobytes())

            if progress_cb and i % 5 == 0:
                progress_cb(i / n_frames, f"Classifier — frame {i}/{n_frames}")

    cap.release()
    proc.stdin.close()
    proc.wait()
    if progress_cb: progress_cb(1.0, "Classifier terminado")

    return {"frames": n_frames, "detections_by_class": dict(stats)}


# ============================================================================
# 3. LSTM (trayectorias)
# ============================================================================
def run_lstm(
    video_in: Path,
    video_out: Path,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> dict:
    """Procesa un vídeo con detector + tracker + LSTM. Dibuja flechas de predicción."""
    from ultralytics import YOLO

    if not DETECTOR_WEIGHTS.exists():
        raise FileNotFoundError(f"No encuentro pesos del detector en {DETECTOR_WEIGHTS}")
    if not LSTM_WEIGHTS.exists():
        raise FileNotFoundError(f"No encuentro pesos del LSTM en {LSTM_WEIGHTS}")

    if progress_cb: progress_cb(0.0, "Cargando detector y LSTM...")
    device = _get_device()

    detector = YOLO(str(DETECTOR_WEIGHTS))

    # Detectar class_id de 'player' dinámicamente
    PLAYER_CLASS_ID = None
    for cid, name in detector.names.items():
        if name.lower() == "player":
            PLAYER_CLASS_ID = cid
            break
    if PLAYER_CLASS_ID is None:
        raise RuntimeError("No encuentro 'player' en el detector")

    # Cargar LSTM
    ckpt = torch.load(LSTM_WEIGHTS, map_location=device, weights_only=False)
    INPUT_LEN = ckpt.get("input_len", 30)
    OUTPUT_LEN = ckpt.get("output_len", 15)
    hidden_size = ckpt.get("hidden_size", 64)
    num_layers = ckpt.get("num_layers", 2)

    lstm_model = TrajectoryLSTM(
        input_size=2, hidden_size=hidden_size, num_layers=num_layers,
        output_len=OUTPUT_LEN, output_size=2,
    ).to(device)
    lstm_model.load_state_dict(ckpt["model_state_dict"])
    lstm_model.eval()

    # Config — del notebook 03 celdas 6 y 28
    CONF_THRESHOLD = 0.3
    IMGSZ = 960
    MOVE_THRESHOLD = 0.02
    COLOR_ALANTE = (0, 0, 0)         # negro (derecha)
    COLOR_ATRAS = (60, 60, 220)       # rojo (izquierda)
    COLOR_QUIETO = (0, 220, 220)      # amarillo

    # Metadata del vídeo
    cap = cv2.VideoCapture(str(video_in))
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir {video_in}")
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    proc = _open_ffmpeg_writer(video_out, W, H, fps, crf=20)

    trajectory_buffers: dict = defaultdict(lambda: deque(maxlen=INPUT_LEN))
    detector.predictor = None     # reset del tracker

    stats = {"tracked_ids": 0, "predictions_made": 0}

    with torch.no_grad():
        results_iter = detector.track(
            source=str(video_in),
            persist=True,
            tracker="bytetrack.yaml",
            conf=CONF_THRESHOLD,
            imgsz=IMGSZ,
            classes=[PLAYER_CLASS_ID],
            stream=True,
            verbose=False,
        )
        ids_seen = set()

        for frame_idx, result in enumerate(results_iter):
            frame = result.orig_img.copy()

            if result.boxes is not None and result.boxes.id is not None:
                boxes = result.boxes.xyxy.cpu().numpy()
                track_ids = result.boxes.id.cpu().numpy().astype(int)

                for box, tid in zip(boxes, track_ids):
                    ids_seen.add(int(tid))
                    x1, y1, x2, y2 = box
                    xp = (x1 + x2) / 2.0
                    yp = y2
                    trajectory_buffers[int(tid)].append((xp / W, yp / H))

                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)),
                                  (100, 100, 100), 1)
                    cv2.putText(frame, f"id{int(tid)}", (int(x1), int(y1) - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

                    if len(trajectory_buffers[int(tid)]) == INPUT_LEN:
                        past = np.array(trajectory_buffers[int(tid)], dtype=np.float32)
                        x_in = torch.from_numpy(past).unsqueeze(0).to(device)
                        pred = lstm_model(x_in).cpu().numpy()[0]
                        stats["predictions_made"] += 1

                        dx_global = pred[-1, 0] - past[-1, 0]
                        if dx_global > MOVE_THRESHOLD:
                            color = COLOR_ALANTE
                        elif dx_global < -MOVE_THRESHOLD:
                            color = COLOR_ATRAS
                        else:
                            color = COLOR_QUIETO

                        pts_px = [(int(p[0] * W), int(p[1] * H)) for p in pred]
                        start_pt = (int(xp), int(yp))
                        pts_px = [start_pt] + pts_px

                        for a, b in zip(pts_px[:-1], pts_px[1:]):
                            cv2.line(frame, a, b, color, 1, cv2.LINE_AA)
                        end_pt = pts_px[-1]
                        cv2.arrowedLine(frame, start_pt, end_pt, color, 3,
                                        tipLength=0.3, line_type=cv2.LINE_AA)

            proc.stdin.write(frame.tobytes())

            if progress_cb and frame_idx % 5 == 0:
                progress_cb(min(frame_idx / max(n_frames, 1), 1.0),
                            f"LSTM — frame {frame_idx}/{n_frames}")

        stats["tracked_ids"] = len(ids_seen)

    proc.stdin.close()
    proc.wait()
    if progress_cb: progress_cb(1.0, "LSTM terminado")

    return {"frames": n_frames, **stats}


# ============================================================================
# 4. VLM (descripción de texto)
# ============================================================================
def run_vlm(
    video_in: Path,
    txt_out: Path,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> dict:
    """Extrae 3 frames del vídeo (inicio, mitad, final) y genera caption + VQA.

    Guarda el texto en `txt_out` y devuelve también el contenido.
    """
    from transformers import Blip2Processor, Blip2ForConditionalGeneration

    if progress_cb: progress_cb(0.0, "Cargando BLIP-2 (puede tardar la 1ª vez)...")
    device = _get_device()
    device_str = "cuda" if device.type == "cuda" else "cpu"

    MODEL_ID = "Salesforce/blip2-opt-2.7b"
    processor = Blip2Processor.from_pretrained(MODEL_ID)
    vlm_model = Blip2ForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
    ).to(device)
    vlm_model.eval()

    # Tomar 3 frames del vídeo: inicio, mitad, final
    if progress_cb: progress_cb(0.3, "Extrayendo frames del vídeo...")
    cap = cv2.VideoCapture(str(video_in))
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir {video_in}")
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    positions = [int(n_frames * x) for x in [0.05, 0.5, 0.95]]
    frames_rgb = []
    for pos in positions:
        cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
        ret, frame_bgr = cap.read()
        if not ret:
            continue
        frames_rgb.append((pos, cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)))
    cap.release()

    # Generar caption y VQA por frame
    DTYPE = torch.float16 if device.type == "cuda" else torch.float32

    def _to_pil(frame_np):
        return Image.fromarray(frame_np).convert("RGB")

    @torch.no_grad()
    def _caption(img_pil, prompt_prefix="a futsal match scene where"):
        inputs = processor(images=img_pil, text=prompt_prefix,
                           return_tensors="pt").to(device, dtype=DTYPE)
        out = vlm_model.generate(**inputs, max_new_tokens=50)
        return processor.batch_decode(out, skip_special_tokens=True)[0].strip()

    @torch.no_grad()
    def _vqa(img_pil, question):
        prompt = f"Question: {question} Answer:"
        inputs = processor(images=img_pil, text=prompt,
                           return_tensors="pt").to(device, dtype=DTYPE)
        out = vlm_model.generate(**inputs, max_new_tokens=30)
        return processor.batch_decode(out, skip_special_tokens=True)[0].strip()

    QUESTIONS = [
    "What is the sport being played?",
    "What colors are the team jerseys?",
    "Is the ball visible in this scene?",
    "Are the players running or standing?",
]

    lines = []
    lines.append(f"VLM analysis of {video_in.name}")
    lines.append(f"Model: {MODEL_ID}")
    lines.append("=" * 70)
    lines.append("")

    labels = ["INICIO", "MITAD", "FINAL"]
    for i, ((pos, frame_rgb), label) in enumerate(zip(frames_rgb, labels)):
        if progress_cb:
            progress_cb(0.4 + 0.2 * i, f"VLM — procesando frame {label}...")

        img_pil = _to_pil(frame_rgb)
        caption = _caption(img_pil)
        lines.append(f"--- {label} (frame {pos}, t={pos/fps:.1f}s) ---")
        lines.append(f"Caption: {caption}")
        for q in QUESTIONS:
            a = _vqa(img_pil, q)
            lines.append(f"  Q: {q}")
            lines.append(f"  A: {a}")
        lines.append("")

    txt_out.parent.mkdir(parents=True, exist_ok=True)
    txt_out.write_text("\n".join(lines), encoding="utf-8")

    if progress_cb: progress_cb(1.0, "VLM terminado")

    # Liberar VRAM
    del vlm_model, processor
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {"n_frames_analyzed": len(frames_rgb), "txt_path": str(txt_out)}
