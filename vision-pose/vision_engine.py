import io
import json
import logging
import os
import time
from typing import Any, Optional

import numpy as np
import onnxruntime as ort
from PIL import Image

log = logging.getLogger("vision_engine")

DEFAULT_SETTINGS = {
    "mode": "auto",  # auto | always_on | paused
    "dark_skip_luma": 6.0,
    "occupancy_hold_sec": 35.0,
    "conf_threshold": 0.35,
}


def _iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area1 = max(1e-6, (box[2] - box[0]) * (box[3] - box[1]))
    area2 = np.maximum(1e-6, (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
    return inter / (area1 + area2 - inter + 1e-6)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.45) -> list[int]:
    order = np.argsort(scores)[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        ious = _iou(boxes[i], boxes[order[1:]])
        order = order[1:][ious <= iou_thresh]
    return keep


class VisionPresenceEngine:
    """Lightweight person presence-only engine running yolov8n-pose.onnx on CPU."""

    def __init__(self, model_path: str, data_dir: str):
        self.model_path = model_path
        self.data_dir = data_dir
        os.makedirs(self.data_dir, exist_ok=True)
        self.settings_file = os.path.join(self.data_dir, "settings.json")
        self.settings: dict[str, Any] = {**DEFAULT_SETTINGS, **self._load_json(self.settings_file, {})}

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 2
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            self.model_path,
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.input_h = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 640
        self.input_w = int(inp.shape[3]) if isinstance(inp.shape[3], int) else 640

        self.last_seen_ts: float = 0.0
        self.last_frame_ts: float = 0.0
        self.consecutive_empty: int = 0
        self.frame_count: int = 0

        self.state: dict[str, Any] = {
            "occupancy": False,
            "person_count": 0,
            "inference_ms": 0.0,
            "brightness": 0.0,
            "dark_skipped": False,
            "mode": self.settings["mode"],
            "phone_battery": None,
            "phone_charging": None,
            "camera_facing": "user",
            "updated_at": 0.0,
            "persons": [],
        }

    def _load_json(self, path: str, default: Any) -> Any:
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return default

    def save_settings(self, patch: dict[str, Any]) -> dict[str, Any]:
        for k, v in patch.items():
            if k in DEFAULT_SETTINGS:
                self.settings[k] = v
        with open(self.settings_file, "w", encoding="utf-8") as f:
            json.dump(self.settings, f, ensure_ascii=False, indent=2)
        self.state["mode"] = self.settings["mode"]
        return dict(self.settings)

    def _preprocess(self, img: Image.Image) -> tuple[np.ndarray, float, float, float, int, int]:
        orig_w, orig_h = img.size
        scale = min(self.input_w / orig_w, self.input_h / orig_h)
        new_w = int(round(orig_w * scale))
        new_h = int(round(orig_h * scale))
        resized = img.resize((new_w, new_h), Image.BILINEAR)
        canvas = Image.new("RGB", (self.input_w, self.input_h), (114, 114, 114))
        pad_x = (self.input_w - new_w) // 2
        pad_y = (self.input_h - new_h) // 2
        canvas.paste(resized, (pad_x, pad_y))
        arr = np.asarray(canvas, dtype=np.float32) / 255.0
        arr = np.transpose(arr, (2, 0, 1))[None, ...]
        return arr, scale, float(pad_x), float(pad_y), orig_w, orig_h

    def _detect_persons(self, img: Image.Image) -> list[dict[str, Any]]:
        inp, scale, pad_x, pad_y, orig_w, orig_h = self._preprocess(img)
        raw = self.session.run(None, {self.input_name: inp})[0]
        if raw.ndim == 3:
            raw = raw[0]
        preds = raw.T if (raw.shape[0] == 56 and raw.shape[1] != 56) else raw

        scores = preds[:, 4]
        conf_th = float(self.settings.get("conf_threshold", 0.35))
        mask = scores >= conf_th
        if not np.any(mask):
            return []

        preds = preds[mask]
        scores = scores[mask]

        cx, cy, bw, bh = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
        x1 = (cx - bw * 0.5 - pad_x) / scale / orig_w
        y1 = (cy - bh * 0.5 - pad_y) / scale / orig_h
        x2 = (cx + bw * 0.5 - pad_x) / scale / orig_w
        y2 = (cy + bh * 0.5 - pad_y) / scale / orig_h
        boxes = np.stack(
            [np.clip(x1, 0, 1), np.clip(y1, 0, 1), np.clip(x2, 0, 1), np.clip(y2, 0, 1)],
            axis=1,
        )

        keep = _nms(boxes, scores, iou_thresh=0.45)
        return [
            {
                "conf": round(float(scores[idx]), 3),
                "box": [round(float(v), 4) for v in boxes[idx]],
            }
            for idx in keep[:6]
        ]

    def process_jpeg(self, jpeg_bytes: bytes, camera_facing: str = "user") -> dict[str, Any]:
        """Process one JPEG frame in RAM only (never written to disk)."""
        now = time.time()
        self.last_frame_ts = now
        self.frame_count += 1

        if self.settings.get("mode") == "paused":
            self.state["mode"] = "paused"
            self.state["updated_at"] = now
            return dict(self.state)

        t0 = time.perf_counter()
        img = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
        luma = float(np.asarray(img.convert("L").resize((64, 48))).mean())

        dark_th = float(self.settings.get("dark_skip_luma", 6.0))
        if luma < dark_th:
            del img
            self.state["brightness"] = round(luma, 1)
            self.state["dark_skipped"] = True
            self.state["camera_facing"] = camera_facing
            self.state["updated_at"] = now
            self._check_occupancy_timeout(now)
            return dict(self.state)

        dets = self._detect_persons(img)
        del img
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self.state["brightness"] = round(luma, 1)
        self.state["dark_skipped"] = False
        self.state["inference_ms"] = round(elapsed_ms, 1)
        self.state["camera_facing"] = camera_facing
        self.state["person_count"] = len(dets)
        self.state["persons"] = dets
        self.state["updated_at"] = now

        if dets:
            was_occ = self.state["occupancy"]
            self.last_seen_ts = now
            self.consecutive_empty = 0
            self.state["occupancy"] = True
            if not was_occ:
                log.info("OCCUPANCY -> ON (count=%d, top_conf=%.2f, luma=%.1f)", len(dets), dets[0]["conf"], luma)
        else:
            self.consecutive_empty += 1
            self._check_occupancy_timeout(now)

        return dict(self.state)

    def _check_occupancy_timeout(self, now: float) -> None:
        hold = max(20.0, float(self.settings.get("occupancy_hold_sec", 35.0)))
        if not self.state["occupancy"]:
            return
        absent_sec = now - self.last_seen_ts
        frame_silence = now - self.last_frame_ts
        if absent_sec > hold and (self.consecutive_empty >= 3 or frame_silence > hold + 15.0):
            log.info(
                "OCCUPANCY -> OFF (absent=%.1fs, empty_frames=%d, silence=%.1fs)",
                absent_sec,
                self.consecutive_empty,
                frame_silence,
            )
            self.state.update({"occupancy": False, "person_count": 0, "persons": []})

    def tick_timeout(self) -> bool:
        was = self.state["occupancy"]
        self._check_occupancy_timeout(time.time())
        return was != self.state["occupancy"]

    def update_phone_telemetry(self, battery: Optional[float], charging: Optional[bool]) -> None:
        if battery is not None:
            self.state["phone_battery"] = round(float(battery), 1)
        if charging is not None:
            self.state["phone_charging"] = bool(charging)
        self.state["updated_at"] = time.time()
