"""Pipeline nhan dien doi: anh -> YOLO (mat/tai) -> crop -> classifier dual-branch -> ket qua.

Chi can onnxruntime + numpy + Pillow (khong can PyTorch) -> chay duoc tren Raspberry Pi.
Cach crop GIONG HET scripts/export_crops.py (luc train).

Dung nhanh tu dong lenh:
    python app/bat_pipeline.py anh1.jpg anh2.jpg ...
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parent.parent
APP_DIR = Path(__file__).resolve().parent
if (APP_DIR / "models" / "det.onnx").exists():        # goi deploy doc lap (scripts/make_deploy.py)
    DET_MODEL = APP_DIR / "models" / "det.onnx"
    MODEL_ROOT = APP_DIR / "models"
else:                                                  # chay trong repo
    DET_MODEL = ROOT / "models" / "det_v1" / "weights" / "best.onnx"
    MODEL_ROOT = ROOT / "models"

# Classifier trong repo, theo thu tu hien thi. Goi deploy: moi thu muc models/cls_*/ la 1 classifier.
REPO_CLASSIFIERS = [f"cls_v4hr_{size}_{n}cls" for size in ("large", "small") for n in (3, 4, 5)]
DEFAULT_N_CLASSES = [4, 3, 5]  # model mac dinh: uu tien so lop theo thu tu nay


BACKBONE_LABEL = {
    "mobilenet_v3_small": "MobileNetV3-Small",
    "mobilenet_v3_large": "MobileNetV3-Large",
    "efficientnet_b0": "EfficientNet-B0",
    "mobilenet_v2": "MobileNetV2",
    "vgg16_cbam": "VGG16-CBAM",
    "clip_vit_b32": "CLIP ViT-B/32",
}


def find_classifiers() -> dict[str, Path]:
    """Ten hien thi -> thu muc chua final.onnx + final_meta.json."""
    if (MODEL_ROOT / "final_meta.json").exists():                 # goi deploy cu: 1 classifier
        dirs = [MODEL_ROOT]
    elif (MODEL_ROOT / "det.onnx").exists():                       # goi deploy moi: models/cls_*/
        dirs = sorted(p.parent for p in MODEL_ROOT.glob("cls_*/final_meta.json"))
    else:
        dirs = [MODEL_ROOT / d for d in REPO_CLASSIFIERS if (MODEL_ROOT / d / "final_meta.json").exists()]
    out = {}
    for d in dirs:
        m = json.loads((d / "final_meta.json").read_text(encoding="utf-8"))
        backbone = m.get("backbone", "mobilenet_v3_small")
        label = BACKBONE_LABEL.get(backbone, backbone)
        crop = "mặt+tai" if m.get("dual_branch", True) else "toàn bộ mặt"
        out[f"{len(m['classes'])} loài ({', '.join(m['classes'])}) · {label} · {crop}"] = d
    return out


def default_classifier(classifiers: dict[str, Path]) -> Path:
    by_n = {len(json.loads((d / "final_meta.json").read_text(encoding="utf-8"))["classes"]): d
            for d in reversed(list(classifiers.values()))}
    for n in DEFAULT_N_CLASSES:
        if n in by_n:
            return by_n[n]
    return next(iter(classifiers.values()), MODEL_ROOT / "cls_v4_3cls")


CLS_DIR = default_classifier(find_classifiers())

DET_CONF = 0.4          # F1 tot nhat cua det_v1 o ~0.41
T_HIGH = 0.7            # >= : chac chan
T_LOW = 0.5             # <  : khong xac dinh (co the la loai khac)
FACE, EAR = 0, 1        # lop YOLO
SPECIES_FULL = {"armiger": "Hipposideros armiger", "gentillis": "Hipposideros gentillis",
                "poutensis": "Hipposideros poutensis", "scutinares": "Hipposideros scutinares",
                "cineraceus": "Hipposideros cineraceus"}


# ---------------------------------------------------------------- Detector
class YoloOnnx:
    """YOLOv8 detect xuat ONNX (output 1 x (4+nc) x N)."""

    def __init__(self, model_path: Path, imgsz: int = 640, iou: float = 0.5, threads: int | None = None):
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.imgsz, self.iou = imgsz, iou

    def _letterbox(self, im: Image.Image):
        r = self.imgsz / max(im.size)
        nw, nh = round(im.width * r), round(im.height * r)
        canvas = Image.new("RGB", (self.imgsz, self.imgsz), (114, 114, 114))
        pad = ((self.imgsz - nw) // 2, (self.imgsz - nh) // 2)
        canvas.paste(im.resize((nw, nh), Image.Resampling.BILINEAR), pad)
        x = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
        return x, r, pad

    @staticmethod
    def _nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> list[int]:
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        order, keep = scores.argsort()[::-1], []
        while order.size:
            i, rest = order[0], order[1:]
            keep.append(int(i))
            xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
            yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
            xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
            yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
            inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
            order = rest[inter / (area[i] + area[rest] - inter + 1e-9) <= iou]
        return keep

    def __call__(self, im: Image.Image, conf: float = 0.25) -> list[tuple[int, float, list[float]]]:
        """Tra ve [(cls, conf, [x1, y1, x2, y2])] theo pixel cua anh dau vao, sap theo conf giam dan."""
        x, r, (px, py) = self._letterbox(im)
        out = self.sess.run(None, {self.inp: x})[0][0].T          # N x (4 + nc)
        scores = out[:, 4:]
        cls, score = scores.argmax(1), scores.max(1)
        m = score >= conf
        if not m.any():
            return []
        cx, cy, w, h = out[m, :4].T
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
        boxes = (boxes - [px, py, px, py]) / r
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, im.width)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, im.height)
        cls, score = cls[m], score[m]
        dets = []
        for c in np.unique(cls):
            idx = np.nonzero(cls == c)[0]
            for k in self._nms(boxes[idx], score[idx], self.iou):
                dets.append((int(c), float(score[idx[k]]), boxes[idx[k]].tolist()))
        return sorted(dets, key=lambda d: -d[1])


def pick(dets, max_face: int = 1, max_ear: int = 2):
    return [d for d in dets if d[0] == FACE][:max_face] + [d for d in dets if d[0] == EAR][:max_ear]


# ---------------------------------------------------------------- Crop (giong export_crops.py)
def crop_pad(im: Image.Image, bbox: list[float], pad: float) -> Image.Image:
    x, y, w, h = bbox
    x1, y1 = max(0, int(x - w * pad)), max(0, int(y - h * pad))
    x2, y2 = min(im.width, int(x + w * (1 + pad))), min(im.height, int(y + h * (1 + pad)))
    return im.crop((x1, y1, x2, y2))


def shrink(im: Image.Image, max_side: int) -> Image.Image:
    s = max_side / max(im.size)
    return im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.Resampling.LANCZOS) if s < 1 else im


def ear_pair(im: Image.Image, ears: list[list[float]], pad: float, height: int = 256) -> Image.Image:
    ears = sorted(ears, key=lambda b: b[0] + b[2] / 2)[:2]
    parts = [crop_pad(im, b, pad) for b in ears]
    if len(parts) == 1:
        parts.append(ImageOps.mirror(parts[0]))
    parts = [p.resize((max(1, round(p.width * height / p.height)), height), Image.Resampling.LANCZOS) for p in parts]
    out = Image.new("RGB", (sum(p.width for p in parts), height))
    x = 0
    for p in parts:
        out.paste(p, (x, 0))
        x += p.width
    return out


def xyxy_to_xywh(b):
    return [b[0], b[1], b[2] - b[0], b[3] - b[1]]


def union_crop(im: Image.Image, boxes_xyxy: list[list[float]], pad: float) -> Image.Image:
    """Crop "toan bo mat": hop (union) cua box mat + (neu co) box tai, roi
    mo rong them pad*kich_thuoc moi chieu - GIONG HET scripts/export_crops_wholeface.py
    (pad_and_clip + union_box_from_coco), chi khac la dung box detect truc
    tiep luc chay thay vi box da annotate san trong COCO luc train."""
    x1 = min(b[0] for b in boxes_xyxy)
    y1 = min(b[1] for b in boxes_xyxy)
    x2 = max(b[2] for b in boxes_xyxy)
    y2 = max(b[3] for b in boxes_xyxy)
    bw, bh = x2 - x1, y2 - y1
    x1 -= bw * pad / 2; y1 -= bh * pad / 2
    x2 += bw * pad / 2; y2 += bh * pad / 2
    x1, y1 = max(0, int(round(x1))), max(0, int(round(y1)))
    x2, y2 = min(im.width, int(round(x2))), min(im.height, int(round(y2)))
    return im.crop((x1, y1, x2, y2))


def pad_square(im: Image.Image) -> Image.Image:
    """Them vien den cho du hinh vuong (khong ep meo cap tai). Dung tu model v3 (meta ear_square=true)."""
    s = max(im.size)
    out = Image.new("RGB", (s, s))
    out.paste(im, ((s - im.width) // 2, (s - im.height) // 2))
    return out


# ---------------------------------------------------------------- Ket qua
@dataclass
class Result:
    status: str                         # confident / uncertain / unknown / no_face
    species: str = ""                   # armiger / gentillis / poutensis
    confidence: float = 0.0
    probs: dict[str, float] = field(default_factory=dict)
    has_ear: bool = False
    head: str = ""                      # fused (mat+tai) hoac face (chi mat)
    detections: list = field(default_factory=list)
    face_crop: Image.Image | None = None
    ear_crop: Image.Image | None = None
    times_ms: dict[str, float] = field(default_factory=dict)

    @property
    def message(self) -> str:
        name = SPECIES_FULL.get(self.species, self.species)
        if self.status == "no_face":
            return "Không tìm thấy mặt dơi. Hãy chụp lại gần hơn, thấy rõ lá mũi."
        if self.status == "confident":
            return f"{name} ({self.confidence:.0%})"
        if self.status == "uncertain":
            return f"Có thể là {name} ({self.confidence:.0%}). Cần chuyên gia xác nhận."
        return f"Không xác định ({self.confidence:.0%}). Có thể là loài khác ngoài các loài đã học."


# ---------------------------------------------------------------- Pipeline
class BatPipeline:
    def __init__(self, det_model: Path = DET_MODEL, cls_dir: Path = CLS_DIR, threads: int | None = None):
        self.threads = threads
        self.det = YoloOnnx(det_model, threads=threads)
        self.load_classifier(cls_dir)

    def load_classifier(self, cls_dir: Path) -> None:
        """Nap (hoac doi sang) classifier khac; detector giu nguyen."""
        cls_dir = Path(cls_dir)
        meta = json.loads((cls_dir / "final_meta.json").read_text(encoding="utf-8"))
        self.cls_dir = cls_dir
        self.classes = meta["classes"]
        self.img = meta["img"]
        self.mean = np.array(meta["mean"], np.float32)[:, None, None]
        self.std = np.array(meta["std"], np.float32)[:, None, None]
        self.dual_branch = meta.get("dual_branch", True)         # True: 2 nhanh mat+tai rieng (model cu);
                                                                  # False: 1 anh "toan bo mat" (union box, model moi)
        if self.dual_branch:
            self.face_pad, self.ear_pad = meta["face_pad"], meta["ear_pad"]
            self.ear_square = meta.get("ear_square", False)          # v2: False (ep vuong), v3: True (them vien)
            self.face_max = meta.get("face_max", 384)                # kich thuoc crop phai giong luc train (v4-HR: 768)
            self.ear_height = meta.get("ear_height", 256)
            self.ear_max = meta.get("ear_max", 448)
            self.face_zoom = meta.get("face_zoom", 1.0)              # <1: lay phan giua crop mat (giong luc train)
        else:
            self.wf_pad = meta.get("wf_pad", 0.2)                    # pad cua union box mat+tai (export_crops_wholeface.py)
        self.t_high = meta.get("t_high", T_HIGH)
        self.t_low = meta.get("t_low", T_LOW)
        so = ort.SessionOptions()
        if self.threads:
            so.intra_op_num_threads = self.threads
        self.cls = ort.InferenceSession(str(cls_dir / "final.onnx"), so, providers=["CPUExecutionProvider"])

    def _tensor(self, im: Image.Image) -> np.ndarray:
        x = np.asarray(im.resize((self.img, self.img), Image.Resampling.BILINEAR), np.float32).transpose(2, 0, 1) / 255.0
        return ((x - self.mean) / self.std)[None].astype(np.float32)

    def classify_crops(self, face: Image.Image, ear: Image.Image | None) -> tuple[np.ndarray, str]:
        if not self.dual_branch:                      # model moi: 1 anh "toan bo mat", khong can tai rieng
            logits = self.cls.run(None, {"x": self._tensor(face)})[0]
            z = logits[0] - logits[0].max()
            return np.exp(z) / np.exp(z).sum(), "wholeface"
        ear_x = self._tensor(ear) if ear is not None else np.zeros((1, 3, self.img, self.img), np.float32)
        mask = np.array([1.0 if ear is not None else 0.0], np.float32)
        fused, face_logits, _ = self.cls.run(None, {"face": self._tensor(face), "ear": ear_x, "ear_mask": mask})
        logits, head = (fused, "fused") if ear is not None else (face_logits, "face")
        z = logits[0] - logits[0].max()
        return np.exp(z) / np.exp(z).sum(), head

    def __call__(self, im: Image.Image) -> Result:
        im = ImageOps.exif_transpose(im).convert("RGB")
        t0 = time.perf_counter()
        dets = pick(self.det(im, DET_CONF))
        t1 = time.perf_counter()
        faces = [d for d in dets if d[0] == FACE]
        ears = [d for d in dets if d[0] == EAR]
        if not faces:
            return Result("no_face", detections=dets, times_ms={"detect": (t1 - t0) * 1000})

        if not self.dual_branch:                      # model moi: 1 anh "toan bo mat" (union box mat+tai)
            boxes = [faces[0][2]] + [d[2] for d in ears]
            face_crop = union_crop(im, boxes, self.wf_pad)
            ear_crop = ear_pair(im, [xyxy_to_xywh(d[2]) for d in ears], 0.10, 256) if ears else None  # chi de hien thi
        else:
            face_crop = shrink(crop_pad(im, xyxy_to_xywh(faces[0][2]), self.face_pad), self.face_max)
            if self.face_zoom < 1:
                w, h = face_crop.size
                z = self.face_zoom
                face_crop = face_crop.crop((round(w * (1 - z) / 2), round(h * (1 - z) / 2), round(w * (1 + z) / 2), round(h * (1 + z) / 2)))
            ear_crop = None
            if ears:
                ear_crop = ear_pair(im, [xyxy_to_xywh(d[2]) for d in ears], self.ear_pad, self.ear_height)
                ear_crop = shrink(pad_square(ear_crop) if self.ear_square else ear_crop, self.ear_max)
        t2 = time.perf_counter()
        classify_ear = ear_crop if self.dual_branch else None
        probs, head = self.classify_crops(face_crop, classify_ear)
        t3 = time.perf_counter()

        k = int(probs.argmax())
        conf = float(probs[k])
        status = "confident" if conf >= self.t_high else "uncertain" if conf >= self.t_low else "unknown"
        return Result(status, self.classes[k], conf, dict(zip(self.classes, map(float, probs))), ear_crop is not None,
                      head, dets, face_crop, ear_crop,
                      {"detect": (t1 - t0) * 1000, "crop": (t2 - t1) * 1000, "classify": (t3 - t2) * 1000})


def draw_detections(im: Image.Image, dets) -> Image.Image:
    im = ImageOps.exif_transpose(im).convert("RGB")
    draw = ImageDraw.Draw(im)
    lw = max(3, im.width // 250)
    for c, cf, (x1, y1, x2, y2) in dets:
        color = (255, 85, 0) if c == FACE else (0, 220, 90)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=lw)
        draw.text((x1 + lw, y1 + lw), f"{'mặt' if c == FACE else 'tai'} {cf:.2f}", fill=color)
    return im


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Nhan dien doi tu dong lenh. Vd: python bat_pipeline.py --model 4-small anh1.jpg")
    ap.add_argument("images", nargs="*")
    ap.add_argument("--model", help="Chon model theo so loai + backbone: 3-large, 4-small, 5-large, "
                                     "4-vgg16_cbam, 4-clip_vit_b32, 4-mobilenet_v3_large ... (mac dinh: 4 loai Large)")
    ap.add_argument("--list", action="store_true", help="Liet ke cac model co san")
    args = ap.parse_args()
    models = find_classifiers()
    if args.list:
        for name, d in models.items():
            print(f"{name}  ->  {d}")
        sys.exit(0)
    cls_dir = CLS_DIR
    if args.model:
        def norm(s: str) -> str:
            for ch in "_- /":
                s = s.replace(ch, "")
            return s

        n, _, tag = args.model.lower().partition("-")
        tag = norm(tag or "large")
        hit = [d for name, d in models.items() if name.startswith(f"{n} lo") and tag in norm(name.lower())]
        if not hit:
            sys.exit(f"Khong tim thay model '{args.model}'. Dung --list de xem cac model.")
        cls_dir = hit[0]
    pipe = BatPipeline(cls_dir=cls_dir)
    print(f"Model: {len(pipe.classes)} loai {pipe.classes} | {cls_dir.name} | nguong chac chan {pipe.t_high:.0%}")
    for p in args.images:
        with Image.open(p) as im:
            r = pipe(im)
        t = " | ".join(f"{k} {v:.0f} ms" for k, v in r.times_ms.items())
        print(f"{Path(p).name[:50]:<50} {r.message}  [{r.head or '-'}; {t}]")
