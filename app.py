"""Web app nhan dien loai doi (Gradio). Chay tren PC hoac Raspberry Pi.

    python app/app.py                 # mo http://localhost:7860
    python app/app.py --lan           # cho may khac trong mang LAN truy cap (vd tren Pi)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr
from PIL import Image

from bat_pipeline import APP_DIR, ROOT, BatPipeline, draw_detections, find_classifiers

CLASSIFIERS = find_classifiers()
pipe = BatPipeline()
STATUS_COLOR = {"confident": "#1e8e3e", "uncertain": "#e37400", "unknown": "#5f6368", "no_face": "#c5221f"}


def header() -> str:
    return ("## Nhận diện dơi lá mũi *Hipposideros*\n"
            f"Phân biệt {len(pipe.classes)} loài: " + ", ".join(f"*H. {c}*" for c in pipe.classes) + ". "
            "Chụp **cận mặt, thấy rõ lá mũi**; có tai càng tốt.\n\n"
            f"Kết luận: ≥ {pipe.t_high:.0%} là chắc chắn · {pipe.t_low:.0%}–{pipe.t_high:.0%} cần chuyên gia xác nhận · "
            f"< {pipe.t_low:.0%} là không xác định (có thể là loài khác).")


def switch_model(name: str):
    pipe.load_classifier(CLASSIFIERS[name])
    return header(), None, None, None, None, {}, ""


def run(path: str | None):
    if not path:
        return None, None, None, {}, ""
    with Image.open(path) as im:
        im.load()
        r = pipe(im)
        boxed = draw_detections(im, r.detections)
    t = " · ".join(f"{k} {v:.0f} ms" for k, v in r.times_ms.items())
    detail = ""
    HEAD_LABEL = {"fused": "mặt + tai (2 nhánh)", "face": "chỉ mặt (không thấy tai)",
                  "wholeface": "toàn bộ mặt" + (" + tai" if r.has_ear else " (không thấy tai)")}
    if r.status != "no_face":
        detail = (f"<br><small>Dựa trên: {HEAD_LABEL.get(r.head, r.head)}"
                  f" · {t} · tổng {sum(r.times_ms.values()):.0f} ms</small>")
    verdict = (f"<div style='font-size:1.4em;font-weight:600;color:{STATUS_COLOR[r.status]}'>{r.message}</div>"
               f"{detail}")
    return boxed, r.face_crop, r.ear_crop, r.probs, verdict


examples = sorted(str(p) for p in (APP_DIR / "examples").glob("*.jpg")) or [str(p) for p in [
    ROOT / "dataset_unified/images/Hipposideros_armiger/NH_103/NH_103__Hipposideros_armiger.jpg",
    ROOT / "dataset_unified/images/Hipposideros_gentillis/B015/B015__IMG_1046.jpg",
    ROOT / "dataset_unified/images/Hipposideros_poutensis/B05/B05__IMG_0939.jpg",
    ROOT / "dataset_unified/images/_other_species/Hipposideros_swinhoei/BNB_094/BNB_094__IMG_8745.jpg",
] if p.exists()]

with gr.Blocks(title="Nhận diện dơi Hipposideros") as demo:
    title = gr.Markdown(header())
    if len(CLASSIFIERS) > 1:
        current = next((k for k, v in CLASSIFIERS.items() if v.resolve() == pipe.cls_dir.resolve()), None)
        model_dd = gr.Dropdown(list(CLASSIFIERS), value=current, label="Model (số loài · backbone · kiểu ảnh)",
                               info="Ít loài hơn = chính xác hơn. Backbone MobileNetV3/VGG16-CBAM nhẹ và nhanh; "
                                    "CLIP ViT-B/32 nặng hơn nhiều, phù hợp PC hơn Raspberry Pi.")
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(type="filepath", label="Ảnh dơi", sources=["upload", "webcam"])
            btn = gr.Button("Nhận diện", variant="primary")
            if examples:
                gr.Examples(examples, inp)
        with gr.Column(scale=1):
            verdict = gr.HTML()
            probs = gr.Label(label="Xác suất", num_top_classes=5)
            boxed = gr.Image(label="Vùng phát hiện (cam = mặt, xanh = tai)")
            with gr.Row():
                face = gr.Image(label="Mặt đưa vào model", height=180)
                ear = gr.Image(label="Tai đưa vào model", height=180)
    btn.click(run, inp, [boxed, face, ear, probs, verdict])
    inp.change(run, inp, [boxed, face, ear, probs, verdict])
    if len(CLASSIFIERS) > 1:
        model_dd.change(switch_model, model_dd, [title, inp, boxed, face, ear, probs, verdict])

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lan", action="store_true", help="Lang nghe 0.0.0.0 de may khac trong LAN truy cap")
    ap.add_argument("--share", action="store_true", help="Tao link cong khai qua Gradio (*.gradio.live), het han sau ~72h")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    on_cloud = bool(os.environ.get("SPACE_ID") or os.environ.get("RENDER"))  # HF Spaces / Render.com
    demo.launch(server_name="0.0.0.0" if (a.lan or on_cloud) else "127.0.0.1",
                server_port=int(os.environ.get("PORT", a.port)), share=a.share)
