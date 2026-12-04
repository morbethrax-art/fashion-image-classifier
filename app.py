"""Fashion classifier demo — upload a clothing photo or pick a test image."""
import os
import gzip
from pathlib import Path

import gradio as gr
import numpy as np
import torch
from PIL import Image, ImageOps

from train import CLASSES, FashionCNN

ROOT = Path(__file__).parent
model = FashionCNN()
model.load_state_dict(torch.load(ROOT / "model.pt", map_location="cpu"))
model.eval()


def preprocess(img: Image.Image) -> torch.Tensor:
    """Match the training data: grey item on black background, centred, 28x28."""
    g = ImageOps.grayscale(img)
    arr = np.asarray(g, dtype=np.float32)
    if np.median(arr) > 127:          # photo on a light background -> invert
        g = ImageOps.invert(g)
    g = ImageOps.autocontrast(g)
    bbox = g.point(lambda v: 255 if v > 30 else 0).getbbox()
    if bbox:
        g = g.crop(bbox)
    side = max(g.size)
    canvas = Image.new("L", (side, side), 0)
    canvas.paste(g, ((side - g.size[0]) // 2, (side - g.size[1]) // 2))
    canvas = canvas.resize((24, 24), Image.LANCZOS)
    out = Image.new("L", (28, 28), 0)
    out.paste(canvas, (2, 2))
    return torch.tensor(np.asarray(out, dtype=np.float32) / 255.0)[None, None]


@torch.no_grad()
def classify(img):
    if img is None:
        return {}, None
    x = preprocess(img)
    probs = torch.softmax(model(x), 1)[0]
    view = Image.fromarray((x[0, 0].numpy() * 255).astype(np.uint8)).resize((140, 140), Image.NEAREST)
    return {CLASSES[i]: float(probs[i]) for i in range(10)}, view


def test_examples(n=8):
    ex_dir = ROOT / "examples"
    existing = sorted(ex_dir.glob("test_*.png")) if ex_dir.exists() else []
    if len(existing) >= n:
        return [str(p) for p in existing[:n]]
    with gzip.open(ROOT / "data" / "t10k-images-idx3-ubyte.gz") as f:
        x = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28)
    ex_dir.mkdir(exist_ok=True)
    paths = []
    for i in range(n):
        p = ex_dir / f"test_{i}.png"
        if not p.exists():
            Image.fromarray(x[i * 37]).resize((112, 112), Image.NEAREST).save(p)
        paths.append(str(p))
    return paths


with gr.Blocks(title="Fashion Classifier") as demo:
    gr.Markdown("# 👕 Fashion Image Classifier\nA convolutional neural network trained from scratch in PyTorch on 60,000 "
                "Fashion-MNIST images. Upload a photo of a single clothing item (plain background works best) or try a test image.")
    with gr.Row():
        inp = gr.Image(type="pil", label="Image")
        with gr.Column():
            label = gr.Label(num_top_classes=3, label="Prediction")
            seen = gr.Image(label="What the model sees (28×28)", height=160)
    gr.Examples(test_examples(), inp)
    inp.change(classify, inp, [label, seen])

if __name__ == "__main__":
    # 0.0.0.0 + $PORT so it also runs on hosts like Render; locally it opens on http://127.0.0.1:7860
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
