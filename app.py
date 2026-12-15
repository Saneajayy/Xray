
import torch
import torch.nn as nn
import torchvision
import numpy as np
import gradio as gr

from PIL import Image
from pathlib import Path
from contextlib import nullcontext

# Configuration
MODEL_PATH = Path(__file__).parent / "best.pt"
IMG = 224
THRESHOLD = 0.99

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

use_amp = device.type == "cuda"

# Load ResNet18
model = torchvision.models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 4)

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

try:
    state = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )
except TypeError:
    state = torch.load(MODEL_PATH, map_location=device)

model.load_state_dict(state)
model = model.to(device).eval()

# ImageNet normalization
MEAN = torch.tensor(
    [0.485, 0.456, 0.406]
).view(3, 1, 1)

STD = torch.tensor(
    [0.229, 0.224, 0.225]
).view(3, 1, 1)


def preprocess_pil(img):
    img = img.convert("L").resize(
        (IMG, IMG),
        Image.Resampling.BILINEAR
    )

    arr = np.asarray(img, dtype=np.float32)

    low, high = np.percentile(arr, (1, 99))

    arr = np.clip(
        (arr - low) / (high - low + 1e-6),
        0, 1
    )

    return torch.from_numpy(arr.copy()).float()


def to_3ch(x):
    x = x.unsqueeze(0).repeat(3, 1, 1)
    return (x - MEAN) / STD


@torch.inference_mode()
def auto_correct_safe(img):

    if not isinstance(img, Image.Image):
        img = Image.fromarray(np.asarray(img))

    original = img.convert("L")

    x = preprocess_pil(original)
    x = to_3ch(x).unsqueeze(0).to(device)

    context = (
        torch.autocast("cuda", dtype=torch.float16)
        if use_amp else nullcontext()
    )

    with context:
        logits = model(x)

    probabilities = logits.float().softmax(dim=1)[0]

    confidence, prediction = probabilities.max(dim=0)

    k = int(prediction)
    confidence = float(confidence)
    rotation = k * 90

    if confidence < THRESHOLD:
        return (
            original,
            rotation,
            confidence,
            "HUMAN REVIEW REQUIRED"
        )

    corrected = original.rotate(
        -rotation,
        expand=True
    )

    status = (
        "NO ROTATION REQUIRED"
        if k == 0
        else "ROTATION CORRECTED SUCCESSFULLY"
    )

    return corrected, rotation, confidence, status


def predict(img):

    if img is None:
        return None, "Please upload an X-ray."

    corrected, rotation, confidence, status = (
        auto_correct_safe(img)
    )

    decision = (
        "Accepted for automatic correction"
        if confidence >= THRESHOLD
        else "Automatic correction withheld"
    )

    details = f"""
## Prediction Results

**Predicted rotation:** {rotation}°

**Model confidence:** {confidence * 100:.2f}%

**Status:** {status}

**Decision:** {decision}

---
*Educational research prototype. Not clinically validated.*
"""

    return corrected, details


with gr.Blocks(title="Chest X-ray Auto-Rotation") as demo:

    gr.Markdown("""
    # Chest X-ray Auto-Rotation

    ### AI-based Orientation Detection and Correction

    Upload a chest X-ray to detect artificial
    90-degree rotations and correct them.

    **Architecture:** ResNet18 | **Framework:** PyTorch
    """)

    with gr.Row():
        input_img = gr.Image(type="pil", label="Upload Chest X-ray")
        output_img = gr.Image(label="Processed Chest X-ray")

    button = gr.Button(
        "Detect & Correct Orientation",
        variant="primary"
    )

    result = gr.Markdown()

    button.click(
        predict,
        inputs=input_img,
        outputs=[output_img, result]
    )

    gr.Markdown(
        "*Research prototype only. Not validated for clinical use.*"
    )


if __name__ == "__main__":
    demo.queue(max_size=8)
    demo.launch()
