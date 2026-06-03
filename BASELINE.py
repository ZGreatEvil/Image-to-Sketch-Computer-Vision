# ============================================================
# Baseline Pencil Sketch Generator (Fixed Parameters)
# Computer Vision Final Project (Baseline)
#
# Classic method:
# grayscale → inversion → Gaussian blur → colour dodge.
# Blur size is fixed to 5.
# No feature extraction, no adaptation.
# ============================================================

import cv2
import numpy as np
from PIL import Image
import gradio as gr

# ============================================================
# BASELINE SKETCH FUNCTION
# ============================================================

def baseline_pencil_sketch(img):
    """
    Generate a basic pencil sketch using a classical method
    with a fixed blur size.
    """
    # Convert to grayscale
    gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
    gray = gray.astype(np.float32) / 255.0

    # Invert
    inv = 1.0 - gray

    # Fixed Gaussian blur (kernel size = 5)
    blur = cv2.GaussianBlur(inv, (5, 5), 0)

    # Colour dodge
    eps = 1e-3
    sketch = gray / (1.0 - blur + eps)
    sketch = np.clip(sketch, 0, 1)

    # Convert back to image
    output = (sketch * 255).astype(np.uint8)
    output = cv2.cvtColor(output, cv2.COLOR_GRAY2RGB)
    return Image.fromarray(output)


# ============================================================
# GRADIO APPLICATION (BASELINE)
# ============================================================

def run_baseline(img):
    return baseline_pencil_sketch(img)

iface = gr.Interface(
    fn=run_baseline,
    inputs=gr.Image(type="pil", label="Upload Image"),
    outputs=gr.Image(type="pil", label="Baseline Sketch Output"),
    title="Baseline Pencil Sketch Generator",
    description=(
        "Baseline pencil sketch algorithm with fixed parameters. "
        "Used for comparison with the proposed Sketchify model."
    )
)

iface.launch(share=True)
