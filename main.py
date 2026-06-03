import cv2
import numpy as np
from PIL import Image
import gradio as gr

# -----------------------------------------------------------
# 1. Preprocessing
# -----------------------------------------------------------

def preprocess_image(img):
    img = img.convert("RGB") # convert to RGB
    gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY) # convert to grayscale
    gray = gray.astype(np.float32) / 255.0 # normalise intensity
    return gray


# -----------------------------------------------------------
# 2. Local Feature Extraction (LO2)
# -----------------------------------------------------------

def extract_local_features(gray):
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    
    # gradient magnitude (edge strength)
    gradient_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)
    gradient_mag /= (gradient_mag.max() + 1e-8)

    # Laplacian (local structure)
    laplacian = cv2.Laplacian(gray, cv2.CV_32F)
    laplacian = np.abs(laplacian)
    laplacian /= (laplacian.max() + 1e-8)

    return gradient_mag, laplacian


# -----------------------------------------------------------
# Base Sketch Generation Model
# -----------------------------------------------------------

def generate_base_sketch(gray, blur_size=25):
    # Generate a base pencil sketch using adaptive Gaussian blur.
    inv = 1.0 - gray
    blur = cv2.GaussianBlur(inv, (blur_size, blur_size), 0)

    eps = 1e-3
    sketch = gray / (1.0 - blur + eps)
    sketch = np.clip(sketch, 0, 1)

    return sketch


# -----------------------------------------------------------
# Adaptive Feature-Guided Enhancement
# -----------------------------------------------------------

def adaptive_enhancement(
    base_sketch,
    gradient,
    structure,
    shadow_weight=0.35,
    structure_weight=0.25
):

    # recover missing lines in bright regions
    shadow_map = np.power(1.0 - gradient, 1.5)
    enhanced = (1 - shadow_weight) * base_sketch + shadow_weight * shadow_map

    # reinforce structure without harsh edges
    white_mask = enhanced > 0.85
    enhanced[white_mask] -= structure_weight * structure[white_mask]

    enhanced = np.clip(enhanced, 0, 1)
    return enhanced


# -----------------------------------------------------------
# Sketchify Pipeline (Core System)
# -----------------------------------------------------------

def sketchify_pipeline(img):

    gray = preprocess_image(img)
    gradient, structure = extract_local_features(gray)

    base_sketch = generate_base_sketch(gray)
    final_sketch = adaptive_enhancement(base_sketch, gradient, structure)

    output = (final_sketch * 255).astype(np.uint8)
    output = cv2.cvtColor(output, cv2.COLOR_GRAY2RGB)
    return Image.fromarray(output)


# -----------------------------------------------------------
# Gradio Application
# -----------------------------------------------------------

def run_sketchify(img):
    return sketchify_pipeline(img)

iface = gr.Interface(
    fn=run_sketchify,
    inputs=gr.Image(type="pil", label="Upload Image"),
    outputs=gr.Image(type="pil", label="Sketch Output"),
    title="Sketchify: Image-to-Sketch Conversion Using Local Feature Analysis",
    description=(
        "Sketchify is a computer vision system that converts images "
        "into pencil sketches using local feature extraction and "
        "adaptive enhancement, while preserving original image quality. "
        "Aimed at amateur drawing enthusiasts seeking a way to create a sketch, but not knowing where to start."
    )
)

iface.launch(share=True)
