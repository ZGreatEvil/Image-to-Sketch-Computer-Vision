# Image to Sketch — Computer Vision

Sketchify is a computer vision system that converts images into pencil sketches using local feature extraction and adaptive enhancement, while preserving the overall structure and quality of the original image. Aimed at amateur drawing enthusiasts who want a sketch reference but don't know where to start.

---

## Table of Contents

- [About](#about)
- [How It Works](#how-it-works)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [License](#license)

---

## About

Sketchify applies a classical computer vision pipeline — no deep learning required — to transform any input image into a pencil-style sketch. The system uses Sobel gradient analysis and Laplacian structure detection to guide an adaptive enhancement pass on top of a Gaussian-blur-based base sketch.

Two interfaces are provided: a Gradio web UI (`main.py`) and a Flask web server (`sketchify_flask.py`).

---

## How It Works

The pipeline runs in four stages:

**1. Preprocessing**
The input image is converted to grayscale and pixel intensities are normalised to the [0, 1] range.

**2. Local Feature Extraction**
Sobel operators compute horizontal and vertical gradients to produce an edge strength map. A Laplacian filter captures fine local structure. Both are normalised independently.

**3. Base Sketch Generation**
A pencil sketch effect is produced by inverting the grayscale image, applying a Gaussian blur, and using dodge blending to recover line detail.

**4. Adaptive Feature-Guided Enhancement**
A shadow map derived from the gradient suppresses washed-out bright regions. Structure from the Laplacian is then used to reinforce fine detail without introducing harsh edges.

---

## Project Structure

```
image-to-sketch-computer-vision/
├── main.py                # Main pipeline + Gradio UI
├── BASELINE.py            # Baseline comparison implementation
├── sketchify_flask.py     # Flask web server (placeholder)
├── images/                # Sample input/output images
├── image.webp             # Sample input image
├── image (2).webp         # Sample input image
├── BASELINE.webp          # Baseline output
├── BASELINE (2).webp      # Baseline output
└── LICENSE
```

---

## Getting Started

### Prerequisites

- Python 3.8+

### Install Dependencies

```bash
pip install opencv-python numpy pillow gradio
```

### Clone the Repository

```bash
git clone https://github.com/ZGreatEvil/image-to-sketch-computer-vision.git
cd image-to-sketch-computer-vision
```

---

## Usage

### Gradio UI

```bash
python main.py
```

This launches a local web interface where you can upload any image and receive the sketch output. A public shareable link is also generated automatically.

### Flask Server

```bash
python sketchify_flask.py
```

Runs a Flask API server for integration into other applications (implementation in progress).

---

## License

This project is licensed under the [MIT License](./LICENSE).
