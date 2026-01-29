# Quantization: From Scratch

This repository contains a step-by-step guide to understanding and implementing Deep Learning Quantization in PyTorch. It progresses from the fundamental mathematics of mapping floating-point numbers to integers, all the way to advanced techniques used in modern LLM compression (like QLoRA and W8A32 inference).

## 📂 Learning Path

The notebooks are designed to be studied in the following order:

### 1. Fundamentals of Quantization
**File:** [`01_Symmetric_Asymmetric_Quantization.ipynb`](./01_Symmetric_Asymmetric_Quantization.ipynb)

Before compressing a model, you must understand the math behind mapping continuous probabilities (Float32) to discrete bins (Int8).
* **Concepts Covered:**
    * Affine (Asymmetric) Quantization formula: $q = x/s + z$.
    * Symmetric Quantization (forcing Zero Point to 0).
    * Calculating Scale ($s$) and Zero Point ($z$) automatically.
    * Visualizing quantization error distributions.

### 2. Granularity & Accuracy
**File:** [`02_FinerGranularity.ipynb`](./02_FinerGranularity.ipynb)

Applying a single scale factor to a whole matrix often destroys accuracy because of outliers. This notebook explores how "zooming in" improves performance.
* **Concepts Covered:**
    * **Per-Tensor:** One scale for the whole layer (Coarse).
    * **Per-Channel:** One scale per row/column (Standard for CNNs/Linear).
    * **Per-Group:** Blocking weights (e.g., group size 128) for high-precision LLM quantization.

### 3. W8A32 Inference Loop
**File:** [`03_W8A32Inference.ipynb`](./03_W8A32Inference.ipynb)

Simulates the standard technique used to run large models on consumer hardware.
* **Concepts Covered:**
    * **Storage:** Weights are saved as `int8` (4x memory reduction).
    * **Compute:** Activations remain `float32`.
    * **De-quantization:** On-the-fly conversion of weights back to float before matrix multiplication.

### 4. Building Custom Quantized Layers
**File:** [`04_custom_quantizer_layer.ipynb`](./04_custom_quantizer_layer.ipynb)

Moving from theory to software engineering. We build a drop-in replacement for `torch.nn.Linear`.
* **Concepts Covered:**
    * Creating a `W8A16LinearLayer` class in PyTorch.
    * Registering integer weights and float scales as buffers.
    * Recursively replacing layers in a real Hugging Face Transformer model (e.g., BERT, OPT, Llama).

### 5. Advanced: Bit Packing (2-bit/4-bit)
**File:** [`05_bit_packing.ipynb`](./05_bit_packing.ipynb)

When quantizing below 8 bits (e.g., 2-bit weights), standard data types (`uint8`) waste space. This notebook teaches how to "pack" multiple small weights into a single byte.
* **Concepts Covered:**
    * Bitwise operations (`<<`, `>>`, `|`, `&`).
    * Packing four 2-bit values into one 8-bit integer.
    * Unpacking logic for reconstruction.

---

## 🛠️ Requirements

To run these notebooks, you will need the following libraries:

```bash
pip install torch seaborn matplotlib transformers
