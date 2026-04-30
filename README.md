# Python GPU FFT Image Processing Pipeline

## Project Overview

This capstone project implements a Python-based GPU image-processing pipeline using **CuPy**. CuPy provides NumPy-like GPU arrays and calls NVIDIA CUDA libraries under the hood, including **cuFFT** for Fourier transforms.

The program batch-processes grayscale PNG images on a CUDA-capable GPU. If the input folder is empty, it generates 256 deterministic synthetic PNG images, processes them on the GPU, writes output images, and records execution evidence in a CSV log.

## Why This Project Uses GPU Hardware

The project uses GPU hardware in three ways:

1. **CuPy GPU arrays** store image data in device memory.
2. **cuFFT-backed operations** run `cp.fft.fft2` and `cp.fft.ifft2` on the GPU.
3. **CuPy ElementwiseKernel** runs custom CUDA elementwise kernels for normalization and blending.

This is not CPU-only Python or Python multithreading. The main image-processing work is executed on the GPU.

## Implemented Operations

The CLI supports these operations:

- `lowpass` — keeps low-frequency components using FFT filtering.
- `highpass` — keeps high-frequency components and emphasizes edges/textures.
- `sharpen` — blends the original image with a high-frequency enhanced image.
- `all` — runs all three operations for every input image.

## Repository Structure

```text
python_cuda_capstone/
├── README.md
├── requirements.txt
├── Makefile
├── run.sh
├── src/
│   └── gpu_fft_image_pipeline/
│       ├── __init__.py
│       └── main.py
├── input/
├── output/
├── logs/
└── docs/
    ├── PROJECT_DESCRIPTION.md
    └── PRESENTATION_SCRIPT.md
```

## Installation

This project requires a CUDA-capable NVIDIA GPU and a CUDA-compatible CuPy package.

For CUDA 12.x:

```bash
python3 -m pip install -r requirements.txt
```

If your environment uses CUDA 11.x, replace `cupy-cuda12x` in `requirements.txt` with the correct CuPy package for your CUDA version, such as `cupy-cuda11x`.

## Run Instructions

Default run:

```bash
./run.sh
```

Equivalent manual command:

```bash
python3 -m src.gpu_fft_image_pipeline.main \
  --input input \
  --output output \
  --log logs/execution_log.csv \
  --operation all \
  --generate-count 256 \
  --width 256 \
  --height 256
```

## CLI Arguments

```text
--input             Input image directory
--output            Output image directory
--log               CSV execution log path
--operation         lowpass, highpass, sharpen, or all
--generate-count    Number of synthetic images generated if input is empty
--width             Width of generated images
--height            Height of generated images
--cutoff-ratio      FFT frequency cutoff ratio
--strength          Blend strength for sharpen output
--overwrite-inputs  Regenerate input images even if input files already exist
```

## Output Files

After execution, the project writes:

```text
input/                         Generated or supplied input PNG images
output/lowpass/                Low-pass FFT-filtered images
output/highpass/               High-pass FFT-filtered images
output/sharpen/                Sharpened images
logs/execution_log.csv         Proof-of-execution CSV log
```

The CSV log includes:

```text
image_id,input_path,width,height,operation,mean_input_intensity,max_input_intensity,gpu_time_ms,outputs_written
```

The file also records the detected GPU device at the top of the log.

## Proof of Execution

For submission, include:

- several generated input PNG images from `input/`
- output PNG images from `output/lowpass/`, `output/highpass/`, and `output/sharpen/`
- `logs/execution_log.csv`
- terminal screenshot or screen recording showing `./run.sh` execution

## Project Notes

Image processing is a good GPU workload because many image operations can be expressed as parallel array operations. Frequency-domain filtering is especially useful here because the 2D FFT and inverse FFT are computationally heavy operations that map well to GPU acceleration through cuFFT.

## Future Work

Possible extensions:

- compare GPU runtime against a CPU NumPy/SciPy baseline
- add CUDA streams for overlapping transfers and computation
- support RGB output instead of grayscale-only output
- add batched FFT processing
- add larger real-world datasets from SIPI or UCI
