#!/usr/bin/env python3
"""GPU FFT Image Processing Pipeline.

This capstone project processes many PNG images using Python and GPU acceleration.
It uses CuPy arrays, CuPy FFT operations backed by NVIDIA cuFFT, and CuPy
ElementwiseKernel operations for pixel-level GPU transforms.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

try:
    import cupy as cp
except Exception as exc:  # pragma: no cover - environment dependent
    cp = None
    CUPY_IMPORT_ERROR = exc
else:
    CUPY_IMPORT_ERROR = None


SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


@dataclass(frozen=True)
class RunConfig:
    input_dir: Path
    output_dir: Path
    log_path: Path
    operation: str
    generate_count: int
    width: int
    height: int
    cutoff_ratio: float
    strength: float
    overwrite_inputs: bool


normalize_kernel = None
blend_kernel = None


def require_gpu() -> None:
    """Fail fast when CuPy/CUDA is unavailable."""
    if cp is None:
        raise RuntimeError(
            "CuPy could not be imported. Install a CUDA-matched CuPy package, "
            "for example: pip install cupy-cuda12x. Original error: "
            f"{CUPY_IMPORT_ERROR}"
        )
    try:
        device_count = cp.cuda.runtime.getDeviceCount()
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(f"CUDA device query failed: {exc}") from exc
    if device_count < 1:
        raise RuntimeError("No CUDA-capable GPU device was found.")


def get_gpu_name() -> str:
    props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    raw_name = props["name"]
    if isinstance(raw_name, bytes):
        return raw_name.decode("utf-8", errors="replace")
    return str(raw_name)


def build_kernels() -> None:
    """Create reusable CuPy GPU kernels."""
    global normalize_kernel, blend_kernel
    normalize_kernel = cp.ElementwiseKernel(
        "float32 x, float32 lo, float32 hi",
        "uint8 y",
        """
        float denom = hi - lo;
        float scaled = denom > 1e-6f ? (x - lo) * 255.0f / denom : 0.0f;
        scaled = scaled < 0.0f ? 0.0f : scaled;
        scaled = scaled > 255.0f ? 255.0f : scaled;
        y = (unsigned char)(scaled + 0.5f);
        """,
        "normalize_to_uint8",
    )

    blend_kernel = cp.ElementwiseKernel(
        "uint8 original, uint8 enhanced, float32 strength",
        "uint8 output",
        """
        float mixed = (1.0f - strength) * (float)original + strength * (float)enhanced;
        mixed = mixed < 0.0f ? 0.0f : mixed;
        mixed = mixed > 255.0f ? 255.0f : mixed;
        output = (unsigned char)(mixed + 0.5f);
        """,
        "blend_uint8",
    )


def parse_args(argv: list[str]) -> RunConfig:
    parser = argparse.ArgumentParser(
        description="Batch-process PNG images on the GPU using Python, CuPy, and cuFFT."
    )
    parser.add_argument("--input", type=Path, default=Path("input"), help="Input image folder.")
    parser.add_argument("--output", type=Path, default=Path("output"), help="Output folder.")
    parser.add_argument("--log", type=Path, default=Path("logs/execution_log.csv"), help="CSV log path.")
    parser.add_argument(
        "--operation",
        choices=["lowpass", "highpass", "sharpen", "all"],
        default="all",
        help="GPU operation to run.",
    )
    parser.add_argument("--generate-count", type=int, default=256, help="Synthetic PNG images to generate if input is empty.")
    parser.add_argument("--width", type=int, default=256, help="Generated image width.")
    parser.add_argument("--height", type=int, default=256, help="Generated image height.")
    parser.add_argument("--cutoff-ratio", type=float, default=0.12, help="Frequency cutoff as a fraction of image radius.")
    parser.add_argument("--strength", type=float, default=0.65, help="Blend strength for sharpen output.")
    parser.add_argument("--overwrite-inputs", action="store_true", help="Regenerate synthetic inputs even when files exist.")
    args = parser.parse_args(argv)

    if args.generate_count < 1:
        parser.error("--generate-count must be positive")
    if args.width < 32 or args.height < 32:
        parser.error("--width and --height must be at least 32")
    if not (0.01 <= args.cutoff_ratio <= 0.5):
        parser.error("--cutoff-ratio must be between 0.01 and 0.5")
    if not (0.0 <= args.strength <= 1.0):
        parser.error("--strength must be between 0 and 1")

    return RunConfig(
        input_dir=args.input,
        output_dir=args.output,
        log_path=args.log,
        operation=args.operation,
        generate_count=args.generate_count,
        width=args.width,
        height=args.height,
        cutoff_ratio=args.cutoff_ratio,
        strength=args.strength,
        overwrite_inputs=args.overwrite_inputs,
    )


def generate_synthetic_images(input_dir: Path, count: int, width: int, height: int, overwrite: bool) -> None:
    """Generate deterministic grayscale PNG inputs for reproducible proof artifacts."""
    input_dir.mkdir(parents=True, exist_ok=True)
    existing = list(find_images(input_dir))
    if existing and not overwrite:
        return

    if overwrite:
        for path in existing:
            path.unlink()

    y_grid, x_grid = np.mgrid[0:height, 0:width]
    center_x = width / 2.0
    center_y = height / 2.0

    for idx in range(count):
        gradient = (x_grid / max(1, width - 1)) * 90.0
        waves = 55.0 * np.sin((x_grid + idx * 3) / 12.0) + 45.0 * np.cos((y_grid + idx * 5) / 17.0)
        radius = np.sqrt((x_grid - center_x) ** 2 + (y_grid - center_y) ** 2)
        rings = 45.0 * np.sin(radius / (4.0 + (idx % 7)))
        stripes = ((x_grid + idx * 4) % (18 + (idx % 5) * 3) < 8).astype(np.float32) * 40.0
        image = 95.0 + gradient + waves + rings + stripes
        image = np.clip(image, 0, 255).astype(np.uint8)
        Image.fromarray(image, mode="L").save(input_dir / f"image_{idx:04d}.png")


def find_images(input_dir: Path) -> Iterable[Path]:
    if not input_dir.exists():
        return []
    return sorted(path for path in input_dir.iterdir() if path.suffix.lower() in SUPPORTED_EXTENSIONS)


def load_grayscale(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def save_grayscale(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array.astype(np.uint8), mode="L").save(path)


def build_frequency_mask(height: int, width: int, cutoff_ratio: float, mode: str):
    yy = cp.fft.fftfreq(height).reshape(-1, 1)
    xx = cp.fft.fftfreq(width).reshape(1, -1)
    radius = cp.sqrt(xx * xx + yy * yy)
    cutoff = cutoff_ratio * math.sqrt(0.5)
    lowpass = radius <= cutoff
    if mode == "lowpass":
        return lowpass.astype(cp.float32)
    if mode == "highpass":
        return (~lowpass).astype(cp.float32)
    raise ValueError(f"Unsupported mask mode: {mode}")


def fft_filter_uint8(image_gpu, cutoff_ratio: float, mode: str):
    """Apply low-pass or high-pass filtering using cuFFT through CuPy."""
    height, width = image_gpu.shape
    image_f32 = image_gpu.astype(cp.float32)
    spectrum = cp.fft.fft2(image_f32)
    mask = build_frequency_mask(height, width, cutoff_ratio, mode)
    filtered = cp.fft.ifft2(spectrum * mask).real.astype(cp.float32)
    lo = filtered.min()
    hi = filtered.max()
    return normalize_kernel(filtered, lo, hi)


def sharpen_uint8(image_gpu, cutoff_ratio: float, strength: float):
    highpass = fft_filter_uint8(image_gpu, cutoff_ratio, "highpass")
    return blend_kernel(image_gpu, highpass, np.float32(strength))


def process_one_image(path: Path, output_dir: Path, operation: str, cutoff_ratio: float, strength: float) -> dict[str, object]:
    original_cpu = load_grayscale(path)
    start = cp.cuda.Event()
    end = cp.cuda.Event()

    image_gpu = cp.asarray(original_cpu)
    cp.cuda.Stream.null.synchronize()

    start.record()
    outputs = {}
    if operation in ("lowpass", "all"):
        outputs["lowpass"] = fft_filter_uint8(image_gpu, cutoff_ratio, "lowpass")
    if operation in ("highpass", "all"):
        outputs["highpass"] = fft_filter_uint8(image_gpu, cutoff_ratio, "highpass")
    if operation in ("sharpen", "all"):
        outputs["sharpen"] = sharpen_uint8(image_gpu, cutoff_ratio, strength)

    mean_input = float(image_gpu.astype(cp.float32).mean())
    max_input = int(image_gpu.max())
    end.record()
    end.synchronize()
    elapsed_ms = cp.cuda.get_elapsed_time(start, end)

    saved_outputs: list[str] = []
    for name, output_gpu in outputs.items():
        output_cpu = cp.asnumpy(output_gpu)
        out_path = output_dir / name / f"{path.stem}_{name}.png"
        save_grayscale(out_path, output_cpu)
        saved_outputs.append(str(out_path))

    return {
        "input_path": str(path),
        "width": int(original_cpu.shape[1]),
        "height": int(original_cpu.shape[0]),
        "operation": operation,
        "mean_input_intensity": round(mean_input, 4),
        "max_input_intensity": max_input,
        "gpu_time_ms": round(float(elapsed_ms), 4),
        "outputs_written": ";".join(saved_outputs),
    }


def write_log_header(log_path: Path, gpu_name: str, config: RunConfig) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", newline="", encoding="utf-8") as handle:
        handle.write(f"# GPU FFT Image Processing Pipeline\n")
        handle.write(f"# GPU Device,{gpu_name}\n")
        handle.write(f"# Operation,{config.operation}\n")
        handle.write(f"# Cutoff Ratio,{config.cutoff_ratio}\n")
        handle.write(f"# Strength,{config.strength}\n")
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "image_id",
                "input_path",
                "width",
                "height",
                "operation",
                "mean_input_intensity",
                "max_input_intensity",
                "gpu_time_ms",
                "outputs_written",
            ],
        )
        writer.writeheader()


def append_log_rows(log_path: Path, rows: list[dict[str, object]]) -> None:
    with log_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "image_id",
                "input_path",
                "width",
                "height",
                "operation",
                "mean_input_intensity",
                "max_input_intensity",
                "gpu_time_ms",
                "outputs_written",
            ],
        )
        for idx, row in enumerate(rows):
            writer.writerow({"image_id": idx, **row})


def run(config: RunConfig) -> None:
    require_gpu()
    build_kernels()

    generate_synthetic_images(
        config.input_dir,
        config.generate_count,
        config.width,
        config.height,
        config.overwrite_inputs,
    )
    image_paths = list(find_images(config.input_dir))
    if not image_paths:
        raise RuntimeError(f"No supported images found in {config.input_dir}")

    config.output_dir.mkdir(parents=True, exist_ok=True)
    gpu_name = get_gpu_name()
    write_log_header(config.log_path, gpu_name, config)

    print("GPU FFT Image Processing Pipeline")
    print(f"GPU device: {gpu_name}")
    print(f"Images found: {len(image_paths)}")
    print(f"Operation: {config.operation}")

    rows: list[dict[str, object]] = []
    wall_start = time.perf_counter()
    for path in image_paths:
        row = process_one_image(
            path=path,
            output_dir=config.output_dir,
            operation=config.operation,
            cutoff_ratio=config.cutoff_ratio,
            strength=config.strength,
        )
        rows.append(row)
        print(f"Processed {path.name}: {row['gpu_time_ms']} ms")

    append_log_rows(config.log_path, rows)
    wall_elapsed = time.perf_counter() - wall_start
    print(f"Completed {len(rows)} images in {wall_elapsed:.3f} seconds.")
    print(f"Log written to: {config.log_path}")
    print(f"Outputs written to: {config.output_dir}")


def main(argv: list[str] | None = None) -> int:
    try:
        config = parse_args(sys.argv[1:] if argv is None else argv)
        run(config)
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
