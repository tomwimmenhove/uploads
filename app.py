from __future__ import annotations

import os
import math
import secrets
import base64

from io import BytesIO
from pathlib import Path
from typing import List
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

APP_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = APP_DIR / "uploads"
STATIC_DIR = APP_DIR / "static"
INDEX_HTML = STATIC_DIR / "index.html"

MAX_SIDE = 1600
JPEG_QUALITY = 82
PNG_COMPRESS_LEVEL = 6

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Image Upload Service")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

def generate_unique_filename(directory: str, extension: str, length: int = 22) -> str:
    """
    Generate a unique URL-safe Base64 filename.

    Args:
        directory: Directory to check for collisions.
        extension: File extension with or without the leading dot.
        length: Length of the Base64URL filename.

    Returns:
        Filename including extension (e.g. "AbCdEf123.png").
    """
    extension = extension.lstrip(".")

    # Number of random bytes needed to produce at least `length`
    # Base64 chars. Every 3 bytes become 4 chars.
    num_bytes = math.ceil(length * 3 / 4)

    while True:
        name = base64.urlsafe_b64encode(secrets.token_bytes(num_bytes))
        name = name.rstrip(b"=").decode("ascii")[:length]

        filename = f"{name}.{extension}"
        if not os.path.exists(os.path.join(directory, filename)):
            return filename

def has_transparency(img: Image.Image) -> bool:
    if img.mode in ("RGBA", "LA", "PA"):
        return True
    return "transparency" in img.info


def should_use_png(img: Image.Image) -> bool:
    if has_transparency(img):
        return True

    # Heuristic: screenshots, diagrams, UI captures, flat-color images.
    if img.mode in ("1", "L", "P"):
        return True

    sample = img.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
    colors = sample.getcolors(maxcolors=256 * 256)
    if colors is None:
        return False

    return len(colors) <= 1024


def normalize_for_save(img: Image.Image, output_format: str) -> Image.Image:
    img = ImageOps.exif_transpose(img)

    if output_format == "JPEG":
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        return img

    # PNG
    if img.mode in ("CMYK", "YCbCr", "LAB", "HSV", "I;16", "I", "F", "P"):
        img = img.convert("RGBA" if has_transparency(img) else "RGB")
    return img


def process_image(data: bytes) -> tuple[bytes, str]:
    try:
        with Image.open(BytesIO(data)) as img:
            img.load()

            output_format = "PNG" if should_use_png(img) else "JPEG"
            img = normalize_for_save(img, output_format)

            # Downscale, preserving aspect ratio, no upscaling.
            img.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)

            out = BytesIO()
            if output_format == "JPEG":
                img.save(
                    out,
                    format="JPEG",
                    quality=JPEG_QUALITY,
                    optimize=True,
                    progressive=True,
                )
                return out.getvalue(), "jpg"

            img.save(
                out,
                format="PNG",
                optimize=True,
                compress_level=PNG_COMPRESS_LEVEL,
            )
            return out.getvalue(), "png"

    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=415, detail="Unsupported image format") from exc
    except OSError as exc:
        raise HTTPException(status_code=400, detail="Failed to process image") from exc


def validate_download_filename(filename: str) -> str:
    # Accept only basename-style filenames like abc123.jpg / abc123.png
    if Path(filename).name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename")

    suffix = Path(filename).suffix.lower()
    if suffix not in (".png", ".jpg"):
        raise HTTPException(status_code=404, detail="File not found")

    return filename


@app.get("/")
def index() -> FileResponse:
    return FileResponse(INDEX_HTML)


@app.post("/upload")
async def upload_images(files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded")

    results = []

    for file in files:
        raw = await file.read()
        processed, ext = process_image(raw)

#        guid = uuid4().hex
#        filename = f"{guid}.{ext}"
        filename = generate_unique_filename(UPLOAD_DIR, ext, 10)
        path = UPLOAD_DIR / filename
        path.write_bytes(processed)

        # Relative URL: path-agnostic behind proxies and subpaths.
        results.append(
            {
                "filename": filename,
                "url": f"files/{filename}",
                "content_type": "image/png" if ext == "png" else "image/jpeg",
            }
        )

    return {"files": results}


@app.get("/files/{filename}")
def download_file(filename: str):
    filename = validate_download_filename(filename)
    path = UPLOAD_DIR / filename

    if not path.exists():
        raise HTTPException(status_code=404, detail="File not found")

    media_type = "image/png" if filename.endswith(".png") else "image/jpeg"
#    return FileResponse(path, media_type=media_type, filename=filename)
    return FileResponse(path, media_type=media_type)

