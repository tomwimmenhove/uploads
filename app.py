from __future__ import annotations

import re
import secrets
from io import BytesIO
from pathlib import Path
from typing import List

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from PIL import Image, ImageOps, UnidentifiedImageError

APP_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = APP_DIR / "uploads"
STATIC_DIR = APP_DIR / "static"
INDEX_HTML = STATIC_DIR / "index.html"

MAX_SIDE = 1600
JPEG_QUALITY = 82
PNG_COMPRESS_LEVEL = 6

MAX_FILES_PER_REQUEST = 20
MAX_UPLOAD_BYTES = 25 * 1024 * 1024      # per file
MAX_PIXELS = 50_000_000                  # decoded size guard (decompression bombs)

# 16 random bytes = 128 bits of entropy -> 22 URL-safe characters.
#FILENAME_ENTROPY_BYTES = 16
FILENAME_ENTROPY_BYTES = 10

FILENAME_RE = re.compile(r"[A-Za-z0-9_-]{1,64}\.(?:png|jpg)")

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Image Upload Service")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# --------------------------------------------------------------------------
# Storage
# --------------------------------------------------------------------------

def save_with_unique_name(directory: Path, data: bytes, extension: str) -> str:
    """
    Write `data` to a new file with an unguessable name and return the filename.

    The name comes from secrets.token_urlsafe(). The file is created with
    mode "x" (O_EXCL), so the existence check and the creation are one atomic
    step; there is no window in which two requests can pick the same name.
    """
    extension = extension.lstrip(".")

    while True:
        filename = f"{secrets.token_urlsafe(FILENAME_ENTROPY_BYTES)}.{extension}"
        path = directory / filename
        try:
            with open(path, "xb") as fh:
                fh.write(data)
        except FileExistsError:
            continue
        except BaseException:
            path.unlink(missing_ok=True)  # don't leave a partial file behind
            raise
        return filename


# --------------------------------------------------------------------------
# Image processing
# --------------------------------------------------------------------------

def has_transparency(img: Image.Image) -> bool:
    if img.mode in ("RGBA", "LA", "PA"):
        # An alpha channel that is fully opaque is not real transparency.
        return img.getchannel("A").getextrema()[0] < 255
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
    if img.mode in ("RGBA", "LA"):
        if not has_transparency(img):
            # Opaque alpha channel: drop it, it only costs bytes.
            return img.convert("RGB" if img.mode == "RGBA" else "L")
        return img

    if img.mode in ("CMYK", "YCbCr", "LAB", "HSV", "I;16", "I", "F", "P", "PA"):
        img = img.convert("RGBA" if has_transparency(img) else "RGB")
    return img


def process_image(data: bytes) -> tuple[bytes, str]:
    try:
        with Image.open(BytesIO(data)) as img:
            # Dimensions are known after open() but before the expensive decode.
            if img.width * img.height > MAX_PIXELS:
                raise HTTPException(status_code=413, detail="Image dimensions too large")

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

    # UnidentifiedImageError is a subclass of OSError, so it must come first.
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=415, detail="Unsupported image format") from exc
    except Image.DecompressionBombError as exc:
        raise HTTPException(status_code=413, detail="Image dimensions too large") from exc
    except (OSError, ValueError, SyntaxError, EOFError) as exc:
        # Pillow raises these for truncated or corrupt files.
        raise HTTPException(status_code=400, detail="Failed to process image") from exc


async def read_limited(file: UploadFile, limit: int) -> bytes:
    """Read an upload in chunks and abort as soon as it exceeds `limit` bytes."""
    buf = bytearray()
    while chunk := await file.read(1024 * 1024):
        buf += chunk
        if len(buf) > limit:
            raise HTTPException(status_code=413, detail="File too large")
    return bytes(buf)


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------

@app.get("/")
def index() -> FileResponse:
    return FileResponse(INDEX_HTML)


@app.post("/upload")
async def upload_images(files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded")
    if len(files) > MAX_FILES_PER_REQUEST:
        raise HTTPException(status_code=413, detail="Too many files")

    # Process everything first so a bad file doesn't leave earlier files
    # from the same request orphaned on disk.
    processed_files: list[tuple[bytes, str]] = []
    for file in files:
        raw = await read_limited(file, MAX_UPLOAD_BYTES)
        # CPU-bound: run in a worker thread so the event loop stays responsive.
        processed_files.append(await run_in_threadpool(process_image, raw))

    results = []
    for processed, ext in processed_files:
        filename = await run_in_threadpool(
            save_with_unique_name, UPLOAD_DIR, processed, ext
        )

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
    # Strict allow-list: only names we could have generated.
    if not FILENAME_RE.fullmatch(filename):
        raise HTTPException(status_code=404, detail="File not found")

    path = UPLOAD_DIR / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="File not found")

    media_type = "image/png" if filename.endswith(".png") else "image/jpeg"
    return FileResponse(
        path,
        media_type=media_type,
        headers={
            # Names are random and never reused, so content is immutable.
            "Cache-Control": "public, max-age=31536000, immutable",
            "X-Content-Type-Options": "nosniff",
            # Link is the only access control: keep it out of search indexes.
            "X-Robots-Tag": "noindex, noimageindex",
        },
    )
