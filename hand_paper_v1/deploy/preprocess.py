"""Input loading and validation for user documents.

Accepted: PNG, JPEG, TIFF (first frame unless a page is chosen) and PDF (rendered with pypdfium2 directly at the
working resolution). Every model was trained on 150-dpi images (300-dpi scans halved, PIL bilinear, as the dataset
formatters do), so images are rescaled from their scan resolution to 150 dpi with the same filter.
"""
import io
import os

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from hand_paper_v1.deploy.registry import WORKING_DPI

Image.MAX_IMAGE_PIXELS = 120_000_000        # decompression-bomb guard (PIL raises above 2x this)
MAX_FILE_BYTES = 40 * 2 ** 20
MAX_SIDE = {"line": 4000, "paragraph": 4000, "single_page": 4000, "double_page": 6000, "triple_page": 8000}
MIN_SIDE = 16
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
PDF_EXT = {".pdf"}


class InputError(ValueError):
    pass


def _check_size(path):
    n = os.path.getsize(path)
    if n > MAX_FILE_BYTES:
        raise InputError(f"file is {n / 2 ** 20:.1f} MB; the limit is {MAX_FILE_BYTES // 2 ** 20} MB")


def page_count(path):
    """Number of pages (PDF) or frames (TIFF); 1 for other images."""
    ext = os.path.splitext(path)[1].lower()
    if ext in PDF_EXT:
        pdf = _open_pdf(path)
        return len(pdf)
    try:
        with Image.open(path) as im:
            return getattr(im, "n_frames", 1)
    except (UnidentifiedImageError, OSError) as e:
        raise InputError(f"not a readable image: {e}") from e


def _open_pdf(path):
    try:
        import pypdfium2 as pdfium
    except ImportError as e:
        raise InputError("PDF input needs the pypdfium2 package") from e
    try:
        return pdfium.PdfDocument(path)
    except Exception as e:
        raise InputError(f"not a readable PDF: {e}") from e


def load(path, page=0, dpi=None):
    """File -> (RGB uint8 array at the working resolution, info dict). `dpi`: scan resolution of an image file;
    None = the file's own dpi tag if present, else the working resolution (no rescaling). PDFs are rendered at 150 dpi."""
    if not path or not os.path.exists(path):
        raise InputError("no file")
    _check_size(path)
    ext = os.path.splitext(path)[1].lower()
    info = {"file": os.path.basename(path), "page": page}
    if ext in PDF_EXT:
        pdf = _open_pdf(path)
        if not 0 <= page < len(pdf):
            raise InputError(f"page {page + 1} does not exist (the PDF has {len(pdf)} pages)")
        im = pdf[page].render(scale=WORKING_DPI / 72).to_pil().convert("RGB")
        info.update(source="pdf", source_dpi=WORKING_DPI, scale=1.0)
        return validate(np.asarray(im)), info
    if ext not in IMAGE_EXT:
        raise InputError(f"unsupported file type {ext or '(none)'}; use PNG, JPEG, TIFF or PDF")
    try:
        im = Image.open(path)
        if getattr(im, "n_frames", 1) > 1:
            if not 0 <= page < im.n_frames:
                raise InputError(f"page {page + 1} does not exist (the file has {im.n_frames} frames)")
            im.seek(page)
        im = ImageOps.exif_transpose(im)
        tag = im.info.get("dpi")
        im = im.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as e:
        raise InputError(f"not a readable image: {e}") from e
    src = dpi or (round(float(tag[0])) if tag and 50 <= float(tag[0]) <= 1200 else None) or WORKING_DPI
    im, s = rescale(im, src)
    info.update(source="image", source_dpi=src, scale=s)
    return validate(np.asarray(im)), info


def rescale(im, source_dpi):
    s = WORKING_DPI / float(source_dpi)
    if abs(s - 1) < 1e-3:
        return im, 1.0
    W, H = im.size
    return im.resize((max(1, int(W * s)), max(1, int(H * s))), Image.BILINEAR), s


def from_array(arr, dpi=None):
    """In-memory image (numpy / PIL) -> working-resolution RGB array."""
    im = arr if isinstance(arr, Image.Image) else Image.fromarray(np.asarray(arr))
    im = im.convert("RGB")
    s = 1.0
    if dpi:
        im, s = rescale(im, dpi)
    return validate(np.asarray(im)), {"source": "array", "source_dpi": dpi or WORKING_DPI, "scale": s}


def validate(rgb, level=None):
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise InputError("expected a colour or greyscale image")
    H, W = rgb.shape[:2]
    if min(H, W) < MIN_SIDE:
        raise InputError(f"image is too small ({W} x {H} px at 150 dpi)")
    if level is not None and max(H, W) > MAX_SIDE[level]:
        raise InputError(f"image is {W} x {H} px at 150 dpi, larger than the {MAX_SIDE[level]} px limit for this level; "
                         "check the scan resolution (dpi) setting")
    return np.ascontiguousarray(rgb)


def to_png_bytes(rgb):
    b = io.BytesIO()
    Image.fromarray(rgb).save(b, format="PNG")
    return b.getvalue()
