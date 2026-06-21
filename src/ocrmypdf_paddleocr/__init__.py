from __future__ import annotations

import html
import logging
from pathlib import Path
from typing import Any

from ocrmypdf import OcrEngine, hookimpl
from ocrmypdf.exceptions import ExitCodeException
from PIL import Image

log = logging.getLogger(__name__)
__version__ = "0.1.0"

_MODEL_MAP = {
    "tiny": ("PP-OCRv6_tiny_det", "PP-OCRv6_tiny_rec"),
    "small": ("PP-OCRv6_small_det", "PP-OCRv6_small_rec"),
    "medium": ("PP-OCRv6_medium_det", "PP-OCRv6_medium_rec"),
}
_MODEL = None
_MODEL_KEY = None


def _get_model(options):
    global _MODEL, _MODEL_KEY
    size = options.paddleocr_model_size
    det, rec = _MODEL_MAP[size]
    key = (
        size,
        options.paddleocr_device,
        options.paddleocr_lang,
        options.paddleocr_det_limit_side_len,
        options.paddleocr_det_limit_type,
        options.paddleocr_rec_batch_size,
        options.paddleocr_det_thresh,
        options.paddleocr_det_box_thresh,
    )
    if _MODEL is not None and _MODEL_KEY == key:
        return _MODEL
    from paddleocr import PaddleOCR

    kwargs: dict[str, Any] = {
        "lang": options.paddleocr_lang,
        "text_detection_model_name": det,
        "text_recognition_model_name": rec,
        "use_doc_orientation_classify": False,
        "use_doc_unwarping": False,
        "use_textline_orientation": False,
        "text_recognition_batch_size": options.paddleocr_rec_batch_size,
        "text_det_thresh": options.paddleocr_det_thresh,
        "text_det_box_thresh": options.paddleocr_det_box_thresh,
    }
    if options.paddleocr_det_limit_side_len:
        kwargs["text_det_limit_side_len"] = options.paddleocr_det_limit_side_len
        kwargs["text_det_limit_type"] = options.paddleocr_det_limit_type
    if options.paddleocr_device:
        kwargs["device"] = options.paddleocr_device
    log.info("Loading PaddleOCR model size=%s det=%s rec=%s", size, det, rec)
    _MODEL = PaddleOCR(**kwargs)
    _MODEL_KEY = key
    return _MODEL


def _bbox_from_poly(poly):
    xs = [float(p[0]) for p in poly]
    ys = [float(p[1]) for p in poly]
    return min(xs), min(ys), max(xs), max(ys)


def _run_ocr(image: Path, options):
    model = _get_model(options)
    res = model.predict(str(image))
    items = []
    for page in res:
        texts = page.get("rec_texts", []) or []
        scores = page.get("rec_scores", []) or []
        boxes = page.get("rec_boxes", None)
        polys = page.get("rec_polys", None)
        for i, text in enumerate(texts):
            if not str(text).strip():
                continue
            score = float(scores[i]) if i < len(scores) else 1.0
            if score < options.paddleocr_rec_score_thresh:
                continue
            if boxes is not None and len(boxes) > i:
                x0, y0, x1, y1 = [float(v) for v in boxes[i]]
            elif polys is not None and len(polys) > i:
                x0, y0, x1, y1 = _bbox_from_poly(polys[i])
            else:
                continue
            items.append({"text": str(text), "score": score, "bbox": (x0, y0, x1, y1)})
    return items


def _build_hocr(items, width: int, height: int) -> str:
    lines = [
        '<!DOCTYPE html>',
        '<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="en" lang="en">',
        '<head><meta http-equiv="Content-Type" content="text/html;charset=utf-8" /></head>',
        '<body>',
        f'<div class="ocr_page" id="page_1" title="bbox 0 0 {width} {height}">',
    ]
    for i, item in enumerate(items, start=1):
        x0, y0, x1, y1 = item["bbox"]
        text = html.escape(item["text"])
        conf = max(0, min(100, int(round(item["score"] * 100))))
        lines.append(
            f'<span class="ocr_line" id="line_{i}" title="bbox {int(x0)} {int(y0)} {int(x1)} {int(y1)}; x_wconf {conf}">{text}</span>'
        )
    lines.extend(['</div>', '</body>', '</html>'])
    return "\n".join(lines)


@hookimpl
def add_options(parser):
    group = parser.add_argument_group("PaddleOCR", "PaddleOCR PP-OCRv6 options")
    group.add_argument("--paddleocr-model-size", choices=sorted(_MODEL_MAP), default="small")
    group.add_argument("--paddleocr-device", default=None, help="Paddle device, e.g. cpu or gpu:0")
    group.add_argument("--paddleocr-lang", default="ch")
    group.add_argument("--paddleocr-det-limit-side-len", type=int, default=None)
    group.add_argument("--paddleocr-det-limit-type", choices=["min", "max"], default="max")
    group.add_argument("--paddleocr-rec-batch-size", type=int, default=16)
    group.add_argument("--paddleocr-det-thresh", type=float, default=0.3)
    group.add_argument("--paddleocr-det-box-thresh", type=float, default=0.6)
    group.add_argument("--paddleocr-rec-score-thresh", type=float, default=0.0)


@hookimpl
def check_options(options):
    if getattr(options, "pdf_renderer", "auto") == "auto":
        options.pdf_renderer = "hocr"
    if getattr(options, "pdf_renderer", None) not in ("hocr", "hocrdebug", "auto"):
        raise ExitCodeException(15, "ocrmypdf-paddleocr-v6 currently supports the hOCR renderer only")


class PaddleOcrEngine(OcrEngine):
    @staticmethod
    def version():
        return __version__

    @staticmethod
    def creator_tag(options):
        return f"PaddleOCR PP-OCRv6 Plugin {__version__}"

    def __str__(self):
        return self.creator_tag(None)

    @staticmethod
    def languages(options):
        return {"chi_sim", "eng", "ch"}

    @staticmethod
    def get_orientation(input_file, options):
        return None

    @staticmethod
    def get_deskew(input_file, options) -> float:
        return 0.0

    @staticmethod
    def generate_hocr(input_file, output_hocr, output_text, options):
        image = Path(input_file)
        with Image.open(image) as im:
            width, height = im.size
        items = _run_ocr(image, options)
        Path(output_hocr).write_text(_build_hocr(items, width, height), encoding="utf-8")
        Path(output_text).write_text("\n".join(item["text"] for item in items), encoding="utf-8")

    @staticmethod
    def generate_pdf(input_file, output_pdf, output_text, options):
        raise NotImplementedError("Use --pdf-renderer hocr with ocrmypdf-paddleocr-v6")


@hookimpl
def get_ocr_engine(options):
    engine = getattr(options, "ocr_engine", "auto")
    if engine not in ("auto", "paddleocr"):
        return None
    return PaddleOcrEngine()
