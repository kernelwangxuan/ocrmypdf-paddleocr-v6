# OCRmyPDF PaddleOCR PP-OCRv6 Plugin

Experimental OCRmyPDF plugin that uses PaddleOCR PP-OCRv6 as the OCR engine.

This project is intended for NVIDIA GPU deployments first. It can run on CPU, but full-book OCR may be slow depending on model size.

## Status

Prototype. The plugin currently implements hOCR generation from PaddleOCR detection/recognition results. It is designed to be used with OCRmyPDF's hOCR renderer.

## Install

```bash
python -m pip install -e .
```

For GPU deployments, install the appropriate PaddlePaddle GPU wheel before installing this package. See PaddlePaddle installation documentation for CUDA-specific wheels.

## Usage

```bash
ocrmypdf \
  --plugin ocrmypdf_paddleocr \
  --pdf-renderer hocr \
  --paddleocr-model-size small \
  --paddleocr-device gpu:0 \
  input.pdf output.pdf
```

Available model sizes:

```text
tiny
small
medium
```

These map to:

```text
PP-OCRv6_tiny_det / PP-OCRv6_tiny_rec
PP-OCRv6_small_det / PP-OCRv6_small_rec
PP-OCRv6_medium_det / PP-OCRv6_medium_rec
```

Useful options:

```text
--paddleocr-model-size {tiny,small,medium}
--paddleocr-device cpu|gpu:0
--paddleocr-lang ch
--paddleocr-det-limit-side-len 1600
--paddleocr-det-limit-type max
--paddleocr-rec-batch-size 16
--paddleocr-det-thresh 0.3
--paddleocr-det-box-thresh 0.6
```

## Notes

- This plugin does not use OCRmyPDF's Tesseract engine for recognition.
- Orientation and deskew hooks return conservative defaults for now.
- For best performance, run with a warmed model process and a GPU backend.
- If you only need layout detection, use PaddleOCR LayoutDetection separately; this plugin is for OCR text layer generation.

## Development References

- OCRmyPDF plugin docs: https://ocrmypdf.readthedocs.io/en/latest/plugins.html
- OCRmyPDF EasyOCR plugin as conceptual reference: https://github.com/ocrmypdf/OCRmyPDF-EasyOCR
