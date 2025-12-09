# Nanonets OCR Inference

This project provides a Python script `infer_tr.py` for performing OCR on PDF documents using the Nanonets OCR2 model (`nanonets/Nanonets-OCR2-3B`). It supports both CPU and GPU execution, automatic image resizing, and JSON output.

## Features

- **OCR Inference**: Extracts text, tables (HTML), and equations (LaTeX) from PDF documents.
- **CPU & GPU Support**: Automatically detects and uses GPU if available; falls back to CPU otherwise.
- **Image Resizing**: Automatically resizes images to a maximum dimension of 1024 pixels to ensure efficient processing.
- **Timing**: Reports the time taken to process each page.
- **JSON Output**: Can append results to a JSON file for batch processing.

## Installation

1.  **Install `uv`** (recommended for dependency management):
    ```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    ```

2.  **Install Dependencies**:
    ```bash
    uv pip install -r requirements.txt
    ```
    *Note: If you are not using `uv`, you can install dependencies using standard `pip`: `pip install -r requirements.txt`.*

## Usage

### Basic Usage

Run the script with the path to your PDF file:

```bash
uv run infer_tr.py "path/to/document.pdf"
```

### Saving Results to JSON

Use the `--output` argument to save the results to a JSON file. If the file exists, new results will be appended.

```bash
uv run infer_tr.py "path/to/document.pdf" --output results.json
```

### GPU Support

The script is configured to use the GPU if `accelerate` and `bitsandbytes` are installed and a CUDA-capable GPU is available. It uses the default attention implementation, which is compatible with most setups.

If you encounter issues or want to force CPU usage, you can modify `infer_tr.py` to remove `device_map="auto"`.

## Output Format

The output is a JSON list containing objects for each processed page:

```json
[
  {
    "page": 1,
    "text": "Extracted text content...",
    "time_taken": 37.5
  }
]
```
