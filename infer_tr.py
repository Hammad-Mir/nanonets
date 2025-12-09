# make sure to install flash-attn and transformers
from transformers import AutoProcessor, AutoModelForImageTextToText
from PIL import Image
import pdf2image
import json
import sys
import argparse
import os
import time

def load_model():
    model = AutoModelForImageTextToText.from_pretrained(
        "nanonets/Nanonets-OCR2-3B",
        dtype="auto", 
        device_map="auto"
    )
    model.eval()
    processor = AutoProcessor.from_pretrained("nanonets/Nanonets-OCR2-3B")
    return model, processor

def infer(image, model, processor, max_new_tokens=4096):
    prompt = """Extract the text from the above document as if you were reading it naturally. Return the tables in html format. Return the equations in LaTeX representation. If there is an image in the document and image caption is not present, add a small description of the image inside the <img></img> tag; otherwise, add the image caption inside <img></img>. Watermarks should be wrapped in brackets. Ex: <watermark>OFFICIAL COPY</watermark>. Page numbers should be wrapped in brackets. Ex: <page_number>14</page_number> or <page_number>9/22</page_number>. Prefer using ☐ and ☑ for check boxes."""
    
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt},
        ]},
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], padding=True, return_tensors="pt").to(model.device)
    
    output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    generated_ids = [output_ids[len(input_ids):] for input_ids, output_ids in zip(inputs.input_ids, output_ids)]
    
    output_text = processor.batch_decode(generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True)
    return output_text[0]

def main():
    parser = argparse.ArgumentParser(description="Perform OCR on a PDF file.")
    parser.add_argument("pdf_path", help="Path to the PDF file")
    parser.add_argument("--output", default="results.json", help="Path to the output JSON file")
    args = parser.parse_args()

    if not os.path.exists(args.pdf_path):
        print(json.dumps({"error": f"File not found: {args.pdf_path}"}))
        sys.exit(1)

    try:
        images = pdf2image.convert_from_path(args.pdf_path)
    except Exception as e:
        print(json.dumps({"error": f"Failed to convert PDF: {str(e)}"}))
        sys.exit(1)

    model, processor = load_model()
    
    results = []
    for i, image in enumerate(images):
        try:
            print(f"Original image size: {image.size}")
            if max(image.size) > 1024:
                scale_factor = 1024 / max(image.size)
                new_size = (int(image.size[0] * scale_factor), int(image.size[1] * scale_factor))
                image = image.resize(new_size, Image.Resampling.LANCZOS)
                print(f"Resized image size: {image.size}")

            start_time = time.time()
            page_text = infer(image, model, processor)
            end_time = time.time()
            
            results.append({
                "page": i + 1,
                "text": page_text,
                "time_taken": end_time - start_time
            })
        except Exception as e:
            results.append({
                "page": i + 1,
                "error": str(e)
            })

    print(json.dumps(results, indent=2))

    # Append to output file
    existing_results = []
    if os.path.exists(args.output):
        try:
            with open(args.output, "r") as f:
                existing_results = json.load(f)
                if not isinstance(existing_results, list):
                    existing_results = []
        except json.JSONDecodeError:
            existing_results = []
    
    existing_results.extend(results)
    
    with open(args.output, "w") as f:
        json.dump(existing_results, f, indent=2)
    print(f"Results appended to {args.output}")

if __name__ == "__main__":
    main()
