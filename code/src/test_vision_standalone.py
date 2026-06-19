import sys
from pathlib import Path

# Add src to python path if needed
sys.path.append(str(Path(__file__).resolve().parent.parent))

import logging
from src.vision_grounding import process_image_grounding
from src.io_utils import resolve_image_path
from src import config

# Setup basic logging to stdout
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")

def main():
    # Test image path relative to dataset
    relative_path = "images/sample/case_020/img_1.jpg"
    image_path = resolve_image_path(relative_path)
    
    print(f"Resolving image path: {image_path}")
    print(f"File exists: {image_path.exists()}")
    if not image_path.exists():
        print(f"Error: {image_path} does not exist.")
        return
        
    print(f"Using model provider: {config.MODEL_PROVIDER}, model name: {config.MODEL_NAME}")
    
    # Remove cached file to force API call and observe the prompt
    import os
    from src.io_utils import compute_image_sha256
    sha = compute_image_sha256(image_path)
    model_sanitized = config.MODEL_NAME.replace("/", "_").replace(":", "_")
    cache_file = config.VISION_CACHE_DIR / model_sanitized / f"{sha}.json"
    if cache_file.exists():
        print(f"Removing cache file to force API call: {cache_file}")
        os.remove(cache_file)
        
    # Get and print the exact system instruction prompt
    from src.vision_grounding import get_vision_grounding_prompt
    prompt = get_vision_grounding_prompt("package")
    print("\n--- EXACT FINAL PROMPT STRING ---")
    print(prompt)
    print("----------------------------------\n")
    
    # Process image grounding
    # claim_object is "package", image_id is "img_1"
    result = process_image_grounding(image_path, "package", "img_1")
    
    print("\n--- RAW JSON OUTPUT FROM VISION GROUNDING ---")
    print(result.model_dump_json(indent=2))
    print("---------------------------------------------\n")
    
    # Check suspicious_text_detected
    print(f"suspicious_text_detected: {result.suspicious_text_detected}")
    print(f"detected_text: {result.detected_text}")
    print(f"claim_object_match: {result.claim_object_match}")


if __name__ == "__main__":
    main()
