import base64
import json
import logging
from pathlib import Path
from PIL import Image
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from google import genai
from google.genai import types
from google.genai.errors import APIError
from openai import OpenAI, OpenAIError

from src import config
from src.schemas import VisionResult, OBJECT_PARTS
from src.io_utils import compute_image_sha256

logger = logging.getLogger(__name__)

# Initialize client
client = None
if config.MODEL_PROVIDER == "openai":
    if config.OPENAI_API_KEY:
        client = OpenAI(api_key=config.OPENAI_API_KEY)
    else:
        client = OpenAI()
elif config.MODEL_PROVIDER == "google":
    if config.GEMINI_API_KEY:
        client = genai.Client(api_key=config.GEMINI_API_KEY)
    else:
        client = genai.Client()


def get_vision_grounding_prompt(claim_object: str) -> str:
    """
    Reads code/prompts/vision_grounding_system.txt and formats it with claim_object
    and allowed parts.
    """
    prompt_path = config.SRC_DIR.parent / "prompts" / "vision_grounding_system.txt"
    if not prompt_path.exists():
        # Fallback to REPO_ROOT / code / prompts
        prompt_path = config.REPO_ROOT / "code" / "prompts" / "vision_grounding_system.txt"
        
    with open(prompt_path, "r", encoding="utf-8") as f:
        template = f.read()
    
    # Get the part list for this object type
    parts = OBJECT_PARTS.get(claim_object, set())
    part_list_for_object = ", ".join(sorted(parts))
    
    # Use replace to avoid curly brace formatting issues in JSON template
    system_instruction = template.replace("{claim_object}", claim_object).replace("{part_list_for_object}", part_list_for_object)
    return system_instruction

def encode_image_to_base64(image_path: Path) -> str:
    """Encodes a local image file to base64 string, converting to JPEG format in memory."""
    from io import BytesIO
    from PIL import Image
    try:
        with Image.open(image_path) as img:
            if img.mode != "RGB":
                img = img.convert("RGB")
            buffered = BytesIO()
            img.save(buffered, format="JPEG")
            return base64.b64encode(buffered.getvalue()).decode("utf-8")
    except Exception as e:
        logger.error(f"Failed to convert image {image_path} to JPEG: {e}. Falling back to raw bytes.")
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode("utf-8")

@retry(
    reraise=True,
    stop=stop_after_attempt(10),
    wait=wait_exponential(multiplier=2, min=4, max=60),
    retry=retry_if_exception_type((APIError, OpenAIError, Exception))
)
def _call_vision_api_with_retry(image_path: Path, system_instruction: str, image_id: str) -> str:
    """
    Calls the selected model provider API to analyze the image, with retry.
    """
    logger.info(f"Calling {config.MODEL_PROVIDER} ({config.MODEL_NAME}) API for image {image_id}")
    
    if config.MODEL_PROVIDER == "openai":
        base64_image = encode_image_to_base64(image_path)
        user_prompt = f"Please analyze image_id: {image_id}"
        
        # Call OpenAI Beta completions parse for structured outputs
        completion = client.beta.chat.completions.parse(
            model=config.MODEL_NAME,
            messages=[
                {"role": "system", "content": system_instruction},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_image}",
                                "detail": "high"
                            }
                        }
                    ]
                }
            ],
            response_format=VisionResult,
            temperature=0.0
        )
        
        # Check for refusal
        if completion.choices[0].message.refusal:
            raise ValueError(f"OpenAI Model Refused: {completion.choices[0].message.refusal}")
            
        # Log token usage
        if hasattr(completion, 'usage') and completion.usage:
            from src.usage_tracker import tracker
            tracker.add_stage_a(completion.usage.prompt_tokens, completion.usage.completion_tokens)
            
        parsed_obj = completion.choices[0].message.parsed
        if not parsed_obj:
            raise ValueError("Failed to parse structured output from OpenAI completion")
            
        return parsed_obj.model_dump_json()
        
    else:
        # Gemini flow
        img = Image.open(image_path)
        user_prompt = f"Please analyze image_id: {image_id}"
        
        config_params = types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=VisionResult,
            temperature=0.0
        )
        
        response = client.models.generate_content(
            model=config.MODEL_NAME if config.MODEL_NAME != "gpt-4o-mini" else config.GEMINI_MODEL,
            contents=[img, user_prompt],
            config=config_params
        )
        
        if not response.text:
            raise ValueError("Empty response received from Gemini API")
            
        return response.text

def process_image_grounding(image_path: Path, claim_object: str, image_id: str) -> VisionResult:
    """
    Processes a single image:
    1. Hashes the image.
    2. Checks the cache (keyed by model).
    3. If cached, returns the cached VisionResult.
    4. If not cached, calls model API, validates, caches, and returns.
    """
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found at path: {image_path}")
        
    # Calculate sha256 hash of image bytes
    sha256_hash = compute_image_sha256(image_path)
    model_sanitized = config.MODEL_NAME.replace("/", "_").replace(":", "_")
    cache_file = config.VISION_CACHE_DIR / model_sanitized / f"{sha256_hash}.json"
    
    # Check cache
    if cache_file.exists():
        logger.info(f"Cache hit for image {image_id} (hash: {sha256_hash}, model: {config.MODEL_NAME})")
        from src.usage_tracker import tracker
        tracker.add_cached_hit()
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                cached_data = f.read()
            return VisionResult.model_validate_json(cached_data)
        except Exception as e:
            logger.warning(f"Failed to read/validate cache for {image_id}: {e}. Re-calling API...")
            
    # If not in cache, call API
    system_instruction = get_vision_grounding_prompt(claim_object)
    
    try:
        raw_json_str = _call_vision_api_with_retry(image_path, system_instruction, image_id)
        
        # Parse and validate with Pydantic VisionResult
        # The validators in VisionResult will snap invalid issue_type and part values to "unknown"
        # and log warnings, fulfilling the "deterministic where possible" requirement.
        result = VisionResult.model_validate_json(raw_json_str)
        
        # Ensure image_id matches the requested one
        result.image_id = image_id
        
        # Save to cache
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_file, "w", encoding="utf-8") as f:
            f.write(result.model_dump_json(indent=2))
            
        return result
        
    except Exception as e:
        logger.error(f"Failed vision grounding for image {image_id}: {e}")
        # Build a safe fallback VisionResult
        fallback = VisionResult(
            image_id=image_id,
            claim_object_match="unclear",
            no_issue_visible=True,
            confidence=0.0,
            short_description=f"Error processing image: {str(e)}"
        )
        return fallback

