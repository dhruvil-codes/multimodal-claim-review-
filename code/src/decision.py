import json
import logging
from pathlib import Path
from typing import Any
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from google import genai
from google.genai import types
from google.genai.errors import APIError
from openai import OpenAI, OpenAIError

from src import config
from src.schemas import DecisionResult, VisionResult, EvidenceRequirement, UserHistoryRow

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


def get_decision_system_instruction() -> str:
    """
    Reads code/prompts/decision_system.txt.
    """
    prompt_path = config.SRC_DIR.parent / "prompts" / "decision_system.txt"
    if not prompt_path.exists():
        prompt_path = config.REPO_ROOT / "code" / "prompts" / "decision_system.txt"
        
    with open(prompt_path, "r", encoding="utf-8") as f:
        return f.read()

@retry(
    reraise=True,
    stop=stop_after_attempt(10),
    wait=wait_exponential(multiplier=2, min=4, max=60),
    retry=retry_if_exception_type((APIError, OpenAIError, Exception))
)
def _call_decision_api_with_retry(system_instruction: str, user_content: str) -> str:
    """
    Calls the selected model API with retry.
    """
    logger.info(f"Calling {config.MODEL_PROVIDER} ({config.MODEL_NAME}) API for decision")
    
    if config.MODEL_PROVIDER == "openai":
        completion = client.beta.chat.completions.parse(
            model=config.MODEL_NAME,
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_content}
            ],
            response_format=DecisionResult,
            temperature=0.0
        )
        
        # Check for refusal
        if completion.choices[0].message.refusal:
            raise ValueError(f"OpenAI Model Refused: {completion.choices[0].message.refusal}")
            
        # Log token usage
        if hasattr(completion, 'usage') and completion.usage:
            from src.usage_tracker import tracker
            tracker.add_stage_c(completion.usage.prompt_tokens, completion.usage.completion_tokens)
            
        parsed_obj = completion.choices[0].message.parsed
        if not parsed_obj:
            raise ValueError("Failed to parse structured output from OpenAI completion")
            
        return parsed_obj.model_dump_json()
        
    else:
        # Configure the call
        config_params = types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=DecisionResult,
            temperature=0.0
        )
        
        # Call Gemini model (text-only)
        response = client.models.generate_content(
            model=config.MODEL_NAME if config.MODEL_NAME != "gpt-4o-mini" else config.GEMINI_MODEL,
            contents=[user_content],
            config=config_params
        )
        
        if not response.text:
            raise ValueError("Empty response received from Gemini API in Stage C")
            
        return response.text


def process_claim_decision(
    claim_object: str,
    user_claim: str,
    vision_results: list[VisionResult],
    history_row: UserHistoryRow,
    matched_requirements: list[EvidenceRequirement]
) -> DecisionResult:
    """
    Processes the Stage C claim decision using text-only Gemini call.
    """
    system_instruction = get_decision_system_instruction()
    
    # Format requirements
    reqs_str_list = []
    for req in matched_requirements:
        reqs_str_list.append(
            f"- [{req.requirement_id}] Applies to: {req.applies_to}. Minimum evidence standard: {req.minimum_image_evidence}"
        )
    requirements_str = "\n".join(reqs_str_list) if reqs_str_list else "No specific minimum evidence requirements matched."
    
    # Format user history
    history_summary_str = (
        f"User ID: {history_row.user_id}\n"
        f"Past Claim Count: {history_row.past_claim_count}\n"
        f"Accept Rate: {history_row.accept_claim}/{history_row.past_claim_count} accepted, "
        f"{history_row.manual_review_claim} manual reviews, {history_row.rejected_claim} rejected\n"
        f"Claims in last 90 days: {history_row.last_90_days_claim_count}\n"
        f"History flags: {history_row.history_flags}\n"
        f"Summary: {history_row.history_summary}"
    )
    
    # Format vision grounding summaries (Stage A outputs)
    vision_summaries_list = []
    for vr in vision_results:
        # We model-dump to make sure it includes snapped values and complies with standard schema
        vision_summaries_list.append(vr.model_dump_json(indent=2))
    vision_summaries_str = "\n\n".join(vision_summaries_list)
    
    # Construct user prompt
    user_content = (
        f"Claim Object: {claim_object}\n\n"
        f"User Claim Transcript:\n{user_claim}\n\n"
        f"User History Summary:\n{history_summary_str}\n\n"
        f"Matched Evidence Requirements:\n{requirements_str}\n\n"
        f"Verified Image Summaries (Stage A output):\n{vision_summaries_str}\n"
    )
    
    try:
        raw_json_str = _call_decision_api_with_retry(system_instruction, user_content)
        
        # Parse and validate with Pydantic DecisionResult
        result = DecisionResult.model_validate_json(raw_json_str)
        return result
        
    except Exception as e:
        logger.error(f"Failed claim decision Stage C: {e}")
        # Build a safe fallback DecisionResult
        fallback = DecisionResult(
            claim_status="not_enough_information",
            issue_type="unknown",
            object_part="unknown",
            severity="unknown",
            supporting_image_ids=["none"],
            claim_status_justification=f"Error in decision stage processing: {str(e)}"
        )
        return fallback
