import asyncio
import logging
from pathlib import Path
from typing import Any
from openai import OpenAI, OpenAIError
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from src import config
from src.schemas import StrategyBResult, OBJECT_PARTS, UserHistoryRow, EvidenceRequirement, OutputRow
from src.io_utils import resolve_image_path
from src.vision_grounding import encode_image_to_base64

logger = logging.getLogger(__name__)

# Initialize client
client = None
if config.MODEL_PROVIDER == "openai":
    if config.OPENAI_API_KEY:
        client = OpenAI(api_key=config.OPENAI_API_KEY)
    else:
        client = OpenAI()
else:
    # Default/fallback to OpenAI
    if config.OPENAI_API_KEY:
        client = OpenAI(api_key=config.OPENAI_API_KEY)
    else:
        client = OpenAI()

def get_strategy_b_system_prompt(claim_object: str) -> str:
    """Reads and formats prompts/strategy_b_system.txt."""
    prompt_path = config.SRC_DIR.parent / "prompts" / "strategy_b_system.txt"
    if not prompt_path.exists():
        prompt_path = config.REPO_ROOT / "code" / "prompts" / "strategy_b_system.txt"
        
    with open(prompt_path, "r", encoding="utf-8") as f:
        template = f.read()
        
    parts = OBJECT_PARTS.get(claim_object, set())
    part_list_for_object = ", ".join(sorted(parts))
    
    system_instruction = template.replace("{claim_object}", claim_object).replace("{part_list_for_object}", part_list_for_object)
    return system_instruction

@retry(
    reraise=True,
    stop=stop_after_attempt(10),
    wait=wait_exponential(multiplier=2, min=4, max=60),
    retry=retry_if_exception_type((OpenAIError, Exception))
)
def _call_strategy_b_api_with_retry(system_instruction: str, user_content_parts: list) -> str:
    """Calls OpenAI API with retry for Strategy B."""
    logger.info(f"Calling OpenAI ({config.MODEL_NAME}) API for Strategy B")
    
    completion = client.beta.chat.completions.parse(
        model=config.MODEL_NAME,
        messages=[
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_content_parts}
        ],
        response_format=StrategyBResult,
        temperature=0.0
    )
    
    if completion.choices[0].message.refusal:
        raise ValueError(f"OpenAI Model Refused: {completion.choices[0].message.refusal}")
        
    if hasattr(completion, 'usage') and completion.usage:
        from src.usage_tracker import tracker
        tracker.add_strategy_b(completion.usage.prompt_tokens, completion.usage.completion_tokens)
        
    parsed_obj = completion.choices[0].message.parsed
    if not parsed_obj:
        raise ValueError("Failed to parse structured output from Strategy B completion")
        
    return parsed_obj.model_dump_json()

async def async_process_strategy_b_row(
    row: dict[str, str],
    history_loader: Any,
    requirements_loader: Any,
    sem: asyncio.Semaphore
) -> OutputRow:
    """Processes a single row for Strategy B asynchronously."""
    async with sem:
        return await asyncio.to_thread(
            process_strategy_b_row,
            row,
            history_loader,
            requirements_loader
        )

def process_strategy_b_row(
    row: dict[str, str],
    history_loader: Any,
    requirements_loader: Any
) -> OutputRow:
    """Synchronous implementation of Strategy B processing."""
    user_id = row.get("user_id", "unknown").strip()
    image_paths_str = row.get("image_paths", "").strip()
    user_claim = row.get("user_claim", "").strip()
    claim_object = row.get("claim_object", "").strip()
    
    try:
        # 1. Resolve image paths
        image_paths = []
        if image_paths_str:
            for p in image_paths_str.split(";"):
                if p.strip():
                    image_paths.append(resolve_image_path(p.strip()))
                    
        # 2. Get history and requirements
        history_row = history_loader.get_user_history(user_id)
        has_multiple_images = len(image_paths) > 1
        matched_requirements = requirements_loader.get_requirements_for_claim(
            claim_object, user_claim, has_multiple_images
        )
        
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
        
        # Construct system instruction
        system_instruction = get_strategy_b_system_prompt(claim_object)
        
        # Construct user content text part
        text_content = (
            f"Claim Object: {claim_object}\n\n"
            f"User Claim Transcript:\n{user_claim}\n\n"
            f"User History Summary:\n{history_summary_str}\n\n"
            f"Matched Evidence Requirements:\n{requirements_str}\n\n"
            f"Please evaluate this claim based on the images provided below and output the results."
        )
        
        # Construct list of content parts for multimodal API call
        user_content_parts = [{"type": "text", "text": text_content}]
        
        for img_path in image_paths:
            if img_path.exists():
                base64_image = encode_image_to_base64(img_path)
                image_id = img_path.stem
                user_content_parts.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{base64_image}",
                        "detail": "high"
                    }
                })
                
        # Call API
        raw_json_str = _call_strategy_b_api_with_retry(system_instruction, user_content_parts)
        
        # Parse Pydantic
        res = StrategyBResult.model_validate_json(raw_json_str)
        
        # Format list outputs back to semicolon-separated strings for OutputRow compatibility
        risk_flags_str = ";".join(res.risk_flags) if res.risk_flags else "none"
        supporting_image_ids_str = ";".join(res.supporting_image_ids) if res.supporting_image_ids else "none"
        
        out_row = OutputRow(
            user_id=user_id,
            image_paths=image_paths_str,
            user_claim=user_claim,
            claim_object=claim_object,
            evidence_standard_met=res.evidence_standard_met,
            evidence_standard_met_reason=res.evidence_standard_met_reason,
            risk_flags=risk_flags_str,
            issue_type=res.issue_type,
            object_part=res.object_part,
            claim_status=res.claim_status,
            claim_status_justification=res.claim_status_justification,
            supporting_image_ids=supporting_image_ids_str,
            valid_image=res.valid_image,
            severity=res.severity
        )
        return out_row
        
    except Exception as e:
        logger.error(f"Failed Strategy B pipeline for user {user_id}: {e}", exc_info=True)
        return OutputRow(
            user_id=user_id,
            image_paths=image_paths_str,
            user_claim=user_claim,
            claim_object=claim_object,
            evidence_standard_met=False,
            evidence_standard_met_reason=f"Strategy B failed: {str(e)}",
            risk_flags="manual_review_required",
            issue_type="unknown",
            object_part="unknown",
            claim_status="not_enough_information",
            claim_status_justification=f"Strategy B error: {str(e)}",
            supporting_image_ids="none",
            valid_image=False,
            severity="unknown"
        )

async def run_strategy_b_pipeline(
    rows: list[dict[str, str]],
    history_loader: Any,
    requirements_loader: Any,
    concurrency_limit: int = config.CONCURRENCY_SEMAPHORE_LIMIT
) -> list[OutputRow]:
    """Runs Strategy B pipeline concurrently for a list of rows."""
    sem = asyncio.Semaphore(concurrency_limit)
    tasks = []
    for row in rows:
        tasks.append(
            async_process_strategy_b_row(row, history_loader, requirements_loader, sem)
        )
    return await asyncio.gather(*tasks)
