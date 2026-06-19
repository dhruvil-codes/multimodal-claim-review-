import asyncio
import logging
from pathlib import Path
from typing import Any

from src import config
from src.schemas import (
    VisionResult,
    DecisionResult,
    OutputRow,
    UserHistoryRow,
    EvidenceRequirement
)
from src.io_utils import resolve_image_path
from src.history import UserHistoryLoader
from src.evidence_requirements import EvidenceRequirementsLoader
from src.vision_grounding import process_image_grounding
from src.decision import process_claim_decision
from src.rules import (
    merge_risk_flags,
    compute_valid_image,
    compute_evidence_standard_met,
    compute_manual_review_required,
    adjust_decision
)

logger = logging.getLogger(__name__)

async def async_process_image_grounding(
    image_path: Path,
    claim_object: str,
    image_id: str,
    sem: asyncio.Semaphore
) -> VisionResult:
    """
    Asynchronously processes image grounding by running the sync code in a thread pool.
    """
    async with sem:
        return await asyncio.to_thread(process_image_grounding, image_path, claim_object, image_id)

async def async_process_claim_decision(
    claim_object: str,
    user_claim: str,
    vision_results: list[VisionResult],
    history_row: UserHistoryRow,
    matched_requirements: list[EvidenceRequirement],
    sem: asyncio.Semaphore
) -> DecisionResult:
    """
    Asynchronously processes claim decision by running the sync code in a thread pool.
    """
    async with sem:
        return await asyncio.to_thread(
            process_claim_decision,
            claim_object,
            user_claim,
            vision_results,
            history_row,
            matched_requirements
        )

async def process_row_pipeline(
    row: dict[str, str],
    history_loader: UserHistoryLoader,
    requirements_loader: EvidenceRequirementsLoader,
    sem_a: asyncio.Semaphore,
    sem_c: asyncio.Semaphore
) -> OutputRow:
    """
    Executes the full pipeline (A -> C -> B -> D) for a single row.
    """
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
        
        # 2. Get user history and matching requirements
        history_row = history_loader.get_user_history(user_id)
        has_multiple_images = len(image_paths) > 1
        matched_requirements = requirements_loader.get_requirements_for_claim(
            claim_object, user_claim, has_multiple_images
        )
        
        # 3. Stage A: Run vision grounding on all images concurrently
        vision_tasks = []
        for img_path in image_paths:
            image_id = img_path.stem
            task = async_process_image_grounding(img_path, claim_object, image_id, sem_a)
            vision_tasks.append(task)
            
        vision_results = await asyncio.gather(*vision_tasks) if vision_tasks else []
        
        # 4. Stage C: Run decision call
        decision_res = await async_process_claim_decision(
            claim_object,
            user_claim,
            vision_results,
            history_row,
            matched_requirements,
            sem_c
        )
        
        # 5. Stage B: Deterministic rules (merging Stage A and Stage C outputs)
        decision_flags = {
            "wrong_object_part": decision_res.wrong_object_part,
            "damage_not_visible": decision_res.damage_not_visible,
            "claim_mismatch": decision_res.claim_mismatch
        }
        
        risk_flags_list = merge_risk_flags(vision_results, history_row, decision_flags)
        valid_image = compute_valid_image(vision_results, risk_flags_list)
        evidence_standard_met, evidence_standard_met_reason = compute_evidence_standard_met(
            vision_results,
            claim_object,
            matched_requirements,
            user_claim,
            decision_flags
        )
        
        # Adjust/align decision outputs deterministically
        decision_res = adjust_decision(
            user_id,
            claim_object,
            user_claim,
            vision_results,
            decision_res,
            evidence_standard_met
        )
        
        manual_review_req = compute_manual_review_required(
            decision_res.claim_status,
            evidence_standard_met,
            valid_image,
            risk_flags_list
        )
        
        # Update risk flags with manual review status
        if manual_review_req and "manual_review_required" not in risk_flags_list:
            if "none" in risk_flags_list:
                risk_flags_list.remove("none")
            risk_flags_list.append("manual_review_required")
            risk_flags_list.sort()
            
        # Format risk flags back to string
        risk_flags_str = ";".join(risk_flags_list) if risk_flags_list else "none"
        
        # Format supporting image ids
        clean_sids = [sid for sid in decision_res.supporting_image_ids if sid != "none"]
        supporting_image_ids_str = ";".join(clean_sids) if clean_sids else "none"
        
        # 6. Stage D: Pydantic Validation & Snap (OutputRow construction)
        out_row = OutputRow(
            user_id=user_id,
            image_paths=image_paths_str,
            user_claim=user_claim,
            claim_object=claim_object,
            evidence_standard_met=evidence_standard_met,
            evidence_standard_met_reason=evidence_standard_met_reason,
            risk_flags=risk_flags_str,
            issue_type=decision_res.issue_type,
            object_part=decision_res.object_part,
            claim_status=decision_res.claim_status,
            claim_status_justification=decision_res.claim_status_justification,
            supporting_image_ids=supporting_image_ids_str,
            valid_image=valid_image,
            severity=decision_res.severity
        )
        return out_row

    except Exception as e:
        logger.error(f"Failed pipeline for user {user_id}: {e}", exc_info=True)
        # Safe fallback row on unexpected exception
        return OutputRow(
            user_id=user_id,
            image_paths=image_paths_str,
            user_claim=user_claim,
            claim_object=claim_object,
            evidence_standard_met=False,
            evidence_standard_met_reason=f"Pipeline processing failed: {str(e)}",
            risk_flags="manual_review_required",
            issue_type="unknown",
            object_part="unknown",
            claim_status="not_enough_information",
            claim_status_justification=f"Orchestration error: {str(e)}",
            supporting_image_ids="none",
            valid_image=False,
            severity="unknown"
        )

async def run_pipeline(
    rows: list[dict[str, str]],
    history_loader: UserHistoryLoader,
    requirements_loader: EvidenceRequirementsLoader,
    concurrency_limit: int = config.CONCURRENCY_SEMAPHORE_LIMIT
) -> list[OutputRow]:
    """
    Runs the pipeline for a list of rows concurrently.
    """
    sem_a = asyncio.Semaphore(concurrency_limit)
    sem_c = asyncio.Semaphore(concurrency_limit)
    
    tasks = []
    for row in rows:
        tasks.append(
            process_row_pipeline(row, history_loader, requirements_loader, sem_a, sem_c)
        )
        
    results = await asyncio.gather(*tasks)
    return results
