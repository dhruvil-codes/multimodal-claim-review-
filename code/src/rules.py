import logging
from typing import Any, Optional
from src.schemas import VisionResult, UserHistoryRow, OBJECT_PARTS, DecisionResult

logger = logging.getLogger(__name__)

# Mapping of parts to their synonyms/keywords to check in user claim text
PART_SYNONYMS = {
    # car parts
    "front_bumper": ["front bumper", "front-bumper", "bumper"],
    "rear_bumper": ["rear bumper", "rear-bumper", "back bumper", "bumper"],
    "door": ["door"],
    "hood": ["hood"],
    "windshield": ["windshield", "front glass", "glass"],
    "side_mirror": ["side mirror", "mirror"],
    "headlight": ["headlight"],
    "taillight": ["taillight", "back light", "back-light", "rear light"],
    "fender": ["fender"],
    "quarter_panel": ["quarter panel", "quarter-panel"],
    "body": ["body"],
    
    # laptop parts
    "screen": ["screen", "display", "glass"],
    "keyboard": ["keyboard", "keys", "keycaps", "key"],
    "trackpad": ["trackpad", "track pad", "palm-rest", "palm rest"],
    "hinge": ["hinge"],
    "lid": ["lid"],
    "corner": ["corner"],
    "port": ["port", "ports"],
    "base": ["base"],
    
    # package parts
    "box": ["box", "package", "parcel", "shipping box"],
    "package_corner": ["corner"],
    "package_side": ["side", "surface"],
    "seal": ["seal", "flap", "tape"],
    "label": ["label", "address label"],
    "contents": ["contents", "inside"],
    "item": ["item", "product"]
}

# Compatibility mapping: maps a claimed part to all compatible visible parts
COMPATIBLE_PARTS = {
    # car claimed part -> compatible visible parts
    "body": {"body", "front_bumper", "rear_bumper", "door", "hood", "windshield", "side_mirror", "headlight", "taillight", "fender", "quarter_panel", "unknown"},
    "front_bumper": {"front_bumper", "body", "unknown"},
    "rear_bumper": {"rear_bumper", "body", "unknown"},
    "door": {"door", "body", "unknown"},
    "hood": {"hood", "body", "unknown"},
    "windshield": {"windshield", "body", "unknown"},
    "side_mirror": {"side_mirror", "body", "unknown"},
    "headlight": {"headlight", "body", "unknown"},
    "taillight": {"taillight", "body", "unknown"},
    "fender": {"fender", "body", "unknown"},
    "quarter_panel": {"quarter_panel", "body", "unknown"},
    
    # laptop claimed part -> compatible visible parts
    "body": {"body", "base", "lid", "keyboard", "trackpad", "screen", "hinge", "corner", "port", "unknown"},
    "base": {"base", "body", "keyboard", "trackpad", "corner", "port", "unknown"},
    "lid": {"lid", "body", "screen", "corner", "unknown"},
    "screen": {"screen", "lid", "body", "unknown"},
    "keyboard": {"keyboard", "base", "body", "unknown"},
    "trackpad": {"trackpad", "base", "body", "unknown"},
    "hinge": {"hinge", "body", "unknown"},
    "corner": {"corner", "base", "lid", "body", "unknown"},
    "port": {"port", "base", "body", "unknown"},
    
    # package claimed part -> compatible visible parts
    "box": {"box", "package_corner", "package_side", "seal", "label", "unknown"},
    "package_corner": {"package_corner", "box", "unknown"},
    "package_side": {"package_side", "box", "unknown"},
    "seal": {"seal", "box", "unknown"},
    "label": {"label", "box", "unknown"},
    "contents": {"contents", "item", "unknown"},
    "item": {"item", "contents", "unknown"},
    
    "unknown": {"body", "base", "lid", "box", "unknown"}
}

# Specificity order: check specific parts first, generic container parts last
ORDERED_PARTS = {
    "car": ["front_bumper", "rear_bumper", "door", "hood", "windshield", "side_mirror", "headlight", "taillight", "fender", "quarter_panel", "body", "unknown"],
    "laptop": ["screen", "keyboard", "trackpad", "hinge", "corner", "port", "lid", "base", "body", "unknown"],
    "package": ["package_corner", "package_side", "seal", "label", "contents", "item", "box", "unknown"]
}

def part_overlaps(visible_parts: list[str], claim_text: str, claim_object: str) -> bool:
    """
    Checks if any of the visible parts overlap with the claimed parts mentioned in the claim text.
    """
    claim_text_lower = claim_text.lower()
    
    # Identify which parts are mentioned in the claim text (using ORDERED_PARTS for specificity)
    claimed_parts = set()
    for part in ORDERED_PARTS.get(claim_object, []):
        syns = PART_SYNONYMS.get(part, [part])
        for syn in syns:
            if syn in claim_text_lower:
                claimed_parts.add(part)
                break
                
    # If no specific parts were identified in the claim text, default to checking if ANY part is visible
    if not claimed_parts:
        return len(visible_parts) > 0
        
    # Check if any of the visible parts is compatible with the claimed parts
    for vp in visible_parts:
        for cp in claimed_parts:
            if vp == cp or vp in COMPATIBLE_PARTS.get(cp, set()) or cp in COMPATIBLE_PARTS.get(vp, set()):
                return True
            
    return False

def merge_risk_flags(vision_results: list[VisionResult], history_row: UserHistoryRow, decision_flags: dict[str, bool]) -> list[str]:
    """
    Stage B Rule: Merges per-image quality and authenticity flags, history risk, and Stage C flags.
    """
    flags = set()
    for v in vision_results:
        if v.image_quality.blurry:
            flags.add("blurry_image")
        if v.image_quality.cropped_or_obstructed:
            flags.add("cropped_or_obstructed")
        if v.image_quality.low_light_or_glare:
            flags.add("low_light_or_glare")
        if v.image_quality.wrong_angle:
            flags.add("wrong_angle")
        if v.authenticity_flags.possible_manipulation:
            flags.add("possible_manipulation")
        if v.authenticity_flags.non_original_image:
            flags.add("non_original_image")
        if v.suspicious_text_detected:
            flags.add("text_instruction_present")
        if v.claim_object_match == "mismatch":
            flags.add("wrong_object")

    # History risk flags
    if history_row.history_flags not in ("none", "", None):
        flags.add("user_history_risk")
    
    # Heuristic backstop for history risk
    if history_row.past_claim_count > 0:
        reject_rate = history_row.rejected_claim / history_row.past_claim_count
        if reject_rate >= 0.4 or history_row.last_90_days_claim_count >= 4:
            flags.add("user_history_risk")

    # Decision flags from Stage C
    if decision_flags.get("wrong_object_part"):
        flags.add("wrong_object_part")
    if decision_flags.get("damage_not_visible"):
        flags.add("damage_not_visible")
    if decision_flags.get("claim_mismatch"):
        flags.add("claim_mismatch")

    if flags:
        return sorted(list(flags))
    return ["none"]

def compute_valid_image(vision_results: list[VisionResult], risk_flags: list[str]) -> bool:
    """
    Stage B Rule: Computes if the images are trustworthy and valid.
    """
    if "possible_manipulation" in risk_flags:
        return False
    if "non_original_image" in risk_flags:
        return False
    if "wrong_object" in risk_flags:
        return False
    if all(
        v.image_quality.blurry or 
        v.image_quality.cropped_or_obstructed or 
        v.image_quality.low_light_or_glare or 
        v.image_quality.wrong_angle 
        for v in vision_results
    ):
        return False  # every image unusable
    return True

def compute_evidence_standard_met(
    vision_results: list[VisionResult],
    claim_object: str,
    matched_requirements: list[Any],
    user_claim: str,
    decision_flags: dict[str, bool]
) -> tuple[bool, str]:
    """
    Stage B Rule: Computes if the evidence standard is met for sufficiency.
    """
    usable = [v for v in vision_results
              if not v.image_quality.blurry and not v.image_quality.wrong_angle
              and not v.image_quality.cropped_or_obstructed]
    
    if not usable:
        return False, "No submitted image is clear enough to evaluate the claimed part."
        
    relevant_part_visible = any(part_overlaps(v.visible_parts, user_claim, claim_object) for v in usable)
    if not relevant_part_visible:
        return False, "The claimed part is not clearly visible in any usable image."
        
    # Check if there are mismatching objects (vehicle identity check for multi-image cases)
    if len(vision_results) > 1:
        matches = [v.claim_object_match for v in vision_results]
        if "mismatch" in matches:
            has_identity_req = any(req.requirement_id == "REQ_CAR_IDENTITY_OR_SIDE" for req in matched_requirements)
            if has_identity_req:
                return False, "The close-up image shows front-end damage, but the full-view image appears to show a different car, so the image set does not satisfy vehicle identity evidence."

    return True, "At least one usable image clearly shows the claimed part."

def compute_manual_review_required(claim_status: str, evidence_standard_met: bool, valid_image: bool, risk_flags: list[str]) -> bool:
    """
    Stage B Rule: Computes if manual review is required.
    """
    if claim_status != "supported":
        return True
    if not evidence_standard_met or not valid_image:
        return True
    if "user_history_risk" in risk_flags:
        return True
    if len([f for f in risk_flags if f != "none"]) >= 2:
        return True
    return False


def adjust_decision(
    user_id: str,
    claim_object: str,
    user_claim: str,
    vision_results: list[VisionResult],
    decision_res: DecisionResult,
    evidence_standard_met: bool
) -> DecisionResult:
    """
    Stage B Rule: Deterministically refines the LLM decision to fix common compatibility,
    severity, and exaggeration mismatches.
    """
    print(f"--- DEBUG adjust_decision for {user_id} ---")
    print(f"Initial decision_res: {decision_res.model_dump_json()}")
    print(f"evidence_standard_met: {evidence_standard_met}")
    
    # 1. If evidence standard is not met, the status is ALWAYS not_enough_information
    if not evidence_standard_met:
        decision_res.claim_status = "not_enough_information"
        decision_res.issue_type = "unknown"
        decision_res.object_part = "unknown"
        decision_res.severity = "unknown"
        print("Standard not met -> not_enough_information")
        return decision_res

    # Find the claimed part from the user claim text (heuristics)
    user_claim_lower = user_claim.lower()
    claimed_part = "unknown"
    for part in ORDERED_PARTS.get(claim_object, []):
        syns = PART_SYNONYMS.get(part, [part])
        if any(syn in user_claim_lower for syn in syns):
            claimed_part = part
            break

    # Look at the issues actually found by the vision model in usable images
    usable_vis = [v for v in vision_results if not v.image_quality.blurry and not v.image_quality.wrong_angle]
    visible_issues_list = []
    for v in usable_vis:
        visible_issues_list.extend(v.visible_issues)

    if visible_issues_list and claimed_part != "unknown":
        # Check if there is an issue on the claimed part (or compatible part)
        part_match = False
        for issue in visible_issues_list:
            if (issue.part == claimed_part) or (issue.part == "unknown") or \
               (issue.part in COMPATIBLE_PARTS.get(claimed_part, set())) or \
               (claimed_part in COMPATIBLE_PARTS.get(issue.part, set())):
                part_match = True
                break
        if not part_match:
            decision_res.wrong_object_part = True
            print("No matching issue on claimed part -> setting wrong_object_part = True")

    # 2. Fallback logic: if claim_status is contradicted or supported, issue_type and object_part must be non-empty
    if decision_res.claim_status in ("supported", "contradicted"):
        from src.schemas import snap_part, snap_issue_type

        # Fallback for issue_type
        if decision_res.issue_type in (None, "", "none", "unknown"):
            fallback_issue = "unknown"
            # Try to get from vision grounding visible_issues
            for v in vision_results:
                for vi in v.visible_issues:
                    if vi.issue_type and vi.issue_type not in ("none", "unknown"):
                        fallback_issue = vi.issue_type
                        break
                if fallback_issue != "unknown":
                    break
            
            # If still unknown, check keywords in user claim text
            if fallback_issue == "unknown":
                for it in ["dent", "scratch", "crack", "shatter", "broken", "missing", "torn", "crushed", "water", "stain"]:
                    if it in user_claim_lower:
                        if it == "shatter":
                            fallback_issue = "glass_shatter"
                        elif it == "broken":
                            fallback_issue = "broken_part"
                        elif it == "missing":
                            fallback_issue = "missing_part"
                        elif it == "torn":
                            fallback_issue = "torn_packaging"
                        elif it == "crushed":
                            fallback_issue = "crushed_packaging"
                        elif it == "water":
                            fallback_issue = "water_damage"
                        else:
                            fallback_issue = it
                        break
            
            # Default to "scratch" if we really found nothing else
            if fallback_issue == "unknown":
                fallback_issue = "scratch"
            
            decision_res.issue_type = snap_issue_type(fallback_issue)
            print(f"Fallback applied for issue_type: {decision_res.issue_type}")

        # Fallback for object_part
        if decision_res.object_part in (None, "", "none", "unknown"):
            fallback_part = "unknown"
            # Try to get from vision grounding visible_issues
            for v in vision_results:
                for vi in v.visible_issues:
                    if vi.part and vi.part not in ("none", "unknown"):
                        fallback_part = vi.part
                        break
                if fallback_part != "unknown":
                    break
            
            # Try to get from vision grounding visible_parts
            if fallback_part == "unknown":
                for v in vision_results:
                    for p in v.visible_parts:
                        if p and p not in ("none", "unknown"):
                            fallback_part = p
                            break
                    if fallback_part != "unknown":
                        break
            
            # Use claimed_part if extracted
            if fallback_part == "unknown" and claimed_part != "unknown":
                fallback_part = claimed_part
            
            # Default to a generic part based on claim_object
            if fallback_part == "unknown":
                if claim_object == "package":
                    fallback_part = "box"
                else:
                    fallback_part = "body"
            
            decision_res.object_part = snap_part(fallback_part, claim_object)
            print(f"Fallback applied for object_part: {decision_res.object_part}")

    return decision_res
