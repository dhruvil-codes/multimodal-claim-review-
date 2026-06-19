import logging
from typing import Any, Optional
from pydantic import BaseModel, Field, field_validator, model_validator

logger = logging.getLogger(__name__)

# Predefined sets of allowed values
ISSUE_TYPES = {
    "dent", "scratch", "crack", "glass_shatter", "broken_part", "missing_part",
    "torn_packaging", "crushed_packaging", "water_damage", "stain", "none", "unknown"
}

OBJECT_PARTS = {
    "car": {
        "front_bumper", "rear_bumper", "door", "hood", "windshield", "side_mirror",
        "headlight", "taillight", "fender", "quarter_panel", "body", "unknown"
    },
    "laptop": {
        "screen", "keyboard", "trackpad", "hinge", "lid", "corner", "port", "base", "body", "unknown"
    },
    "package": {
        "box", "package_corner", "package_side", "seal", "label", "contents", "item", "unknown"
    },
}

ALL_PARTS = OBJECT_PARTS["car"] | OBJECT_PARTS["laptop"] | OBJECT_PARTS["package"]

RISK_FLAGS = {
    "none", "blurry_image", "cropped_or_obstructed", "low_light_or_glare", "wrong_angle",
    "wrong_object", "wrong_object_part", "damage_not_visible", "claim_mismatch",
    "possible_manipulation", "non_original_image", "text_instruction_present",
    "user_history_risk", "manual_review_required"
}

CLAIM_STATUS = {"supported", "contradicted", "not_enough_information"}
SEVERITY = {"none", "low", "medium", "high", "unknown"}

# Helper functions for snapping
def snap_issue_type(v: Any) -> str:
    if not isinstance(v, str):
        return "unknown"
    v_clean = v.strip().lower()
    if v_clean in ISSUE_TYPES:
        return v_clean
    logger.warning(f"Invalid issue_type '{v}' snapped to 'unknown'")
    return "unknown"

def snap_part(v: Any, object_type: Optional[str] = None) -> str:
    if not isinstance(v, str):
        return "unknown"
    v_clean = v.strip().lower()
    if object_type in OBJECT_PARTS:
        if v_clean in OBJECT_PARTS[object_type]:
            return v_clean
    else:
        if v_clean in ALL_PARTS:
            return v_clean
    logger.warning(f"Invalid part '{v}' for object '{object_type}' snapped to 'unknown'")
    return "unknown"

def snap_claim_status(v: Any) -> str:
    if not isinstance(v, str):
        return "not_enough_information"
    v_clean = v.strip().lower()
    if v_clean in CLAIM_STATUS:
        return v_clean
    logger.warning(f"Invalid claim_status '{v}' snapped to 'not_enough_information'")
    return "not_enough_information"

def snap_severity(v: Any) -> str:
    if not isinstance(v, str):
        return "unknown"
    v_clean = v.strip().lower()
    if v_clean in SEVERITY:
        return v_clean
    logger.warning(f"Invalid severity '{v}' snapped to 'unknown'")
    return "unknown"

# Stage A Pydantic Models
class ImageQuality(BaseModel):
    blurry: bool = False
    low_light_or_glare: bool = False
    cropped_or_obstructed: bool = False
    wrong_angle: bool = False

class AuthenticityFlags(BaseModel):
    possible_manipulation: bool = False
    possible_manipulation_reason: Optional[str] = None
    non_original_image: bool = False
    non_original_image_reason: Optional[str] = None

class VisibleIssue(BaseModel):
    issue_type: str = "unknown"
    part: str = "unknown"
    description: str = ""

    @model_validator(mode="before")
    @classmethod
    def snap_fields(cls, values: Any) -> Any:
        if isinstance(values, dict):
            if "issue_type" in values:
                values["issue_type"] = snap_issue_type(values["issue_type"])
            if "part" in values:
                values["part"] = snap_part(values["part"])
        return values

class VisionResult(BaseModel):
    image_id: str
    claim_object_match: str = "unclear"  # "match" | "mismatch" | "unclear"
    visible_parts: list[str] = Field(default_factory=list)
    visible_issues: list[VisibleIssue] = Field(default_factory=list)
    no_issue_visible: bool = False
    image_quality: ImageQuality = Field(default_factory=ImageQuality)
    authenticity_flags: AuthenticityFlags = Field(default_factory=AuthenticityFlags)
    suspicious_text_detected: bool = False
    detected_text: Optional[str] = None
    short_description: str = ""
    confidence: float = 0.0

    @field_validator("claim_object_match", mode="before")
    @classmethod
    def snap_claim_object_match(cls, v: Any) -> str:
        if v in ("match", "mismatch", "unclear"):
            return v
        return "unclear"

    @model_validator(mode="after")
    def snap_visible_parts(self) -> "VisionResult":
        snapped_parts = []
        for p in self.visible_parts:
            snapped = snap_part(p)
            snapped_parts.append(snapped)
        self.visible_parts = snapped_parts
        return self

# Stage C Pydantic Model
class DecisionResult(BaseModel):
    claim_status: str = "not_enough_information"
    issue_type: str = "unknown"
    object_part: str = "unknown"
    severity: str = "unknown"
    supporting_image_ids: list[str] = Field(default_factory=list)
    claim_status_justification: str = ""
    wrong_object_part: bool = False
    damage_not_visible: bool = False
    claim_mismatch: bool = False

    @model_validator(mode="before")
    @classmethod
    def snap_decision_fields(cls, values: Any) -> Any:
        if isinstance(values, dict):
            if "claim_status" in values:
                values["claim_status"] = snap_claim_status(values["claim_status"])
            if "issue_type" in values:
                values["issue_type"] = snap_issue_type(values["issue_type"])
            if "object_part" in values:
                values["object_part"] = snap_part(values["object_part"])
            if "severity" in values:
                values["severity"] = snap_severity(values["severity"])
        return values

# Final Output CSV Row Model
class OutputRow(BaseModel):
    user_id: str
    image_paths: str
    user_claim: str
    claim_object: str
    evidence_standard_met: bool
    evidence_standard_met_reason: str
    risk_flags: str
    issue_type: str
    object_part: str
    claim_status: str
    claim_status_justification: str
    supporting_image_ids: str
    valid_image: bool
    severity: str

    @model_validator(mode="before")
    @classmethod
    def format_risk_flags_and_supporting_images(cls, values: Any) -> Any:
        if isinstance(values, dict):
            # Context snapped first
            claim_obj = values.get("claim_object")
            if "issue_type" in values:
                values["issue_type"] = snap_issue_type(values["issue_type"])
            if "object_part" in values:
                values["object_part"] = snap_part(values["object_part"], claim_obj)
            if "claim_status" in values:
                values["claim_status"] = snap_claim_status(values["claim_status"])
            if "severity" in values:
                values["severity"] = snap_severity(values["severity"])
            
            # Format and snap risk_flags
            if "risk_flags" in values:
                rf = values["risk_flags"]
                if isinstance(rf, list):
                    rf = ";".join(rf)
                if not rf or rf.strip() == "":
                    rf = "none"
                # Snap risk flags to valid list
                flags = []
                for part in rf.split(";"):
                    part_clean = part.strip().lower()
                    if part_clean in RISK_FLAGS:
                        flags.append(part_clean)
                    else:
                        logger.warning(f"Invalid risk flag '{part}' ignored or snapped")
                values["risk_flags"] = ";".join(flags) if flags else "none"

            # Format supporting_image_ids
            if "supporting_image_ids" in values:
                sids = values["supporting_image_ids"]
                if isinstance(sids, list):
                    sids = ";".join(sids)
                if not sids or sids.strip() == "":
                    sids = "none"
                values["supporting_image_ids"] = sids
        return values


class UserHistoryRow(BaseModel):
    user_id: str
    past_claim_count: int = 0
    accept_claim: int = 0
    manual_review_claim: int = 0
    rejected_claim: int = 0
    last_90_days_claim_count: int = 0
    history_flags: str = "none"
    history_summary: str = ""


class EvidenceRequirement(BaseModel):
    requirement_id: str
    claim_object: str
    applies_to: str
    minimum_image_evidence: str


class StrategyBResult(BaseModel):
    evidence_standard_met: bool
    evidence_standard_met_reason: str
    risk_flags: list[str] = Field(default_factory=list)
    issue_type: str = "unknown"
    object_part: str = "unknown"
    claim_status: str = "not_enough_information"
    claim_status_justification: str = ""
    supporting_image_ids: list[str] = Field(default_factory=list)
    valid_image: bool
    severity: str = "unknown"

    @model_validator(mode="before")
    @classmethod
    def snap_strategy_b_fields(cls, values: Any) -> Any:
        if isinstance(values, dict):
            if "claim_status" in values:
                values["claim_status"] = snap_claim_status(values["claim_status"])
            if "issue_type" in values:
                values["issue_type"] = snap_issue_type(values["issue_type"])
            if "object_part" in values:
                values["object_part"] = snap_part(values["object_part"])
            if "severity" in values:
                values["severity"] = snap_severity(values["severity"])
        return values


