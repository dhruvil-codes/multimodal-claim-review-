import logging
from pathlib import Path
import re
from src.config import EVIDENCE_REQUIREMENTS_PATH
from src.schemas import EvidenceRequirement
from src.io_utils import read_csv_rows

logger = logging.getLogger(__name__)

# Keyword map for specific applies_to fields to ensure high matching coverage
KEYWORD_MAP = {
    "dent or scratch": ["dent", "scratch", "scrape", "scratched", "dented", "mark", "bump", "scrape", "hit"],
    "crack, broken, or missing part": ["crack", "broken", "missing", "shatter", "shattered", "mirror", "glass", "light", "taillight", "headlight", "cracked"],
    "vehicle identity or orientation": ["identity", "orientation", "side", "car", "vehicle", "plate", "license", "full view", "context"],
    "screen, keyboard, or trackpad": ["screen", "keyboard", "trackpad", "display", "keys", "button", "buttons", "glass", "spill", "track pad"],
    "hinge, lid, corner, body, or port": ["hinge", "lid", "corner", "body", "base", "port", "ports", "mechanically", "wobble", "corner dent", "dented corner"],
    "crushed, torn, or seal damage": ["crushed", "torn", "seal", "package", "box", "opened", "flap", "tape", "shipping box", "open", "torn open", "package corner"],
    "water, stain, or label damage": ["water", "stain", "label", "wet", "liquid", "staining", "spill", "spilled", "water damage", "water-damaged", "address label"],
    "contents or inner item": ["contents", "inner", "item", "inside", "missing", "product", "box", "opened package"]
}

class EvidenceRequirementsLoader:
    def __init__(self, requirements_csv_path: Path = EVIDENCE_REQUIREMENTS_PATH):
        self.requirements_csv_path = requirements_csv_path
        self.requirements: list[EvidenceRequirement] = []
        self.load_requirements()

    def load_requirements(self) -> None:
        """
        Loads evidence_requirements.csv.
        """
        if not self.requirements_csv_path.exists():
            logger.warning(f"Evidence requirements file not found at {self.requirements_csv_path}")
            return

        try:
            rows = read_csv_rows(self.requirements_csv_path)
            for row in rows:
                req_id = row.get("requirement_id", "").strip()
                if not req_id:
                    continue
                req = EvidenceRequirement(
                    requirement_id=req_id,
                    claim_object=row.get("claim_object", "").strip(),
                    applies_to=row.get("applies_to", "").strip(),
                    minimum_image_evidence=row.get("minimum_image_evidence", "").strip()
                )
                self.requirements.append(req)
            logger.info(f"Loaded {len(self.requirements)} evidence requirements.")
        except Exception as e:
            logger.error(f"Error loading evidence requirements CSV: {e}")
            raise e

    def get_requirements_for_claim(self, claim_object: str, user_claim: str, has_multiple_images: bool = False) -> list[EvidenceRequirement]:
        """
        Retrieves matching evidence requirements based on claim_object, user_claim text, and image count.
        """
        matched = []
        claim_text_lower = user_claim.lower()
        claim_obj_clean = claim_object.strip().lower()

        for req in self.requirements:
            req_obj = req.claim_object.strip().lower()
            
            # Check object type compatibility
            if req_obj != "all" and req_obj != claim_obj_clean:
                continue

            applies_to = req.applies_to.strip().lower()

            # 1. General rules apply to all claims of compatible object
            if applies_to == "general claim review" or applies_to == "reviewability":
                matched.append(req)
                continue

            # 2. Multi-image rules apply when there are multiple images
            if applies_to == "multi-image rows":
                if has_multiple_images:
                    matched.append(req)
                continue

            # 3. Match keyword patterns
            keywords = KEYWORD_MAP.get(req.applies_to.strip(), [])
            if not keywords:
                parts = re.split(r',\s*|\s+or\s+', applies_to)
                keywords = [p.strip() for p in parts if p.strip()]

            # Check if any keyword matches
            match_found = False
            for kw in keywords:
                if kw in claim_text_lower:
                    match_found = True
                    break
            
            if match_found:
                matched.append(req)

        return matched
