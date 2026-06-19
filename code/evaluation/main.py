import sys
from pathlib import Path

# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import asyncio
import logging
from src.config import SAMPLE_CLAIMS_PATH
from src.io_utils import read_csv_rows
from src.history import UserHistoryLoader
from src.evidence_requirements import EvidenceRequirementsLoader
from src.pipeline import run_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("evaluation_main")

def main():
    logger.info("Initializing loaders for evaluation...")
    history_loader = UserHistoryLoader()
    requirements_loader = EvidenceRequirementsLoader()

    logger.info(f"Loading sample claims from {SAMPLE_CLAIMS_PATH}...")
    sample_rows = read_csv_rows(SAMPLE_CLAIMS_PATH)
    logger.info(f"Successfully loaded {len(sample_rows)} sample rows.")

    logger.info("Running pipeline on sample claims...")
    results = asyncio.run(
        run_pipeline(
            sample_rows,
            history_loader,
            requirements_loader,
            concurrency_limit=5
        )
    )
    logger.info("Pipeline processing complete. Starting comparisons...")

    # Compare results
    stats = {
        "total": len(sample_rows),
        "evidence_standard_met_correct": 0,
        "valid_image_correct": 0,
        "claim_status_correct": 0,
        "issue_type_correct": 0,
        "object_part_correct": 0,
        "severity_correct": 0
    }

    report_lines = []
    report_lines.append("# Evaluation Report - Claim Verification System")
    report_lines.append("\nThis report details the evaluation of the claim verification system using the new OpenAI `gpt-4o-mini` model against `dataset/sample_claims.csv`.\n")

    report_lines.append("## Evaluation Statistics\n")
    
    details_table = []
    details_table.append("| User ID | Field | Ground Truth | Prediction | Match? |")
    details_table.append("| --- | --- | --- | --- | --- |")

    for row_gt, result in zip(sample_rows, results):
        user_id = row_gt["user_id"]
        res_dict = result.model_dump()
        
        # Helper to convert boolean/other outputs to lowercase strings for comparison
        def to_str(val):
            if isinstance(val, bool):
                return "true" if val else "false"
            return str(val).strip().lower()

        fields_to_compare = [
            ("evidence_standard_met", "evidence_standard_met"),
            ("valid_image", "valid_image"),
            ("claim_status", "claim_status"),
            ("issue_type", "issue_type"),
            ("object_part", "object_part"),
            ("severity", "severity")
        ]

        for gt_f, res_f in fields_to_compare:
            gt_val = to_str(row_gt.get(gt_f, ""))
            res_val = to_str(res_dict.get(res_f, ""))
            
            is_match = (gt_val == res_val)
            if is_match:
                stats[f"{gt_f}_correct"] += 1
            
            details_table.append(f"| {user_id} | {gt_f} | {gt_val} | {res_val} | {'✅' if is_match else '❌'} |")

    # Add summary statistics to report
    total = stats["total"]
    report_lines.append(f"- **Total Cases Evaluated**: {total}")
    for k, v in stats.items():
        if k != "total":
            name = k.replace("_correct", "").replace("_", " ").title()
            accuracy = (v / total) * 100
            report_lines.append(f"- **{name} Accuracy**: {v}/{total} ({accuracy:.2f}%)")

    report_lines.append("\n## Case-by-Case Breakdown\n")
    report_lines.extend(details_table)

    # Write report to evaluation/evaluation_report.md
    report_path = Path(__file__).resolve().parent / "evaluation_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    logger.info(f"Evaluation report written successfully to {report_path}")
    print("\n=== EVALUATION STATISTICS ===")
    print(f"Total Cases: {total}")
    for k, v in stats.items():
        if k != "total":
            name = k.replace("_correct", "").replace("_", " ").title()
            print(f"{name}: {v}/{total} ({v/total*100:.2f}%)")
    print("=============================\n")

if __name__ == "__main__":
    main()
