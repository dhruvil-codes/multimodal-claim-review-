import argparse
import asyncio
import logging
import sys
from pathlib import Path

# Add src to python path if needed (though running from code/ directory is standard)
sys.path.append(str(Path(__file__).resolve().parent))

from src import config
from src.io_utils import read_csv_rows, write_csv_rows
from src.history import UserHistoryLoader
from src.evidence_requirements import EvidenceRequirementsLoader
from src.pipeline import run_pipeline

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("main_cli")

def main():
    parser = argparse.ArgumentParser(description="Multi-Modal Evidence Review CLI")
    parser.add_argument(
        "--input",
        type=str,
        default=str(config.CLAIMS_PATH),
        help="Path to the input claims CSV file"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(config.DEFAULT_OUTPUT_PATH),
        help="Path to the output predictions CSV file"
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=config.CONCURRENCY_SEMAPHORE_LIMIT,
        help="Concurrency limit for Gemini API calls"
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    logger.info(f"Starting Multi-Modal Evidence Review Pipeline")
    logger.info(f"Input: {input_path}")
    logger.info(f"Output: {output_path}")
    logger.info(f"Concurrency limit: {args.concurrency}")

    if not input_path.exists():
        logger.error(f"Input file not found at {input_path}")
        sys.exit(1)

    # 1. Load data loaders
    logger.info("Initializing loaders...")
    history_loader = UserHistoryLoader()
    requirements_loader = EvidenceRequirementsLoader()

    # 2. Read claims
    logger.info(f"Reading input claims from {input_path}...")
    claims_rows = read_csv_rows(input_path)
    
    # Deduplicate claims_rows to ensure we only process unique claims
    seen = set()
    unique_claims_rows = []
    for r in claims_rows:
        key = (
            r.get("user_id", "").strip(),
            r.get("image_paths", "").strip(),
            r.get("user_claim", "").strip(),
            r.get("claim_object", "").strip()
        )
        if key not in seen:
            seen.add(key)
            unique_claims_rows.append(r)
        else:
            logger.warning(f"Discarding duplicate input row for user: {r.get('user_id')}")
    claims_rows = unique_claims_rows
    logger.info(f"Successfully loaded {len(claims_rows)} unique rows to process.")

    if not claims_rows:
        logger.warning("No rows to process.")
        sys.exit(0)

    # 3. Run Pipeline asynchronously
    logger.info("Running pipeline...")
    results = asyncio.run(
        run_pipeline(
            claims_rows,
            history_loader,
            requirements_loader,
            concurrency_limit=args.concurrency
        )
    )
    logger.info("Pipeline processing complete.")

    # 4. Serialize rows and convert bools to "true"/"false"
    fieldnames = [
        "user_id", "image_paths", "user_claim", "claim_object",
        "evidence_standard_met", "evidence_standard_met_reason",
        "risk_flags", "issue_type", "object_part", "claim_status",
        "claim_status_justification", "supporting_image_ids",
        "valid_image", "severity"
    ]

    serialized_rows = []
    for row in results:
        row_dict = row.model_dump()
        # Convert bools to "true" / "false" strings
        for k, v in row_dict.items():
            if isinstance(v, bool):
                row_dict[k] = "true" if v else "false"
        serialized_rows.append(row_dict)

    # 5. Write to output CSV
    logger.info(f"Writing results to {output_path}...")
    write_csv_rows(output_path, serialized_rows, fieldnames)
    logger.info("Successfully wrote all predictions.")

if __name__ == "__main__":
    main()
