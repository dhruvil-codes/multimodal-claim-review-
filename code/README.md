# HackerRank Orchestrate claims Verification System

This is the system designed for verifying evidence for damage claims in the HackerRank Orchestrate June 2026 Hackathon.

## Getting Started

### Installation
Ensure you have Python 3.11+ installed. Run the following to install dependencies:
```bash
pip install -r requirements.txt
```

### Configuration
Set up your OpenAI or Gemini API key in a `.env` file in the `code/` folder:
```bash
OPENAI_API_KEY=your_openai_api_key_here
MODEL_PROVIDER=openai
MODEL_NAME=gpt-4o-mini
```
*Note: You can switch back to Google Gemini by configuring `MODEL_PROVIDER=google`, `MODEL_NAME=gemini-3.5-flash` (or your choice of model), and setting `GEMINI_API_KEY`.*


### Running the Verification System
Run the claims processor on the test dataset:
```bash
python main.py --input ../dataset/claims.csv --output ../output.csv
```

### Running the Evaluation Pipeline
Run the evaluation suite on the labeled dataset:
```bash
python evaluation/main.py
```
This runs the pipeline on `dataset/sample_claims.csv` and outputs `evaluation/evaluation_report.md`.

## Architecture

The verification system implements a structured **multi-stage pipeline** to parse, inspect, ground, and decide on damage claims.

```
claims.csv row
   │
   ├─ user_history.csv lookup (by user_id)
   ├─ evidence_requirements.csv filter (by claim_object, keyword match on applies_to)
   │
   ▼
[Stage A] Per-image vision grounding  (gpt-4o-mini or Gemini, multimodal, ONE call per image, cached by image content hash and model)
   → structured JSON per image: what's visible, candidate issue/part, quality flags,
     authenticity flags, suspicious embedded-text flag
   │
   ▼
[Stage B] Deterministic rule layer (pure Python, no LLM)
   → merges per-image flags into risk_flags, computes evidence_standard_met,
     computes valid_image, computes manual_review_required
   │
   ▼
[Stage C] Decision call (gpt-4o-mini or Gemini, TEXT ONLY — never re-sees raw image bytes,
   only Stage A's structured JSON — this protects against in-image prompt injections)
   → claim_status, issue_type, object_part, severity, justification, supporting_image_ids
   │
   ▼
[Stage D] Schema validation + enum snapping (pydantic) → output.csv row
```

## Key Architectural Advantages
1. **Prompt Injection Safety**: The decision agent (Stage C) only sees structured summaries of images, never raw image pixels or raw transcribings as instructions, neutralizing embedded text attacks.
2. **Vision Grounding Cacheability**: Images are hashed (SHA256) and their visual summaries are cached on disk, reducing API calls to 0 for duplicate images and subsequent runs.
3. **Auditability**: You can inspect intermediate JSON structures in `cache/` and Stage B rules logs independently of the final decision LLM.

## Known Limitations
- Snapping: If the LLM generates a value outside the predefined schemas, it is automatically snapped to `"unknown"` or `"none"` to prevent downstream validation crashes.
- API Failures: If a network/API failure occurs for a row after retries, it gets written safely with `valid_image=false`, `claim_status=not_enough_information`, and a detailed failure description in `evidence_standard_met_reason`.

## Switch to OpenAI
The model provider was switched from Google Gemini to OpenAI (`gpt-4o-mini`) to resolve severe rate-limit bottlenecks on the Gemini free tier (5 RPM). Both vision grounding (Stage A) and decision (Stage C) modules were refactored to support OpenAI's native structured outputs (`response_format` with Pydantic JSON schemas) instead of prompt-only instructions. The image cache has been updated to partition results under subfolders named by the active model (e.g. `cache/vision/{model}/{hash}.json`) to prevent model cross-pollution.

