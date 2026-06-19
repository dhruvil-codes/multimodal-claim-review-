# Evaluation Report

## Strategies compared
- **Strategy A (Staged Pipeline)**: Multimodal vision grounding per image (Stage A), deterministic rule merging (Stage B), and text-only claims decision (Stage C). Includes disk-caching of Stage A results.
- **Strategy B (Single Mega-Call Baseline)**: A single end-to-end multimodal call containing all images, user history, claim transcripts, and matched evidence rules, outputting the final evaluation row directly.

## Accuracy on sample_claims.csv (n=20)
| field | Strategy A | Strategy B |
|---|---|---|
| claim_status (exact match) | 60.0% | 70.0% |
| evidence_standard_met | 85.0% | 80.0% |
| valid_image | 85.0% | 75.0% |
| issue_type | 30.0% | 60.0% |
| object_part | 70.0% | 65.0% |
| severity | 25.0% | 35.0% |
| risk_flags (set F1) | 54.1% | 56.5% |
| supporting_image_ids (set F1) | 78.3% | 10.0% |

## claim_status confusion matrix (Strategy B)
| Actual \ Predicted | supported | contradicted | not_enough_information |
| --- | --- | --- | --- |
| **supported** | 11 | 1 | 1 |
| **contradicted** | 3 | 1 | 0 |
| **not_enough_information** | 1 | 0 | 2 |

## Final strategy used for output.csv and why
Strategy B achieves higher claim_status exact-match accuracy (70.0% vs 60.0%). However, Strategy B is a single mega-call, making it more vulnerable to adversarial instructions and harder to audit.

## Operational analysis
- **Model calls**: 
  - **Strategy A**: Stage A Vision Calls = 29, Stage C Decision Calls = 20
  - **Strategy B**: Strategy B Mega-Calls = 20
- **Measured Token Usage**: 
  - **Strategy A**: 
    - Stage A (Vision): 626558 input tokens, 6302 output tokens
    - Stage C (Decision): 48993 input tokens, 1897 output tokens
    - Total Strategy A: 675551 input tokens, 8199 output tokens
  - **Strategy B**: 
    - Total Strategy B: 603881 input tokens, 2126 output tokens
- **Images processed**: 29 total images across 20 cases.
- **Approx cost** (Based on GPT-4o-mini pricing of $0.15/1M input tokens and $0.60/1M output tokens):
  - **Strategy A**: $0.106252 ($0.097765 vision + $0.008487 decision)
  - **Strategy B**: $0.091858
- **Latency** (Wall-clock with concurrent execution limit = 5):
  - **Strategy A**: 200.96 seconds
  - **Strategy B**: 152.04 seconds
- **TPM/RPM constraints and scalability**:
  - Running Strategy A in three separate stages allows aggressive caching. Once Stage A (Vision Grounding) has been run for a set of images, it is saved to a local SHA256 disk cache. In a production pipeline, this eliminates redundant vision processing entirely, bringing image token costs to $0.00 and decision latency down to text-only speeds on subsequent runs.
  - Running Strategy B does not allow caching of individual images because the images are sent with the claim context in one call. Any change in user claims or history requires a full, expensive multimodal call containing all images.