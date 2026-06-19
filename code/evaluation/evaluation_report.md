# Evaluation Report

## Strategies compared
- **Strategy A (Staged Pipeline)**: Multimodal vision grounding per image (Stage A), deterministic rule merging (Stage B), and text-only claims decision (Stage C). Includes disk-caching of Stage A results.
- **Strategy B (Single Mega-Call Baseline)**: A single end-to-end multimodal call containing all images, user history, claim transcripts, and matched evidence rules, outputting the final evaluation row directly.

## Accuracy on sample_claims.csv (n=20)
| field | Strategy A | Strategy B |
|---|---|---|
| claim_status (exact match) | 65.0% | 70.0% |
| evidence_standard_met | 85.0% | 75.0% |
| valid_image | 85.0% | 70.0% |
| issue_type | 25.0% | 60.0% |
| object_part | 85.0% | 65.0% |
| severity | 30.0% | 25.0% |
| risk_flags (set F1) | 63.0% | 49.0% |
| supporting_image_ids (set F1) | 71.7% | 10.0% |

## claim_status confusion matrix (Strategy B)
| Actual \ Predicted | supported | contradicted | not_enough_information |
| --- | --- | --- | --- |
| **supported** | 11 | 1 | 1 |
| **contradicted** | 2 | 1 | 1 |
| **not_enough_information** | 1 | 0 | 2 |

## Final strategy used for output.csv and why
Strategy B achieves higher claim_status exact-match accuracy (70.0% vs 65.0%). However, Strategy B is a single mega-call, making it more vulnerable to adversarial instructions and harder to audit.

## Operational analysis
- **Model calls**: 
  - **Strategy A**: Stage A Vision Calls = 29, Stage C Decision Calls = 20
  - **Strategy B**: Strategy B Mega-Calls = 20
- **Measured Token Usage**: 
  - **Strategy A**: 
    - Stage A (Vision): 626558 input tokens, 6209 output tokens
    - Stage C (Decision): 48910 input tokens, 1878 output tokens
    - Total Strategy A: 675468 input tokens, 8087 output tokens
  - **Strategy B**: 
    - Total Strategy B: 603881 input tokens, 2110 output tokens
- **Images processed**: 29 total images across 20 cases.
- **Approx cost** (Based on GPT-4o-mini pricing of $0.15/1M input tokens and $0.60/1M output tokens):
  - **Strategy A**: $0.106172 ($0.097709 vision + $0.008463 decision)
  - **Strategy B**: $0.091848
- **Latency** (Wall-clock with concurrent execution limit = 5):
  - **Strategy A**: 171.22 seconds
  - **Strategy B**: 194.50 seconds
- **TPM/RPM constraints and scalability**:
  - Running Strategy A in three separate stages allows aggressive caching. Once Stage A (Vision Grounding) has been run for a set of images, it is saved to a local SHA256 disk cache. In a production pipeline, this eliminates redundant vision processing entirely, bringing image token costs to $0.00 and decision latency down to text-only speeds on subsequent runs.
  - Running Strategy B does not allow caching of individual images because the images are sent with the claim context in one call. Any change in user claims or history requires a full, expensive multimodal call containing all images.