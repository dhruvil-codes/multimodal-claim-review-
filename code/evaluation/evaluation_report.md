# Evaluation Report - Claim Verification System

This report details the evaluation of the claim verification system using the new OpenAI `gpt-4o-mini` model against `dataset/sample_claims.csv`.

## Evaluation Statistics

- **Total Cases Evaluated**: 20
- **Evidence Standard Met Accuracy**: 17/20 (85.00%)
- **Valid Image Accuracy**: 17/20 (85.00%)
- **Claim Status Accuracy**: 13/20 (65.00%)
- **Issue Type Accuracy**: 7/20 (35.00%)
- **Object Part Accuracy**: 15/20 (75.00%)
- **Severity Accuracy**: 6/20 (30.00%)

## Case-by-Case Breakdown

| User ID | Field | Ground Truth | Prediction | Match? |
| --- | --- | --- | --- | --- |
| user_001 | evidence_standard_met | true | true | ✅ |
| user_001 | valid_image | true | true | ✅ |
| user_001 | claim_status | supported | supported | ✅ |
| user_001 | issue_type | dent | dent | ✅ |
| user_001 | object_part | rear_bumper | rear_bumper | ✅ |
| user_001 | severity | medium | high | ❌ |
| user_002 | evidence_standard_met | true | true | ✅ |
| user_002 | valid_image | true | true | ✅ |
| user_002 | claim_status | supported | contradicted | ❌ |
| user_002 | issue_type | scratch | broken_part | ❌ |
| user_002 | object_part | front_bumper | front_bumper | ✅ |
| user_002 | severity | low | medium | ❌ |
| user_004 | evidence_standard_met | true | true | ✅ |
| user_004 | valid_image | true | true | ✅ |
| user_004 | claim_status | supported | contradicted | ❌ |
| user_004 | issue_type | crack | glass_shatter | ❌ |
| user_004 | object_part | windshield | windshield | ✅ |
| user_004 | severity | medium | high | ❌ |
| user_007 | evidence_standard_met | true | true | ✅ |
| user_007 | valid_image | true | true | ✅ |
| user_007 | claim_status | supported | supported | ✅ |
| user_007 | issue_type | broken_part | glass_shatter | ❌ |
| user_007 | object_part | side_mirror | side_mirror | ✅ |
| user_007 | severity | medium | high | ❌ |
| user_005 | evidence_standard_met | true | true | ✅ |
| user_005 | valid_image | true | true | ✅ |
| user_005 | claim_status | contradicted | contradicted | ✅ |
| user_005 | issue_type | scratch | none | ❌ |
| user_005 | object_part | rear_bumper | rear_bumper | ✅ |
| user_005 | severity | low | none | ❌ |
| user_006 | evidence_standard_met | false | true | ❌ |
| user_006 | valid_image | true | true | ✅ |
| user_006 | claim_status | not_enough_information | not_enough_information | ✅ |
| user_006 | issue_type | unknown | none | ❌ |
| user_006 | object_part | headlight | unknown | ❌ |
| user_006 | severity | unknown | none | ❌ |
| user_003 | evidence_standard_met | true | true | ✅ |
| user_003 | valid_image | true | true | ✅ |
| user_003 | claim_status | supported | supported | ✅ |
| user_003 | issue_type | dent | dent | ✅ |
| user_003 | object_part | door | door | ✅ |
| user_003 | severity | medium | medium | ✅ |
| user_008 | evidence_standard_met | true | true | ✅ |
| user_008 | valid_image | false | true | ❌ |
| user_008 | claim_status | supported | contradicted | ❌ |
| user_008 | issue_type | scratch | broken_part | ❌ |
| user_008 | object_part | hood | hood | ✅ |
| user_008 | severity | low | medium | ❌ |
| user_009 | evidence_standard_met | true | true | ✅ |
| user_009 | valid_image | true | true | ✅ |
| user_009 | claim_status | supported | supported | ✅ |
| user_009 | issue_type | crack | glass_shatter | ❌ |
| user_009 | object_part | screen | screen | ✅ |
| user_009 | severity | medium | high | ❌ |
| user_010 | evidence_standard_met | true | true | ✅ |
| user_010 | valid_image | true | true | ✅ |
| user_010 | claim_status | supported | supported | ✅ |
| user_010 | issue_type | broken_part | broken_part | ✅ |
| user_010 | object_part | hinge | hinge | ✅ |
| user_010 | severity | medium | high | ❌ |
| user_011 | evidence_standard_met | true | true | ✅ |
| user_011 | valid_image | true | true | ✅ |
| user_011 | claim_status | supported | supported | ✅ |
| user_011 | issue_type | stain | water_damage | ❌ |
| user_011 | object_part | keyboard | keyboard | ✅ |
| user_011 | severity | medium | medium | ✅ |
| user_012 | evidence_standard_met | true | true | ✅ |
| user_012 | valid_image | true | true | ✅ |
| user_012 | claim_status | supported | supported | ✅ |
| user_012 | issue_type | dent | dent | ✅ |
| user_012 | object_part | corner | lid | ❌ |
| user_012 | severity | low | low | ✅ |
| user_018 | evidence_standard_met | true | true | ✅ |
| user_018 | valid_image | true | true | ✅ |
| user_018 | claim_status | contradicted | supported | ❌ |
| user_018 | issue_type | scratch | glass_shatter | ❌ |
| user_018 | object_part | screen | screen | ✅ |
| user_018 | severity | low | high | ❌ |
| user_020 | evidence_standard_met | false | true | ❌ |
| user_020 | valid_image | false | true | ❌ |
| user_020 | claim_status | not_enough_information | contradicted | ❌ |
| user_020 | issue_type | unknown | scratch | ❌ |
| user_020 | object_part | trackpad | trackpad | ✅ |
| user_020 | severity | unknown | low | ❌ |
| user_015 | evidence_standard_met | true | true | ✅ |
| user_015 | valid_image | true | true | ✅ |
| user_015 | claim_status | supported | supported | ✅ |
| user_015 | issue_type | crushed_packaging | crushed_packaging | ✅ |
| user_015 | object_part | package_corner | package_corner | ✅ |
| user_015 | severity | medium | medium | ✅ |
| user_030 | evidence_standard_met | true | true | ✅ |
| user_030 | valid_image | true | true | ✅ |
| user_030 | claim_status | supported | supported | ✅ |
| user_030 | issue_type | torn_packaging | torn_packaging | ✅ |
| user_030 | object_part | seal | seal | ✅ |
| user_030 | severity | medium | medium | ✅ |
| user_031 | evidence_standard_met | true | true | ✅ |
| user_031 | valid_image | true | true | ✅ |
| user_031 | claim_status | supported | supported | ✅ |
| user_031 | issue_type | water_damage | water_damage | ✅ |
| user_031 | object_part | package_side | box | ❌ |
| user_031 | severity | medium | medium | ✅ |
| user_032 | evidence_standard_met | false | true | ❌ |
| user_032 | valid_image | false | true | ❌ |
| user_032 | claim_status | not_enough_information | not_enough_information | ✅ |
| user_032 | issue_type | unknown | none | ❌ |
| user_032 | object_part | contents | contents | ✅ |
| user_032 | severity | unknown | none | ❌ |
| user_033 | evidence_standard_met | true | true | ✅ |
| user_033 | valid_image | true | true | ✅ |
| user_033 | claim_status | contradicted | not_enough_information | ❌ |
| user_033 | issue_type | crushed_packaging | none | ❌ |
| user_033 | object_part | box | unknown | ❌ |
| user_033 | severity | low | none | ❌ |
| user_034 | evidence_standard_met | true | true | ✅ |
| user_034 | valid_image | true | true | ✅ |
| user_034 | claim_status | contradicted | supported | ❌ |
| user_034 | issue_type | none | torn_packaging | ❌ |
| user_034 | object_part | seal | box | ❌ |
| user_034 | severity | none | low | ❌ |