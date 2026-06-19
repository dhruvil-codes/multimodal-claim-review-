import numpy as np
from typing import List, Set, Dict, Tuple

def compute_exact_match(gt: List[str], pred: List[str]) -> float:
    """Computes exact match accuracy between ground truth and predictions."""
    if not gt:
        return 0.0
    matches = sum(1 for g, p in zip(gt, pred) if str(g).strip().lower() == str(p).strip().lower())
    return matches / len(gt)

def parse_set(val: str) -> Set[str]:
    """Parses a semicolon-separated string into a set of normalized strings."""
    if not val or str(val).strip().lower() in ("none", "", "nan"):
        return {"none"}
    return {item.strip().lower() for item in str(val).split(";") if item.strip()}

def compute_row_set_f1(gt_str: str, pred_str: str) -> float:
    """Computes Set F1 score for a single row of semicolon-separated values."""
    gt_set = parse_set(gt_str)
    pred_set = parse_set(pred_str)
    
    if gt_set == pred_set:
        return 1.0
        
    intersection = gt_set.intersection(pred_set)
    if not intersection:
        return 0.0
        
    precision = len(intersection) / len(pred_set)
    recall = len(intersection) / len(gt_set)
    
    return 2 * (precision * recall) / (precision + recall)

def compute_average_set_f1(gt: List[str], pred: List[str]) -> float:
    """Computes average Set F1 score across all rows."""
    if not gt:
        return 0.0
    f1s = [compute_row_set_f1(g, p) for g, p in zip(gt, pred)]
    return sum(f1s) / len(f1s)

def compute_confusion_matrix(gt: List[str], pred: List[str], labels: List[str]) -> Dict[str, Dict[str, int]]:
    """
    Computes a confusion matrix for claim_status.
    Returns a dictionary of dictionaries, e.g., matrix[actual][predicted] = count
    """
    matrix = {label: {l: 0 for l in labels} for label in labels}
    for g, p in zip(gt, pred):
        g_clean = str(g).strip().lower()
        p_clean = str(p).strip().lower()
        if g_clean in matrix and p_clean in matrix[g_clean]:
            matrix[g_clean][p_clean] += 1
        else:
            # Fallback if there are invalid labels predicted
            logger_warn = f"Warning: unknown label {g_clean} or {p_clean}"
    return matrix

def format_confusion_matrix_markdown(matrix: Dict[str, Dict[str, int]], labels: List[str]) -> str:
    """Formats the confusion matrix as a markdown table."""
    lines = []
    # Header
    lines.append("| Actual \\ Predicted | " + " | ".join(labels) + " |")
    lines.append("| --- | " + " | ".join(["---"] * len(labels)) + " |")
    # Rows
    for actual in labels:
        row_vals = [str(matrix[actual][pred]) for pred in labels]
        lines.append(f"| **{actual}** | " + " | ".join(row_vals) + " |")
    return "\n".join(lines)
