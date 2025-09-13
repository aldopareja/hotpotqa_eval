"""
HotPot QA evaluation functions vendored from the official repository.
These functions ensure exact compatibility with HotPot QA evaluation metrics.
"""

import re
import string
from collections import Counter
from typing import Tuple, Dict


def _normalize_answer(s: str) -> str:
    """
    Normalize answer text for evaluation.
    
    Source: https://github.com/hotpotqa/hotpot
    File: hotpot_evaluate_v1.py:8-23
    
    Performs the following normalizations:
    1. Convert to lowercase
    2. Remove punctuation
    3. Remove articles (a, an, the)
    4. Normalize whitespace
    """
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def _exact_match_score(prediction: str, ground_truth: str) -> float:
    """
    Calculate exact match score between prediction and ground truth.
    
    Source: https://github.com/hotpotqa/hotpot
    File: hotpot_evaluate_v1.py:49-50
    
    Returns:
        1.0 if normalized prediction exactly matches normalized ground truth, 0.0 otherwise
    """
    return float(_normalize_answer(prediction) == _normalize_answer(ground_truth))


def _f1_score(prediction: str, ground_truth: str) -> Tuple[float, float, float]:
    """
    Calculate token-level F1 score between prediction and ground truth.
    
    Source: https://github.com/hotpotqa/hotpot
    File: hotpot_evaluate_v1.py:26-46
    
    Special handling for yes/no/noanswer predictions.
    
    Returns:
        Tuple of (f1, precision, recall) scores
    """
    normalized_prediction = _normalize_answer(prediction)
    normalized_ground_truth = _normalize_answer(ground_truth)

    ZERO_METRIC = (0, 0, 0)

    # Special handling for yes/no/noanswer
    if normalized_prediction in ['yes', 'no', 'noanswer'] and normalized_prediction != normalized_ground_truth:
        return ZERO_METRIC
    if normalized_ground_truth in ['yes', 'no', 'noanswer'] and normalized_prediction != normalized_ground_truth:
        return ZERO_METRIC

    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    
    if num_same == 0:
        return ZERO_METRIC
        
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    
    return f1, precision, recall


def evaluate_single_example(prediction: str, ground_truth: str) -> Dict[str, float]:
    """
    Evaluate a single prediction against ground truth using HotPot QA metrics.
    
    Args:
        prediction: The predicted answer string
        ground_truth: The ground truth answer string
        
    Returns:
        Dictionary containing:
        - 'em': Exact match score (0 or 1)
        - 'f1': Token-level F1 score (0 to 1)
        - 'precision': Token-level precision (0 to 1)
        - 'recall': Token-level recall (0 to 1)
    """
    em = _exact_match_score(prediction, ground_truth)
    f1, precision, recall = _f1_score(prediction, ground_truth)
    
    return {
        'em': em,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }