import re


def estimate_complexity(prompt: str) -> float:
    """
    Fast heuristic complexity scorer [0, 1].
    Avoids LLM call to keep routing overhead < 5ms.
    """
    score = 0.0
    token_count = len(prompt.split())

    # Length signal
    if token_count > 500:
        score += 0.3
    elif token_count > 200:
        score += 0.15

    # Multi-step reasoning keywords
    reasoning_patterns = [
        r"\bcompare\b", r"\banalyze\b", r"\bexplain why\b", r"\bcontrast\b",
        r"\bstep[- ]by[- ]step\b", r"\bprove\b", r"\bderive\b", r"\bcritique\b",
    ]
    matches = sum(1 for p in reasoning_patterns if re.search(p, prompt, re.I))
    score += min(matches * 0.1, 0.3)

    # Code generation
    if re.search(r"```|def |class |function |implement|write.*code", prompt, re.I):
        score += 0.2

    # Factual/simple queries
    simple_patterns = [r"^what is\b", r"^who is\b", r"^when did\b", r"^translate\b"]
    if any(re.search(p, prompt.strip(), re.I) for p in simple_patterns):
        score -= 0.2

    return max(0.0, min(1.0, score))
