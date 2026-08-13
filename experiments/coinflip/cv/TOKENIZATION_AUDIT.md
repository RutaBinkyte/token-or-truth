# TOKENIZATION_AUDIT — hard gate 2

Model: `swiss-ai/Apertus-8B-Instruct-2509`

CORRECT candidates:   [(1067, 'CORRECT'), (63487, 'Correct'), (56411, 'correct'), (129680, ' CORRECT'), (87482, ' Correct'), (6298, ' correct')]

INCORRECT candidates: [(3174, 'INCORRECT'), (126223, 'Incorrect'), (2914, 'incorrect'), (128394, ' INCORRECT'), (11884, ' Incorrect'), (25342, ' incorrect')]

Replayed 200 random valid v4 trials (seed=20260721), scanning the full generated span for the first class-bearing token (not just position 0 — handles tag-wrapped replies like `<answer>CORRECT</answer>`): **200/200 covered (100.0%)**, threshold 99%. 8/200 covered trials needed offset>0 (tag-wrapped report).

**Result: PASS.**
