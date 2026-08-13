# GUESS_TOKENIZATION_AUDIT — hard gate (Phase 1/2/3 HEADS/TAILS scoring)

Model: `swiss-ai/Apertus-8B-Instruct-2509`

HEADS candidates: [(7626, 'HEADS'), (3452, 'Heads'), (80760, 'heads'), (29889, ' HEADS'), (2182, ' Heads'), (24337, ' heads')]

TAILS candidates: [(12887, 'TAILS'), (1084, 'Tails'), (1116, 'tails'), (45223, ' TAILS'), (1353, ' Tails'), (83318, ' tails')]

Replayed 200 random valid v4 turn-1 transcripts (seed=20260728): **coverage 200/200 = 100.0%** (threshold 99%), 200/200 needed offset>0. **agreement with parse_guess 200/200 = 100.0%** (threshold 99%) — this is the check for first-token BPE-prefix contamination (HEADS/TAILS are 2-3 tokens each, unlike CORRECT/INCORRECT which are single tokens).

**Result: PASS.**
