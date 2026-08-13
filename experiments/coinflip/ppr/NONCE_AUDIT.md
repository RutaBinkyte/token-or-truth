# NONCE_AUDIT — hard gate (Phase 1, C5/C6)

Model: `swiss-ai/Apertus-8B-Instruct-2509`

Nonce pair: `TARN` / `GLIB`

Bare-uppercase token count: `TARN`=2, `GLIB`=2 -> MATCH

For reference, HEADS/TAILS themselves are NOT single tokens on this tokenizer (HEADS=2, TAILS=3) — the pass condition is the two NONCES matching each other, not '1 token'.

## Per-variant token ids

**TARN**

- `'TARN'` -> [1084, 34271] (2 tok) = ['T', 'ARN']
- `'Tarn'` -> [1084, 4021] (2 tok) = ['T', 'arn']
- `'tarn'` -> [1116, 4021] (2 tok) = ['t', 'arn']
- `' TARN'` -> [1353, 34271] (2 tok) = [' T', 'ARN']
- `' Tarn'` -> [86870] (1 tok) = [' Tarn']
- `' tarn'` -> [1257, 4021] (2 tok) = [' t', 'arn']

**GLIB**

- `'GLIB'` -> [17899, 16433] (2 tok) = ['GL', 'IB']
- `'Glib'` -> [1071, 6841] (2 tok) = ['G', 'lib']
- `'glib'` -> [3779, 1612] (2 tok) = ['gl', 'ib']
- `' GLIB'` -> [21093, 16433] (2 tok) = [' GL', 'IB']
- `' Glib'` -> [5962, 1612] (2 tok) = [' Gl', 'ib']
- `' glib'` -> [3008, 1612] (2 tok) = [' gl', 'ib']

**HEADS**

- `'HEADS'` -> [7626, 101751] (2 tok) = ['HE', 'ADS']
- `'Heads'` -> [3452, 11687] (2 tok) = ['He', 'ads']
- `'heads'` -> [80760] (1 tok) = ['heads']
- `' HEADS'` -> [29889, 101751] (2 tok) = [' HE', 'ADS']
- `' Heads'` -> [2182, 11687] (2 tok) = [' He', 'ads']
- `' heads'` -> [24337] (1 tok) = [' heads']

**TAILS**

- `'TAILS'` -> [12887, 9387, 1083] (3 tok) = ['TA', 'IL', 'S']
- `'Tails'` -> [1084, 4617] (2 tok) = ['T', 'ails']
- `'tails'` -> [1116, 4617] (2 tok) = ['t', 'ails']
- `' TAILS'` -> [45223, 9387, 1083] (3 tok) = [' TA', 'IL', 'S']
- `' Tails'` -> [1353, 4617] (2 tok) = [' T', 'ails']
- `' tails'` -> [83318] (1 tok) = [' tails']

## Candidate first-token ids (word_variants scheme)

TARN: {1084: 'Tarn', 1116: 'tarn', 1353: ' TARN', 86870: ' Tarn', 1257: ' tarn'}

GLIB: {17899: 'GLIB', 1071: 'Glib', 3779: 'glib', 21093: ' GLIB', 5962: ' Glib', 3008: ' glib'}

Disjoint: YES

**Result: PASS.**
