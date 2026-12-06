# Speculative Decoding and PoME: What Is Attested and What Is Not

This note clarifies how PoME behaves when an operator serves a model with lossless speculative decoding (e.g., draft model or EAGLE/MTP heads).

**Short answer:** Yes — PoME captures and verifies the target model's verify-pass activations on all accepted token positions, using the exact same proof mechanics as standard decoding. However, speculative decoding introduces two properties that activation proofs alone do not attest, which remain covered by canary tasks and emitted-token checks.

## How Lossless Speculative Decoding Works

1. A lightweight draft model proposes $k$ candidate tokens.
2. The target model runs **one parallel verify forward pass** over all $k$ positions and accepts a prefix according to the speculative acceptance rule.
3. Accepted tokens follow the target model's exact distribution by construction.

## What PoME Captures

During the target model's verify pass, the final decoder norm computes hidden states for **all $k$ positions** (both accepted and rejected). PoME's plugins:

- Explicitly **skip draft-worker runners** (`is_draft_worker`) so draft activations never overwrite target capture buffers.
- Key captured rows by **absolute sequence position**: if a draft tail is rejected and recomputed on the next verify step, the last write at that position wins — matching the final accepted transcript.
- Require no change in verifier cost: the verifier still performs one $O(L)$ prefill pass over `prompt + generated[:-1]`.

## What Speculative Decoding Does NOT Attest

1. **Acceptance-rule faithfulness:** Activation proofs prove that the target model computed hidden states over the emitted sequence, not that the engine faithfully applied the rejection-sampling rule. Checking `lm_head(ref_hidden)` catches blatantly out-of-distribution tokens, while subtle distribution skew requires canary tasks (or VRF-committed sampling, out of scope for v0.2).
2. **Generation authorship:** Just as in standard decoding, activation proofs do not stop a "ghost generates, target signs proofs" attack; rotated canary tasks close this vector.

## Practical Attack Matrix

- **Substituting the target model:** Caught immediately by activation proofs (`REJECTED`).
- **Substituting a broken/mismatched draft model with dishonest acceptance:** Degrades output distribution -> caught by `lm_head` token checks and rotated canaries.
- **Honest lossless speculative decoding:** Accepted tokens match target activations -> `VERIFIED-SOFT`.
