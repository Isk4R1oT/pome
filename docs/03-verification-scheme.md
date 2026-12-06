# Three-Speed Verification Scheme & Economics

The trust and auditing layer above the PoME protocol. While the wire protocol (`02-protocol-spec.md`) verifies consistency between a response and a manifest, this scheme governs **when** to spend verification compute so that honest serving is a rational equilibrium at an amortized verification overhead of ~10–12%.

## Three Verification Speeds

```text
Speed 1 (Default, ~0 verifier cost)   Speed 2 (Adaptive Audit, ~1–2%)       Speed 3 (On-Demand, 1x)
───────────────────────────────────   ───────────────────────────────       ───────────────────────
Every response carries activation     Verifier samples x% of responses      Client marks a high-stakes
proofs + hash chain. Forging valid    for single-pass O(L) prefill          request `verify:full` ->
proofs requires running the target    recomputation + lm_head check.        independent reference
model. Default deterrence.            Detection compounds via reputation.   verification (+1 execution).
```

- **Single-pass prefill advantage:** Because causal transformers compute all $G$ hidden states in one prefill pass over `prompt + generated[:-1]`, Speed 2 verification is **10–100x faster** than autoregressive decode (compute-bound instead of memory-bandwidth-bound).
- **Speed 3 semantics:** Under `temperature = 0`, outputs match within kernel-nondeterminism bounds; under sampling (`temperature > 0`), Speed 3 proves activation congruence plus token plausibility (`lm_head` top-k / logprob margin).

## Closing Speculative / Ghost Substitution with Canaries

Statistical activation proofs cannot alone distinguish whether the target model *generated* the tokens or merely *scored* tokens produced by a cheaper ghost model. To close this gap:

- A small fraction ($f \approx 2\%$) of requests are rotated **canary tasks** with known reference answers, indistinguishable from production traffic.
- Over sequence length $L \approx 1000$ with per-token divergence probability $p_{\text{div}} \approx 2\%$, a ghost model diverges from the target distribution with probability $g \approx 1$.
- Canary pools (`pome.pool`) are signed by the auditing service and kept confidential from inference operators.

## Reputation-Adaptive Auditing (`pome.audit`)

- New or untrusted operators start at a high audit rate ($s_0 = 20\%$).
- After every `window` (e.g., 100) consecutive clean responses, the audit rate decays multiplicatively ($\beta = 0.7$) down to a floor (`min_rate = 2%`).
- Any verification failure resets the audit rate immediately to `100%` (and triggers slashing/blacklisting in decentralized networks).
- Audit selection uses `secrets.SystemRandom` so operators cannot predict audited requests.

## Target Verification Tax Budget

| Component | Amortized Share |
|---|---|
| Prefill proof validation (25% batches x ~0.3x decode cost) | ~7.5% |
| Selective full re-execution | 2.0% |
| Rotated canary tasks | 2.0% |
| In-engine capture & proof generation | <1–2% |
| **Total** | **~12%** |

Equilibrium honesty holds when the economic gain from substituting a cheaper model $\Delta$ satisfies $\Delta < d \cdot S$, where $d$ is the per-batch detection probability and $S$ is the penalty (slashed stake or lost future revenue stream).

## Why Not k-of-n Redundant Voting?

Naive $k$-of-$n$ redundant execution costs $n\times$ inference compute and still fails against correlated substitution (when multiple workers run the same cheaper quant/model). Activation proofs plus rotated canaries are orthogonal and an order of magnitude cheaper.
