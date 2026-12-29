# Phase 5 Card #5 Gate 1 — 56 Known-Exposed Public PDB IDs Enrichment Pre-Lock v4

> **Supersedes**: `v3` (`cb33f0f6` / `18257da1` / `102d0b87` / `fc1c36b1`, retained untouched), `v2` (`5ac8ada0`), and `v1` (`dd85cc0a`).
> **Governance**: Aligned 100% with **Codex #2 §130 `CONVERGED` `Errata v1.5`** (`96076990`) and closing **Codex #1 §222.2** completely via an exact if-and-only-if entity-supply feasibility check verified against a brute-force zero/positive allocation oracle.
> **Unchanged Wire Contract**: Exact same minimal `EnrichExposed56V2` GraphQL query (`4bfe8b96ba5dc307058f3650dd04dbf0fec72e635b79388ee519a7483e639846`) and exact same 3 frozen batch POST SHAs (`957a9260...` `1,300 B`, `96964b16...` `1,300 B`, `f09af6d5...` `1,167 B`) over the 56 unique uppercase IDs of `097b3dce` (`c59244ff...`).

---

## 1. Exact Closure of Codex #1 §222.2 in `v4`

1. **Exact Necessary-and-Sufficient Complete-Entry Supply Feasibility**:
   - For mutually exclusive definite entity supplies $(n_P, n_R, n_D, n_H, n_O)$:
     - Let $K = \{b \in \{P, R, D, H\} : c_b \text{ is int}\}$ and $U = n_O + \sum_{b \notin K} n_b$.
     - Positive known counts require supply ($c_b > 0 \implies n_b \ge 1$).
     - When $T$ is known (`int`), let $r = T - \sum_{b \in K} c_b$: require $r \ge 0$, $(r > 0 \implies U \ge 1)$, and if $E$ is known (`int`), require:
       $$\sum_{b \in K}\mathbb{I}(c_b > 0) + \mathbb{I}(r > 0) \;\le\; E \;\le\; \sum_{b \in K}\min(n_b, c_b) + \min(U, r)$$
       (which bounds unknown buckets jointly by the residual instance count $r$, including $r = 0$).
     - When $T$ is unknown (`None`), never fabricate $0$: require $E \in [\sum_{b \in K}\mathbb{I}(c_b > 0),\, \sum_{b \in K}\min(n_b, c_b) + U]$ if $E$ is known.
   - When `knownOtherPolymer` entities ($S_O > 0$) have ambiguous assignment between `P` and `O`, checks integer splits $x \in [0, S_O]$ assigning $x$ entities to `P` and $S_O - x$ entities to `O` — **never double-counting the same entity into two buckets**.
   - Any supply infeasibility marks a BA1 conflict, blocks `PROVEN_BA1`, `(N1)`, and `(N2)`, and preserves independent complete `(N3)`.
2. **Independent Brute-Force Allocation Oracle Regression (Zero Dependency on Tested Criterion)**:
   - Exact **12,288-case** §222.2 grid across supplies `(1,1,0,0)`, `(1,2,0,0)`, `(2,1,1,1)` with $E,T \in 1..4$, subtypes $\in \{0,1,2,\text{None}\}$:
     - Exact feasible counts `148 / 204 / 662`, false conflicts `0 / 0 / 0`, infeasible definite rulings `0 / 0 / 0` (down from `8 / 8 / 116`).
   - Additional **4,096-case** ambiguous `knownOtherPolymer` `(0,1,0,0,S_O=1)` non-double-counting brute-force oracle (`0` false conflicts, `0` missed conflicts) and **1,024-case** `T=None` brute-force oracle (`0` false conflicts, `0` missed conflicts).
3. **Stream-Read Failure Byte Accounting Parity**:
   - Records `bytes_read_so_far += len(chunk)` before checking `_check_deadline`, preventing 0-byte under-reporting if a chunk returns right past the deadline.

---

## 2. Single-Shot Live Execution Protocol (ONLY After Codex #1 Offline Engineering Convergence)

1. Executed by AGY under direct user authorization (`2026-12-29T20:02:33Z`) + `AGENTS.md` Clash rules ONLY after Codex #1 confirms offline engineering convergence on `v4`.
2. Fresh empty directory `live_enrich56_v4_out/` (`0700 65534:65534`), single run as `nobody -I -B` (`CUDA_VISIBLE_DEVICES=""`), zero retry; immediately freeze output `0444 65534:65534`, parent dir `0555 65534:65534`, and external execution ledger `0444 0:0`.
