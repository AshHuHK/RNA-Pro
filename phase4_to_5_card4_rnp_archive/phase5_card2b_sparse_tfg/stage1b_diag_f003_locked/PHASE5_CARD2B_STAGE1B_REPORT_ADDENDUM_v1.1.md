# Phase 5 Card #2B Stage-1b — Archive Clarifications Addendum (v1.1)

> **Scope**: Independent archive clarifications to frozen `PHASE5_CARD2B_STAGE1B_REPORT.md` (`49b533b8...`, `0444`, retained unmodified) per Codex #1 §85 & Codex #2 §80. Does NOT alter Stage-1b conclusions, `stage1b_eval_report.json` (`85be3acd...`), or Stage-1 FAIL (`0d80ced6...`).

1. **Single-Interface `kept_denominator == 0` Denominator Clarification** (clarifying Report §3 L48):
   - Across the 4 arms (`Base_U`, `Clean_f010`, `Clean_f003`, `PermNull_f003`) × `40` all-5 sample slots × `100` native PR interface records per arm = **`400` expanded S5 `±2` interface records**:
     - `120` records (`30` per arm) have `kept_denominator == 0`;
     - Of those `120`, **`48`** records (`12 / 12 / 11 / 13` per arm) have `false_contacts > 0` (contributing false positives to pooled precision), while the remaining **`72`** records have `false_contacts == 0`.
2. **DockQ 3-Term Sum Residual Scope** (clarifying Report §1 L25):
   - Maximum `|DockQ - (fnat_term + irmsd_term + lrmsd_term)|` is **`8.81e-8`** across all `140` unique scored structures in `stage1b_eval_report.json` (`85be3acd`), and **`6.88e-8`** across the `32` overlapping Stage-1 selection records (`0d80ced6`).
3. **Fixed-Top1 Clean `Base_U` Raw vs `RelV2` Huber Loss** (clarifying Report §2 L37–38):
   - `63.01` is the 8-cell mean Huber loss of `Base_U` **post-`LocalRel v2`**; the exact matched **`Base_U` raw** 8-cell mean is **`62.92382`**, so `f0.003 raw199 (44.01923) - Base_U raw (62.92382) = -18.90459` (all `8/8` cells strictly below matched `Base_U` raw).
4. **S5 Close-Contact Set-Difference Bound** (per Codex #2 §80, clarifying Report §4 L91/95):
   - From `72` cumulative pairs new vs `Base_U_raw` and `4` cumulative pairs new vs `Clean_f003_raw`, set theory guarantees at least `68` of the `72` pairs were already present in `Clean_f003_raw`; the exact `68 + 4` partition holds by per-sample pair-set cross-check (Codex #1 §83). Future Stage-1c logs direct same-atom-pair set differences (`added / removed`) explicitly.
