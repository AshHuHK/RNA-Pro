# Phase 7 Card #8 — Stage III (`Gate 0A V1.7`) Bound Written Disclosure Erratum `v1.0`

> **BOUND FROZEN VERSION (100% UNMODIFIED)**: `Gate 0A V1.7` — `card8_gate0a_live_manifest_v1_7.json` (`1,946 B | 0444 0:0 | sha256 = 036e48a699a68f914f9744b821c1efe23d96b264807ff5b2eae013fbc3a70be9`) and its bound Annex `PHASE7_CARD8_GATE0A_EXECUTION_ANNEX_V1_7.md` (`10,366 B | 0444 0:0 | sha256 = a221bdb74e78485d458c7afd63d59cfc6d301d19fc082c729b249f83129c6a0e`), 4 frozen `v1_7` modules, 4 reused `v1_0` files, and `3×` cold-start `35/35` bit-exact offline UT receipts (`72e3aa5a005ff5e455d4ecac844ec863c08bed7baa235520e6e75343b7e4239c`). **ZERO bytes of any of the 13 frozen `V1.7` files are altered.**
> **PURPOSE**: Formally adopts `Codex #2 §261 #2–#4` operational definitions and evidence boundaries for HTTP body-read counters and response completeness, to be read jointly with `PHASE7_CARD8_GATE0A_EXECUTION_ANNEX_V1_7.md`.

---

## 1. Exact Operational Definitions of `V1.7` HTTP Body-Read Fields (Superseding Loose "Complete Body Read" Phrasing in `Annex V1.7 §1`)

1. **`n_summaries_bodies_read` (Operational Definition)**:
   - Counts summary HTTP attempts in which the bounded `resp.read(MAX_HTTP_RESPONSE_BYTES + 1)` call (`MAX_HTTP_RESPONSE_BYTES = 67,108,864 B`) **returned normally without raising an exception** (`body_read_status in {"READ_NONEMPTY", "READ_EMPTY"}`).
   - **Explicit Evidence Boundary (NOT a Proof of Whole-Response Wire Completeness)**:
     - **Cap-truncation case**: If an upstream response exceeds `MAX_HTTP_RESPONSE_BYTES` (e.g. `M + 2` bytes), bounded `read(M + 1)` returns normally (`READ_NONEMPTY`), so `n_summaries_bodies_read` increments by `1`, while `card8_gate0a_census_v1_7.py` immediately sets `truncated = True`, records `error_class = "RESPONSE_TRUNCATED_OVER_MAX_BYTES"`, and **rejects parsing before JSON decode** (`parsed_ok = False`, triggering `SASBDB = FAILED` and conservative `scattering_complete = False` on all in-frame entries — never `ABSENT`). Any future live report MUST explicitly disclose `truncated = True` events separately from untruncated reads.
     - **Bounded short-read case**: Under Python `http.client` (`read(amt)`), a bounded read returning normally without raising `IncompleteRead` does **not** by itself certify wire-level equality against a declared `Content-Length` header if a truncated prefix happens to be syntactically valid JSON (e.g. declared `3 B` returning `2 B` `[]`). Therefore `n_summaries_bodies_read` MUST be read strictly as **"normal-return count of bounded `read(M + 1)` calls"** — NEVER as a cryptographic or wire-level proof of whole-body completeness.

2. **Exact Five-Label `body_read_status` Taxonomy (Across Four Conceptual Event Classes)**:
   - `NOT_READ`: open/transport failed before HTTP headers (`status = None`), or an `HTTPError` (`404`/`503`/etc.) occurred where the body was not read.
   - `HEADERS_RECEIVED_READ_INTERRUPTED`: HTTP status/headers were received and `read()` raised an exception that provided **no measurable non-empty byte prefix** (`raw_bytes = 0`, `raw_sha256 = None`); **this means only that the raised exception exposed no measurable non-empty prefix and does NOT assert that zero wire bytes arrived**.
   - `PARTIAL_READ_INTERRUPTED`: HTTP status/headers were received and `read()` raised an exception explicitly carrying a non-empty `bytes`/`bytearray` `.partial` prefix (`raw_bytes = len(partial)`, `raw_sha256 = sha256(partial)`, zero raw text stored).
   - `READ_NONEMPTY` / `READ_EMPTY`: bounded `read(M + 1)` returned normally without raising (`len(raw) > 0` or `len(raw) == 0`; may still have `truncated = True` when `len(raw) > MAX_HTTP_RESPONSE_BYTES`).

3. **`response_body_sha256_list` Semantics**:
   - Collects all valid 64-hex `raw_sha256` digests emitted in `t_log`, which **may include measurable partial-read prefix digests (`PARTIAL_READ_INTERRUPTED`) as well as cap-truncated digests (`truncated = True`)**. Accordingly, `len(response_body_sha256_list)` MUST NEVER be used to infer the count of complete, untruncated bodies.

---

## 2. Unresolved / Incomplete Handling & Scope Continuity

- Any observed cap-truncation (`truncated = True`), `Content-Length` contradiction, transport/read interruption, schema/join-field failure, or unverified key coverage remains **unresolved / incomplete** (`scattering_complete = False` or `localization_complete = False`, as applicable). Syntactic JSON parseability, `HTTP 200`, or presence of a response digest **never** by itself supports `ABSENT`, closed `G` bounds, or complete coverage.
- All automated `E2` scattering `ABSENT` counts, `G` bounds, and routing decisions remain strictly conditioned on verified-complete, schema-checked retrieval of the declared scope (`A ∪ B` in `SASBDB` + in-frame `EuropePMC` `SAXS|SANS|SASBDB` screening), never extrapolated to whole-database absence or unlinked/unmodeled entries.
- Historical `Rfam` coverage remains restricted to actually assessed entries; `V1.3`'s single failed run consumed `live_gate0a_v1_3_lock` once (`0` window observations confined to that run); all subsequent AGY-disclosed auxiliary contacts (`probe_v2`–`v6`) remain accounted separately; automated metadata candidates remain `unresolved` with downstream model execution `UNEXECUTED`.
