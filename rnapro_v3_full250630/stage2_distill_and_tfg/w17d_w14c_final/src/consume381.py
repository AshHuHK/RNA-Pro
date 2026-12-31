"""W14c-v3 (W17c) student and CPU worker admission, deterministic policy, zero-leak external ban
cross-attestation, externally anchored positive template snapshot (binding actual loaded chain
cache PKL bytes with zero-TOCTOU deserialization + per-version local mmCIF first-revision date),
and recomputed RNet2 residual ratio verification.
ZERO `assert` statements (`python -O` resilient).
"""
from __future__ import annotations
import os, sys, re, hashlib, math, json, pickle, time, datetime as dt
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
# Fix 3: negative digit lookahead (?![0-9]) keeps 100% blocking of Rfam 15.1 while admitting w16_rfam15_10k*!
forbidden = re.compile(
    r'(?:d[_-]?2025h2|2025h2|[/_]e[=_-]?2026(?:[/_.-]|$)|sealed[_-]?71|lockbox|mc[_-]?blindtest|'
    r'rfam[\s_/-]*15[._]1(?![0-9])|sharc|tb[_-]?seq|banned|ban_future|banlist|ban_list|exclusion_ids|'
    r'/rfm_v4_full_export/|/rfm_v4_runs/full/|/perchain_rna_tbm_v2/)',
    re.I,
)


def blocked(path):
    return forbidden.search(path) or forbidden.search(os.path.realpath(path))


def touch(path, write=False):
    if not isinstance(path, (bytes, str, os.PathLike)):
        return
    p = os.fsdecode(path)
    if blocked(p):
        raise PermissionError('out-of-scope input denied before read')
    if write:
        if p == '/dev/null' or p.startswith(('/dev/nvidia', '/dev/shm/', '/dev/pts/')):
            return
        real = Path(p).resolve()
        if not real.is_relative_to(ROOT):
            raise PermissionError('write outside debug area: ' + str(real))


def guard(event, args):
    if event == 'open':
        touch(args[0], bool(args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)))
    elif event in ('os.remove', 'os.rmdir', 'os.mkdir', 'os.truncate', 'os.chmod', 'os.utime'):
        touch(args[0], True)
    elif event == 'os.rename':
        touch(args[0], True)
        touch(args[1], True)
    elif event in ('os.listdir', 'os.scandir'):
        touch(args[0])


sys.addaudithook(guard)

import stage2_s2fix369_core as core
import w14c_authority as authz
import numpy as np

need = authz.require
checked = authz.verified
PRE = authz.PRE
HIST = authz.V / 'sched_v3_cli_smoke'
DBG = core.DEBUG_MARKER
RT = Path('/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset')
CUTOFF = dt.date.fromisoformat(core.GLOBAL_CUTOFF_DATE)
DATE_SHA = authz.PIN_PUBLIC_DATES_SHA
OBSOLETE_SHA = authz.PIN_OBSOLETE_MAP_SHA
TEMPLATE_DATE_POLICY = 'public_dates_mmcif_first_rev_and_anchored_cache_pkl_Q-60d_no_self'
TEMPLATE_SNAPSHOT_SCHEMA = authz.PIN_TEMPLATE_SNAPSHOT_SCHEMA
TEMPLATE_PARSER_VERSION = authz.PIN_TEMPLATE_PARSER_VERSION
BAN_ATTESTATION_SCHEMA = 'ban_cross_attestation_250630_v1'
BAN_PARSE_RULE = "p2_assembly_dataset._parse_strict_iso_date on dict['release_date'] or str, keep rd <= cutoff_date, strip().lower()"
BAN_NORM_RULE = "strip().lower() unique sorted joined by '\\n' with trailing '\\n', UTF-8 SHA-256"
_FORBIDDEN_BAN_KEYS = frozenset({'banned_pdb_ids', 'ban_list', 'ban_ids', 'excluded_pdbs', 'exclusion_ids', 'pdb_ids'})
_HEX64_LOWER = re.compile(r'^[0-9a-f]{64}$')
_PDB4_LOWER = re.compile(r'^[0-9a-z]{4}$')
_ISO_DATE = re.compile(r'^\d{4}-\d{2}-\d{2}$')
_UNSET = object()

WEIGHTS = dict(real_pdb=1., rfam15=.7, tier1_tfg=.8, onehop=.5)
DIST = ('rfam15', 'tier1_tfg')
digest = core.canonical_json_sha256


def _require_lower_hex64(val, label):
    need(isinstance(val, str) and bool(_HEX64_LOWER.fullmatch(val)), 'invalid lowercase hex64: ' + label)
    return val


def day(value):
    need(isinstance(value, str) and bool(_ISO_DATE.fullmatch(value)), 'public date')
    d = dt.date.fromisoformat(value)
    need(d.isoformat() == value and d <= CUTOFF, 'public date')
    return d


def resolve_plan(sl, cfg):
    need(cfg.get('enable_rna_msa') is True, 'global_off not authorized')
    sk = sl.get('source_kind')
    need(sk in WEIGHTS, 'source_kind')
    force = sl.get('force_rna_msa')
    need(force is None or force is True, 'unsigned force_rna_msa')
    if sk == 'onehop':
        need(force is None, 'onehop force_rna_msa')
        out = (False, 'onehop_rna_off')
    elif sl.get('msa_off_approved') is True:
        need(sk == 'tier1_tfg' and sl.get('msa_off_approval_sha256') == authz.OFF and force is None, 'msa_off_approval_sha256')
        off = core.strict_json_loads(checked(authz.V / (PRE + 'tfg_msa_off_approval.json'), authz.OFF))
        need(off['scope'] == sk and off[DBG] is True and off['msa_off_authorized'] is True and sl['rna_msa_chains'] == [], 'OFF scope')
        out = (False, 'signed_msa_off')
    else:
        need(sl.get('msa_off_approved', False) is False and sl.get('msa_off_approval_sha256') in ('', None), 'unauthorized MSA policy')
        if sk in DIST:
            chains = sl.get('rna_msa_chains')
            need(isinstance(chains, list) and len(chains) == sl.get('n_rna_chains') and len(chains) > 0, 'missing signed rna_msa_chains')
            for i, ch in enumerate(chains):
                need(core.require_int(ch.get('chain_idx'), lo=0, name='chain_idx') == i, 'MSA chain order')
                for k in ('seq_sha256', 'a3m_sha256'):
                    core.require_hex64(ch.get(k), name=k)
                p = Path(ch['a3m_path'])
                root = (core.W4_DIR / 'rfam15_a3m' if sk == 'rfam15' else authz.W15.parent / 'a3m')
                need(p.parent == root and p.resolve() == p and p.suffix == '.a3m', 'unapproved chain path')
            out = (force, 'distilled_signed_a3m')
        else:
            out = (force, 'rna_msa_sequence357')
    need(sl['msa_source'] == out[1], 'msa_source')
    return out


def slot_checks(s, cfg):
    sk = s['source_kind']
    need(sk in WEIGHTS, 'source_kind')
    aux = sk == 'onehop'
    need(s['stream'] == ('onehop' if aux else 'main') and (s['domain'] == 'ONEHOP_RBP') == aux, 'slot stream')
    for key in ('source_weight', 'conf_weight'):
        val = core.require_real(s[key], 0., 1., name=key)
        need(val.hex() == s[key + '_hex'] and (val > 0 or key == 'conf_weight'), key + ' hex')
    need(float(s['source_weight']).hex() == WEIGHTS[sk].hex(), 'source_weight by source_kind')
    need(sk in DIST or s['conf_weight'] == 1., 'real confidence')
    core.require_hex64(s['pkl_sha256'], name='pkl_sha256')
    day(s['release_date'])
    pid = s['pdb_id']
    key = 'tier1_' + s['source_hint_id'].lower() if sk == 'tier1_tfg' else ('OFF' if aux else pid)
    need(s['rfm_key'] == key, 'rfm_key mismatch')
    route = s['rfm_route']
    if sk in DIST:
        need(s['domain'] == 'RNA' and pid.startswith('rfam15_' if sk == 'rfam15' else 'tfg_' + s['source_hint_id'].lower() + '_'), 'distilled identity')
        layout = core.require_int(s['layout_len'], lo=1, name='layout_len')
        need((route, s['rfm_view'], layout) == core.classify_rfm_route_and_view([layout]), 'distilled layout')
    elif aux:
        need(route == 'OFF' and s['rfm_view'] == 'OFF', 'onehop route')
    else:
        need(route == 'OFF' or route == 'fold' + str(s['fold']), 'OOF route')
    resolve_plan(s, cfg)
    tag = 'rnapro_v3_stage2_s2fix369_2|STAGE2_DEBUG_SMOKE|' + ('aux' if aux else 'slot') + str(s['slot_idx']) + '|' + pid
    need(s['slot_seed_tag'] == tag, 'slot_seed_tag')
    for k in ('trunk', 'diff'):
        need(s[k + '_seed'] == int.from_bytes(hashlib.sha256((tag + '|' + k).encode()).digest()[:4], 'little'), k + '_seed')


def verify_schedule(obj, src, steps, shas, authority):
    stats = obj['stats']
    main, aux = obj['slots'], obj['onehop_slots']
    all_slots = main + aux
    need(all(x.get(DBG) is True for x in (obj, src, stats)), 'debug-only schedule')
    need(src['stage'] == 'STAGE2_DEBUG_SMOKE' and src['seed'] == 20261231 and src['global_cutoff_date'] == core.GLOBAL_CUTOFF_DATE, 'source policy')
    prov = src['real_pdb_provenance']
    for k in ('order', 'schedule', 'sorted', 'source', 'sha256sums'):
        need(prov['freeze_' + k + '_sha256'] == getattr(core, 'FREEZE02_' + k.upper() + '_SHA'), 'freeze_' + k + '_sha256')
    need(prov['verified_pkl_bytes'] is True and prov['freeze_dir'] == str(core.FREEZE02_DIR), 'freeze02 policy')
    need(digest(src) == digest(stats['source']), 'embedded source')
    need(stats['source_weights'] == WEIGHTS and stats['source_weights_hex'] == {k: v.hex() for k, v in WEIGHTS.items()}, 'source_weights')
    need(list(steps) == list(range(1, len(steps) + 1)), 'step_order')
    nm = stats['main_per_rank']
    nw = stats['world_size']
    need(nw == 2 and len(main) == len(steps) * nm * nw, 'main slot count')
    need((len(main), len(aux), len(all_slots)) == (stats['n_main_slots'], stats['n_onehop_slots'], stats['n_total_slots']), 'schedule cardinality')
    for row in steps.values():
        need(row['main_per_rank'] == nm and row['n_cycle'] in (2, 3, 4), 'step counts/n_cycle')
    for i, s in enumerate(all_slots):
        need(i == s['slot_idx'], 'contiguous slot_idx')
        slot_checks(s, dict(enable_rna_msa=True))
        is_aux = i >= len(main)
        need(is_aux == (s['stream'] == 'onehop') == (s['local_mi'] == nm), 'main/onehop stream')
        mi = nw * nm + s['rank_owner'] if is_aux else s['rank_owner'] * nm + s['local_mi']
        need(s['mi'] == mi and (is_aux or i == (s['step'] - 1) * nw * nm + mi), 'mi order')
        need(s['n_cycle'] == steps[s['step']]['n_cycle'], 'slot n_cycle')
    naux = 0
    for st, row in steps.items():
        ss = [s for s in all_slots if s['step'] == st]
        need(row['source_counts'] == dict(Counter(x['source_kind'] for x in ss)), 'step source_counts')
        for s in ss:
            if s['stream'] == 'onehop':
                need(s['slot_idx'] == len(main) + naux, 'aux order')
                naux += 1
        total = math.fsum(s['slot_loss_multiplier_raw'] for s in ss)
        need(float(row['slot_loss_multiplier_sum_raw']).hex() == total.hex() == row['slot_loss_multiplier_sum_hex'], 'step multiplier sum')
    counts = Counter(s['source_kind'] for s in all_slots)
    need(stats['source_counts'] == dict(counts) and stats['actual_ratios_display'] == {k: round(v / len(all_slots), 5) for k, v in counts.items()}, 'schedule source mix')
    need(stats['tfg_tier_counts'] == dict(Counter(s['tfg_tier'] for s in main if s['source_kind'] == 'tier1_tfg')), 'tier counts')
    if authority is None or authority.get('profile') == 'legacy':
        need(authority is None or digest(authority) == digest(authz.legacy()), 'historical profile')
        need(shas == authz.LEGACY, 'historical three-file authority')
    else:
        need(digest(authority) == digest(authz.step2()) and src['authority_sha256'] == authority['authority_sha256'], 'student authority')
        check_envelope(obj)
        from build_stage2_mixed_schedule_v3 import replay_schedule
        proper = replay_schedule(authority, stats, src)
        need(digest([main, aux, list(steps.values())]) == digest(list(proper)), 'independent ordered schedule replay')
    return True


def check_envelope(obj):
    need(
        obj['contract_version'] == core.CONTRACT_VERSION and obj['package_edition'] == core.PACKAGE_EDITION
        and obj['schedule_version'] == 'rnapro_v3_stage2_mixed_s2fix369_2' and obj[DBG] is True,
        'schedule version',
    )
    need(set(obj) == {'contract_version', 'package_edition', 'schedule_version', DBG, 'stats', 'slots', 'onehop_slots'}, 'schedule schema')


def worker_binding(schedule_dir, verified_tuple, auth):
    shas = verified_tuple[4]
    return dict(
        schedule_dir=str(schedule_dir), authority_sha256=auth['authority_sha256'],
        schedule=shas['tape_sha256'], source=shas['source_sha256'], steps=shas['steps_sha256'],
    )


def authorized_slots(cfg):
    binding = cfg.get('student_schedule')
    if binding is None:
        auth = authz.legacy()
        obj = core.strict_json_loads(checked(HIST / (PRE + 'stage2_schedule.json'), authz.LEGACY['schedule']))
        for k, suffix in [('steps', 'stage2_steps.jsonl'), ('source', 'source.json')]:
            checked(HIST / (PRE + suffix), authz.LEGACY[k])
    else:
        auth = authz.step2()
        need(binding['authority_sha256'] == auth['authority_sha256'], 'worker authority')
        from build_stage2_mixed_schedule_v3 import replay_schedule_for_worker
        root = Path(binding['schedule_dir'])
        authz.output_dir(root)
        obj = core.strict_json_loads(checked(root / (PRE + 'stage2_schedule.json'), binding['schedule']))
        src = core.strict_json_loads(checked(root / (PRE + 'source.json'), binding['source']))
        steps = [core.strict_json_loads(l) for l in checked(root / (PRE + 'stage2_steps.jsonl'), binding['steps']).splitlines()]
        check_envelope(obj)
        need(obj['stats']['source_json_sha256'] == binding['source'], 'worker source document')
        expected = replay_schedule_for_worker(auth, obj['stats'], src)
        need(digest(list(expected)) == digest([obj['slots'], obj['onehop_slots'], steps]), 'worker independent replay')
    return auth, {x['slot_idx']: digest(x) for x in obj['slots'] + obj['onehop_slots']}, teacher_rows(obj, auth)


def check_cfg(cfg):
    for k in ('enable_rna_msa', 'use_rfm', 'use_rnet2', 'rnp_interface_safe_crop'):
        need(cfg.get(k) is True, 'global_off ' + k)
    need(not cfg.get('allow_custom_rna_msa_index') and not cfg.get('enable_tbm'), 'unapproved worker options')
    for key in ('rna_msa_drop_prob', 'rfm_drop_prob', 'rfm_corrupt_prob', 'rnet2_drop_prob'):
        core.require_real(cfg[key], 0., 1., name=key)
    for k, p, s in [
        ('rna_msa_index_json', core.PHASE0 / 'stage0_shards/rna_msa_sequence357.json', core.EXPECTED_MSA357_SHA256),
        ('rfm_oof_bindings', core.OOF6107_BINDINGS_PATH, core.EXPECTED_OOF6107_BINDINGS_SHA256),
        ('folds_jsonl', core.FREEZE02_DIR / 'folds.jsonl', core.FREEZE02_FOLDS_SHA),
        ('rfm_stage2_full_bindings', core.DEFAULT_W12_BINDINGS_PATH, core.EXPECTED_W12_BINDINGS_SHA256),
    ]:
        need(Path(cfg[k]) == p, 'unapproved path ' + k)
        checked(p, s)
    need(list(map(str, cfg['rnet2_search_dirs'])) == list(core.PINNED_RNET2_DIR_ANCHORS), 'RNet2 sources')
    need(cfg.get('expected_rfm_stage2_bindings_sha256', core.EXPECTED_W12_BINDINGS_SHA256) == core.EXPECTED_W12_BINDINGS_SHA256, 'W12 digest')
    # Fix 2: worker cfg MUST explicitly carry the pinned external zero-leak ban cross-attestation!
    raw_ba_p = cfg.get('ban_attestation_json')
    raw_ba_sha = cfg.get('expected_ban_attestation_sha256')
    need(raw_ba_p is not None and str(raw_ba_p).strip() != '', 'missing ban_attestation_json in worker cfg')
    _require_lower_hex64(raw_ba_sha, 'expected_ban_attestation_sha256')
    ba_path = Path(raw_ba_p)
    need(ba_path.is_absolute() and ba_path.resolve() == ba_path and ba_path == authz.PIN_BAN_ATTESTATION_PATH,
         'unapproved ban_attestation_json in worker cfg')
    need(raw_ba_sha == authz.PIN_BAN_ATTESTATION_SHA, 'unapproved expected_ban_attestation_sha256 in worker cfg')
    # W17c (NEXT389 #1): worker cfg MUST explicitly carry the pinned external positive template snapshot!
    raw_ts_p = cfg.get('template_snapshot_json')
    raw_ts_sha = cfg.get('expected_template_snapshot_sha256')
    need(raw_ts_p is not None and str(raw_ts_p).strip() != '', 'missing template_snapshot_json in worker cfg')
    _require_lower_hex64(raw_ts_sha, 'expected_template_snapshot_sha256')
    ts_path = Path(raw_ts_p)
    need(ts_path.is_absolute() and ts_path.resolve() == ts_path and ts_path == authz.PIN_TEMPLATE_SNAPSHOT_PATH,
         'unapproved template_snapshot_json in worker cfg')
    need(raw_ts_sha == authz.PIN_TEMPLATE_SNAPSHOT_SHA, 'unapproved expected_template_snapshot_sha256 in worker cfg')
    # W17d (NEXT391): worker cfg MUST carry an authorized matched (crop_size, full_max_tokens) pair!
    authz.verify_student_debug_size(
        {'allowed_student_debug_sizes': authz.ALLOWED_STUDENT_DEBUG_SIZES},
        cfg.get('crop_size'),
        cfg.get('full_max_tokens'),
    )


def compute_public_id_digests(public_ok_map):
    """Compute canonical valid_id_set_sha256 and valid_id_date_pairs_sha256 from filtered public dates."""
    keys = sorted(public_ok_map.keys())
    for k in keys:
        need(isinstance(k, str) and k == k.strip().lower() and bool(k), 'noncanonical key in public_ok_map: ' + repr(k))
    id_set_sha = hashlib.sha256(('\n'.join(keys) + '\n').encode('utf-8')).hexdigest()
    pairs_sha = hashlib.sha256(
        ('\n'.join(f'{k}\t{public_ok_map[k].isoformat()}' for k in keys) + '\n').encode('utf-8')
    ).hexdigest()
    return len(keys), id_set_sha, pairs_sha


def verify_ban_cross_attestation(
    attestation_json,
    expected_attestation_sha256,
    public_ok_map,
    *,
    actual_public_dates_sha256,
    expected_ban_normalized_sha256=authz.PIN_BAN_NORM_SHA,
    expected_ban_count=authz.PIN_BAN_COUNT,
    expected_public_dates_sha256=DATE_SHA,
    require_pinned_default=True,
):
    """Verify external zero-leak ban cross-attestation BEFORE any template fetch (closes NEXT383 #2)."""
    need(attestation_json is not None and str(attestation_json).strip() != '', 'missing ban_attestation_json')
    exp_att_sha = _require_lower_hex64(expected_attestation_sha256, 'expected_ban_attestation_sha256')
    exp_ban_sha = _require_lower_hex64(expected_ban_normalized_sha256, 'expected_ban_normalized_sha256')
    exp_pub_sha = _require_lower_hex64(expected_public_dates_sha256, 'expected_public_dates_sha256')
    act_pub_sha = _require_lower_hex64(actual_public_dates_sha256, 'actual_public_dates_sha256')
    need(type(expected_ban_count) is int and expected_ban_count > 0, 'expected_ban_count')

    p = Path(attestation_json)
    need(p.is_absolute() and p.resolve() == p and p.is_file(), 'missing or noncanonical ban_attestation_json')
    need(not blocked(str(p)), 'blocked ban_attestation_json path')
    if require_pinned_default:
        need(p == authz.PIN_BAN_ATTESTATION_PATH and exp_att_sha == authz.PIN_BAN_ATTESTATION_SHA,
             'forged or unpinned ban cross-attestation anchor')

    raw = p.read_bytes()
    actual_att_sha = hashlib.sha256(raw).hexdigest()
    need(actual_att_sha == exp_att_sha, 'ban_attestation_json SHA-256 mismatch')

    doc = core.strict_json_loads(raw)
    need(isinstance(doc, dict), 'ban_attestation must be JSON object')
    for bad_k in _FORBIDDEN_BAN_KEYS:
        need(bad_k not in doc, 'forbidden raw ban field in attestation: ' + bad_k)
    need(doc.get('schema_version') == BAN_ATTESTATION_SCHEMA, 'ban_attestation schema_version mismatch')
    need(doc.get('cutoff_date') == core.GLOBAL_CUTOFF_DATE, 'ban_attestation cutoff_date mismatch')
    need(doc.get('parse_rule') == BAN_PARSE_RULE, 'ban_attestation parse_rule mismatch')
    need(doc.get('ban_normalization_rule') == BAN_NORM_RULE, 'ban_attestation ban_normalization_rule mismatch')
    need(doc.get('contains_any_banned_pdb_id_plaintext') is False, 'ban_attestation plaintext disclosure flag')

    doc_ban_sha = _require_lower_hex64(doc.get('expected_ban_normalized_sha256'), 'attestation.expected_ban_normalized_sha256')
    need(doc_ban_sha == exp_ban_sha, 'ban_attestation expected_ban_normalized_sha256 mismatch')
    need(type(doc.get('ban_count')) is int and doc['ban_count'] == expected_ban_count, 'ban_attestation ban_count mismatch')

    doc_pub_sha = _require_lower_hex64(doc.get('public_dates_sha256'), 'attestation.public_dates_sha256')
    need(doc_pub_sha == exp_pub_sha == act_pub_sha, 'ban_attestation public_dates_sha256 mismatch')

    need(type(doc.get('intersection_count')) is int and doc['intersection_count'] == 0, 'ban_attestation non-empty intersection')
    need(doc.get('zero_intersection') is True, 'ban_attestation zero_intersection must be True')

    live_count, live_id_set_sha, live_pairs_sha = compute_public_id_digests(public_ok_map)
    doc_id_set_sha = _require_lower_hex64(doc.get('valid_id_set_sha256'), 'attestation.valid_id_set_sha256')
    doc_pairs_sha = _require_lower_hex64(doc.get('valid_id_date_pairs_sha256'), 'attestation.valid_id_date_pairs_sha256')
    need(type(doc.get('valid_id_count')) is int and doc['valid_id_count'] == live_count, 'ban_attestation valid_id_count mismatch')
    need(doc_id_set_sha == live_id_set_sha, 'ban_attestation valid_id_set_sha256 mismatch')
    need(doc_pairs_sha == live_pairs_sha, 'ban_attestation valid_id_date_pairs_sha256 mismatch')

    return {
        'schema_version': doc['schema_version'],
        'attestation_path': str(p),
        'attestation_sha256': actual_att_sha,
        'expected_ban_normalized_sha256': doc_ban_sha,
        'ban_count': int(doc['ban_count']),
        'public_dates_sha256': doc_pub_sha,
        'cutoff_date': doc['cutoff_date'],
        'valid_id_count': live_count,
        'valid_id_set_sha256': live_id_set_sha,
        'valid_id_date_pairs_sha256': live_pairs_sha,
        'intersection_count': 0,
        'zero_intersection': True,
        'contains_any_banned_pdb_id_plaintext': False,
    }


def parse_mmcif_first_revision_and_sha(cif_path: Path):
    """Strictly parse local mmCIF `_entry.id`, earliest `_pdbx_audit_revision_history.revision_date`, and full SHA-256."""
    import gemmi
    p = Path(cif_path)
    need(p.is_absolute() and p.resolve() == p and p.is_file(), 'missing local template mmCIF: ' + str(p))
    raw = p.read_bytes()
    cif_sha = hashlib.sha256(raw).hexdigest()
    idx = raw.find(b'\nloop_\n_atom_site.')
    if idx != -1 and b'_pdbx_audit_revision_history' in raw[:idx]:
        doc = gemmi.cif.read_string(raw[:idx].decode('utf-8', errors='strict'))
    else:
        doc = gemmi.cif.read_string(raw.decode('utf-8', errors='strict'))
    blk = doc.sole_block()
    entry_raw = blk.find_value('_entry.id')
    need(entry_raw is not None, 'mmCIF missing _entry.id: ' + str(p))
    entry_id = str(entry_raw).strip().strip("'\"").lower()
    need(bool(_PDB4_LOWER.fullmatch(entry_id)), 'mmCIF invalid _entry.id: ' + repr(entry_id))
    rev_vals = list(blk.find_values('_pdbx_audit_revision_history.revision_date'))
    parsed_dates = []
    for rv in rev_vals:
        s = str(rv).strip().strip("'\"")
        if _ISO_DATE.fullmatch(s):
            d = dt.date.fromisoformat(s)
            need(d.isoformat() == s, 'invalid revision_date in mmCIF: ' + s)
            parsed_dates.append(d)
    need(len(parsed_dates) > 0, 'mmCIF missing _pdbx_audit_revision_history.revision_date: ' + str(p))
    first_rev = min(parsed_dates)
    return {
        'entry_id': entry_id,
        'first_revision_date': first_rev,
        'mmcif_sha256': cif_sha,
        'mmcif_path': str(p),
    }


def _verify_historical_equivalence_proof(pdb, cache_d, ver, proof, obsolete_map):
    """Verify optional external proof that a superseded predecessor was publicly equivalent on `cache_d`."""
    need(isinstance(proof, dict), 'invalid historical equivalence proof')
    need(proof.get('current_pdb_id') == pdb, 'equivalence proof current_pdb_id mismatch')
    need(_require_lower_hex64(proof.get('current_mmcif_sha256'), 'proof.current_mmcif_sha256') == ver['mmcif_sha256'],
         'equivalence proof current_mmcif_sha256 mismatch')
    pred = proof.get('predecessor_pdb_id')
    need(isinstance(pred, str) and bool(_PDB4_LOWER.fullmatch(pred)) and pred != pdb, 'equivalence proof predecessor_pdb_id')
    need(obsolete_map.get(pred) == pdb, 'equivalence proof predecessor not mapped to current pdb in obsolete_map')
    pred_d = day(proof.get('predecessor_initial_release_date', ''))
    need(pred_d == cache_d and pred_d <= CUTOFF, 'equivalence proof predecessor date mismatch')
    need(proof.get('equivalent_content_verified') is True, 'equivalence proof not verified')
    _require_lower_hex64(proof.get('equivalence_proof_sha256'), 'proof.equivalence_proof_sha256')
    return True


def verify_template_snapshot(
    snapshot_json,
    expected_snapshot_sha256,
    public_ok_map,
    obsolete_map,
    *,
    actual_public_dates_sha256,
    actual_obsolete_map_sha256,
    actual_ban_attestation_sha256,
    expected_parser_version=TEMPLATE_PARSER_VERSION,
    require_pinned_default=True,
):
    """Verify externally anchored positive template snapshot binding entry_id, case-sensitive chain_id,
    mmcif_sha256, cache_pkl_sha256, first_revision_date, and parser_version (closes NEXT389 #1)."""
    need(snapshot_json is not None and str(snapshot_json).strip() != '', 'missing template_snapshot_json')
    exp_sha = _require_lower_hex64(expected_snapshot_sha256, 'expected_template_snapshot_sha256')
    p = Path(snapshot_json)
    need(p.is_absolute() and p.resolve() == p and p.is_file(), 'missing or noncanonical template_snapshot_json')
    need(not blocked(str(p)), 'blocked template_snapshot_json path')
    if require_pinned_default:
        need(p == authz.PIN_TEMPLATE_SNAPSHOT_PATH and exp_sha == authz.PIN_TEMPLATE_SNAPSHOT_SHA,
             'forged or unpinned template_snapshot anchor')

    raw = p.read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    need(actual_sha == exp_sha, 'template_snapshot_json SHA-256 mismatch')

    doc = core.strict_json_loads(raw)
    need(isinstance(doc, dict), 'template_snapshot must be JSON object')
    need(doc.get('schema_version') == TEMPLATE_SNAPSHOT_SCHEMA, 'template_snapshot schema_version mismatch')
    need(doc.get(DBG) is True and doc.get('production_authorized') is False, 'template_snapshot debug scope mismatch')
    need(doc.get('cutoff_date') == core.GLOBAL_CUTOFF_DATE, 'template_snapshot cutoff_date mismatch')
    need(doc.get('parser_version') == expected_parser_version, 'template_snapshot parser_version mismatch')
    need(doc.get('public_dates_sha256') == actual_public_dates_sha256, 'template_snapshot public_dates_sha256 mismatch')
    need(doc.get('obsolete_map_sha256') == actual_obsolete_map_sha256, 'template_snapshot obsolete_map_sha256 mismatch')
    need(doc.get('ban_attestation_sha256') == actual_ban_attestation_sha256, 'template_snapshot ban_attestation_sha256 mismatch')

    raw_eq = doc.get('historical_equivalence_proofs')
    need(isinstance(raw_eq, dict), 'template_snapshot historical_equivalence_proofs must be object')
    eq_proofs = dict(raw_eq)

    entries = doc.get('entries')
    need(isinstance(entries, dict) and len(entries) > 0, 'template_snapshot entries must be non-empty object')
    need(type(doc.get('n_entries')) is int and doc['n_entries'] == len(entries), 'template_snapshot n_entries mismatch')
    if require_pinned_default:
        need(len(entries) == authz.PIN_TEMPLATE_SNAPSHOT_N_ENTRIES, 'template_snapshot entry count drift')

    verified_entries = {}
    for dom_key, ent in entries.items():
        need(isinstance(dom_key, str) and '_' in dom_key and isinstance(ent, dict), 'invalid template_snapshot entry: ' + repr(dom_key))
        pdb = ent.get('entry_id')
        ch = ent.get('chain_id')
        need(isinstance(pdb, str) and pdb == pdb.strip().lower() and bool(_PDB4_LOWER.fullmatch(pdb)),
             'template_snapshot invalid entry_id: ' + repr(pdb))
        need(isinstance(ch, str) and ch == ch.strip() and bool(ch), 'template_snapshot invalid chain_id: ' + repr(ch))
        expected_dom = f'{pdb}_{ch}'
        need(dom_key == expected_dom and ent.get('domain') == expected_dom,
             f'template_snapshot case-sensitive domain mismatch: key={dom_key!r} domain={ent.get("domain")!r} expected={expected_dom!r}')
        need(pdb not in obsolete_map, 'template_snapshot obsolete entry_id: ' + pdb)
        need(pdb in public_ok_map, 'template_snapshot entry_id not in public allow-list: ' + pdb)

        _require_lower_hex64(ent.get('cache_pkl_sha256'), f'snapshot.cache_pkl_sha256({dom_key})')
        _require_lower_hex64(ent.get('mmcif_sha256'), f'snapshot.mmcif_sha256({dom_key})')
        need(type(ent.get('cache_pkl_bytes')) is int and ent['cache_pkl_bytes'] > 0,
             f'snapshot.cache_pkl_bytes invalid ({dom_key})')

        cache_d = day(ent.get('cache_release_date', ''))
        need(cache_d == public_ok_map[pdb], f'snapshot cache_release_date mismatch ({dom_key})')
        first_rev_d = day(ent.get('mmcif_first_revision_date', ''))
        eff_d = day(ent.get('effective_release_date', ''))
        day(ent.get('pkl_header_release_date', ''))

        if cache_d < first_rev_d and pdb in eq_proofs:
            _verify_historical_equivalence_proof(
                pdb, cache_d, {'mmcif_sha256': ent['mmcif_sha256'], 'first_revision_date': first_rev_d},
                eq_proofs[pdb], obsolete_map,
            )
            need(eff_d == cache_d and ent.get('date_rule') == 'verified_historical_predecessor_proof',
                 f'snapshot equivalence date mismatch ({dom_key})')
        else:
            exp_eff = max(cache_d, first_rev_d)
            exp_rule = 'max_cache_and_mmcif_first_revision' if cache_d < first_rev_d else 'cache_ge_mmcif_first_revision'
            need(eff_d == exp_eff and ent.get('date_rule') == exp_rule,
                 f'snapshot effective_release_date/rule mismatch ({dom_key})')

        pkl_chains = ent.get('pkl_chain_ids')
        need(isinstance(pkl_chains, list) and all(isinstance(x, str) and x for x in pkl_chains) and ch in pkl_chains,
             f'snapshot pkl_chain_ids missing exact chain_id ({dom_key})')
        need(ent.get('parser_version') == expected_parser_version, f'snapshot entry parser_version mismatch ({dom_key})')

        exp_ent_sha = _require_lower_hex64(ent.get('snapshot_entry_sha256'), f'snapshot_entry_sha256({dom_key})')
        recomp_ent_sha = digest({k: v for k, v in ent.items() if k != 'snapshot_entry_sha256'})
        need(exp_ent_sha == recomp_ent_sha, f'snapshot_entry_sha256 mismatch ({dom_key})')
        verified_entries[dom_key] = dict(ent)

    return {
        'snapshot_path': str(p),
        'snapshot_sha256': actual_sha,
        'schema_version': doc['schema_version'],
        'parser_version': doc['parser_version'],
        'n_entries': len(verified_entries),
        'historical_equivalence_proofs': eq_proofs,
        'entries': verified_entries,
    }


class PublicDates:
    """Verified pre-cutoff public allow-list + zero-leak external ban cross-attestation
    + externally anchored positive template snapshot (binding cache PKL & mmCIF digests)."""
    def __init__(
        self,
        tf=None,
        *,
        ban_attestation_json=_UNSET,
        expected_ban_attestation_sha256=_UNSET,
        template_snapshot_json=_UNSET,
        expected_template_snapshot_sha256=_UNSET,
        mmcif_dir=None,
        template_cache_dir=None,
        release_dates_path=None,
        expected_dates_sha256=DATE_SHA,
        obsolete_pdbs_path=None,
        expected_obsolete_sha256=OBSOLETE_SHA,
        expected_ban_normalized_sha256=authz.PIN_BAN_NORM_SHA,
        expected_ban_count=authz.PIN_BAN_COUNT,
        expected_parser_version=TEMPLATE_PARSER_VERSION,
        historical_equivalence_proofs=None,
        require_pinned_default=True,
    ):
        from p2_assembly_dataset import _parse_strict_iso_date
        if ban_attestation_json is _UNSET and expected_ban_attestation_sha256 is _UNSET:
            ban_attestation_json = authz.PIN_BAN_ATTESTATION_PATH
            expected_ban_attestation_sha256 = authz.PIN_BAN_ATTESTATION_SHA
        else:
            need(ban_attestation_json is not _UNSET and expected_ban_attestation_sha256 is not _UNSET,
                 'missing ban_attestation_json or expected_ban_attestation_sha256')

        if template_snapshot_json is _UNSET and expected_template_snapshot_sha256 is _UNSET:
            template_snapshot_json = authz.PIN_TEMPLATE_SNAPSHOT_PATH
            expected_template_snapshot_sha256 = authz.PIN_TEMPLATE_SNAPSHOT_SHA
        else:
            need(template_snapshot_json is not _UNSET and expected_template_snapshot_sha256 is not _UNSET,
                 'missing template_snapshot_json or expected_template_snapshot_sha256')

        dates_p = Path(release_dates_path) if release_dates_path is not None else (RT / 'common/release_date_cache.json')
        obs_p = Path(obsolete_pdbs_path) if obsolete_pdbs_path is not None else (RT / 'common/obsolete_to_successor.json')
        raw_dates = checked(dates_p, _require_lower_hex64(expected_dates_sha256, 'expected_dates_sha256'))
        table = core.strict_json_loads(raw_dates)
        need(isinstance(table, dict), 'release_date_cache must be object')
        self.date_sha256 = hashlib.sha256(raw_dates).hexdigest()
        self.ok = {}
        for k, v in table.items():
            need(isinstance(k, str) and k == k.strip().lower(), 'noncanonical key in release_date_cache: ' + repr(k))
            raw_v = v.get('release_date', '') if isinstance(v, dict) else v
            if isinstance(raw_v, str) and raw_v != raw_v.strip():
                raise ValueError('W14c: whitespace-tampered date in release_date_cache for ' + k)
            rd = _parse_strict_iso_date(raw_v)
            if rd is not None and rd <= CUTOFF:
                self.ok[k] = rd
        need(self.ok, 'empty public allow-list')

        # Mandatory external zero-leak ban cross-attestation BEFORE any template fetch!
        self.ban_attestation_receipt = verify_ban_cross_attestation(
            ban_attestation_json,
            expected_ban_attestation_sha256,
            self.ok,
            actual_public_dates_sha256=self.date_sha256,
            expected_ban_normalized_sha256=expected_ban_normalized_sha256,
            expected_ban_count=expected_ban_count,
            expected_public_dates_sha256=expected_dates_sha256,
            require_pinned_default=require_pinned_default,
        )
        self.ban_attestation_sha256 = self.ban_attestation_receipt['attestation_sha256']

        raw_obs = checked(obs_p, _require_lower_hex64(expected_obsolete_sha256, 'expected_obsolete_sha256'))
        obs_obj = core.strict_json_loads(raw_obs)
        need(isinstance(obs_obj, dict), 'obsolete_to_successor must be object')
        self.obsolete_map = {str(k).strip().lower(): str(v).strip().lower() for k, v in obs_obj.items()}
        self.obsolete_map_sha256 = hashlib.sha256(raw_obs).hexdigest()

        # Mandatory externally anchored positive template snapshot BEFORE any template cache load!
        self.template_snapshot = verify_template_snapshot(
            template_snapshot_json,
            expected_template_snapshot_sha256,
            self.ok,
            self.obsolete_map,
            actual_public_dates_sha256=self.date_sha256,
            actual_obsolete_map_sha256=self.obsolete_map_sha256,
            actual_ban_attestation_sha256=self.ban_attestation_sha256,
            expected_parser_version=expected_parser_version,
            require_pinned_default=require_pinned_default,
        )
        self.template_snapshot_sha256 = self.template_snapshot['snapshot_sha256']
        self.template_parser_version = self.template_snapshot['parser_version']

        self.mmcif_dir = Path(mmcif_dir) if mmcif_dir is not None else (RT / 'mmcif')
        self.template_cache_dir = Path(template_cache_dir) if template_cache_dir is not None else (RT / 'prot_template_cache')
        if historical_equivalence_proofs is not None:
            need(not require_pinned_default, 'historical_equivalence_proofs must come from externally anchored template_snapshot')
            self.historical_equivalence_proofs = dict(historical_equivalence_proofs)
        else:
            self.historical_equivalence_proofs = dict(self.template_snapshot['historical_equivalence_proofs'])
        self._mmcif_cache = {}

        if tf is not None:
            need(tf.global_cutoff_date_only == CUTOFF, 'template date change')
            need({k: v for k, v in tf._release_dates_parsed.items() if v <= CUTOFF} == self.ok, 'template date cache mismatch')

    def __contains__(self, pid):
        p = str(pid).strip().lower()
        return (p not in self.ok) or (p in self.obsolete_map)

    def resolve_template_version(self, pdb, *, reverify=True):
        need(isinstance(pdb, str) and pdb == pdb.strip().lower() and bool(_PDB4_LOWER.fullmatch(pdb)),
             'invalid template pdb id: ' + repr(pdb))
        need(pdb not in self.obsolete_map, 'obsolete template ID rejected: ' + pdb)
        cif_p = (self.mmcif_dir / f'{pdb}.cif').resolve()
        need(cif_p.is_file(), 'missing local template mmCIF: ' + pdb)
        st = cif_p.stat()
        cache_key = (pdb, str(cif_p), st.st_size, st.st_mtime_ns)
        if (not reverify) and cache_key in self._mmcif_cache:
            return self._mmcif_cache[cache_key]
        if reverify and cache_key in self._mmcif_cache:
            cached = self._mmcif_cache[cache_key]
            live_sha = core.sha256_file(cif_p)
            need(live_sha == cached['mmcif_sha256'], 'template mmCIF content changed on disk: ' + pdb)
            return cached
        info = parse_mmcif_first_revision_and_sha(cif_p)
        need(info['entry_id'] == pdb, f"template mmCIF _entry.id mismatch: file={pdb} entry={info['entry_id']}")
        need(info['first_revision_date'] <= CUTOFF, f"template mmCIF first_revision_date > cutoff: {pdb} {info['first_revision_date']}")
        self._mmcif_cache[cache_key] = info
        return info

    def effective_template_date(self, pdb, ver=None):
        need(isinstance(pdb, str) and pdb == pdb.strip().lower() and bool(_PDB4_LOWER.fullmatch(pdb)),
             'invalid template pdb id: ' + repr(pdb))
        need(pdb not in self.obsolete_map, 'obsolete template ID rejected: ' + pdb)
        need(pdb in self.ok, 'unapproved template not in public allow-list: ' + pdb)
        cache_d = self.ok[pdb]
        v = ver if ver is not None else self.resolve_template_version(pdb)
        first_rev_d = v['first_revision_date']
        if cache_d < first_rev_d:
            if pdb in self.historical_equivalence_proofs:
                _verify_historical_equivalence_proof(pdb, cache_d, v, self.historical_equivalence_proofs[pdb], self.obsolete_map)
                return cache_d, 'verified_historical_predecessor_proof', v
            return first_rev_d, 'max_cache_and_mmcif_first_revision', v
        return cache_d, 'cache_ge_mmcif_first_revision', v

    def resolve_snapshot_entry(self, pdb, chain_id):
        """Case-sensitive positive template snapshot lookup + live mmCIF digest verification against anchor."""
        need(isinstance(pdb, str) and pdb == pdb.strip().lower() and bool(_PDB4_LOWER.fullmatch(pdb)),
             'invalid template pdb id: ' + repr(pdb))
        need(isinstance(chain_id, str) and chain_id == chain_id.strip() and bool(chain_id),
             'invalid template chain_id: ' + repr(chain_id))
        dom = f'{pdb}_{chain_id}'
        entries = self.template_snapshot['entries']
        need(dom in entries, f'template chain not in externally anchored snapshot (case-sensitive): {dom}')
        ent = entries[dom]
        need(ent['entry_id'] == pdb and ent['chain_id'] == chain_id and ent['domain'] == dom,
             f'template snapshot identity mismatch: {dom}')
        eff_d, rule, ver = self.effective_template_date(pdb)
        need(ver['mmcif_sha256'] == ent['mmcif_sha256'],
             f"template mmCIF digest drift vs anchored snapshot on {dom}: live={ver['mmcif_sha256']} != snap={ent['mmcif_sha256']}")
        need(ver['first_revision_date'].isoformat() == ent['mmcif_first_revision_date'],
             f'template first_revision_date drift vs anchored snapshot on {dom}')
        need(eff_d.isoformat() == ent['effective_release_date'] and rule == ent['date_rule'],
             f'template effective_release_date/rule drift vs anchored snapshot on {dom}')
        return ent, eff_d, rule, ver

    def load_verified_cache_pkl(self, pdb, chain_id, *, cache_dir=None):
        """Zero-TOCTOU verified-bytes loader: reads cache PKL ONCE, verifies SHA-256 & size against
        externally anchored snapshot, and deserializes directly from those exact verified bytes."""
        ent, eff_d, rule, ver = self.resolve_snapshot_entry(pdb, chain_id)
        dom = f'{pdb}_{chain_id}'
        cdir = Path(cache_dir) if cache_dir is not None else self.template_cache_dir
        pkl_p = (cdir / f'{dom}.pkl').resolve()
        need(pkl_p.is_file() and pkl_p.name == f'{dom}.pkl', f'missing verified template cache PKL: {dom}')
        raw_bytes = pkl_p.read_bytes()
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        need(len(raw_bytes) == ent['cache_pkl_bytes'] and actual_sha == ent['cache_pkl_sha256'],
             f"template cache_pkl_sha256 mismatch on {dom}: live={actual_sha} != snap={ent['cache_pkl_sha256']}")
        res = pickle.loads(raw_bytes)
        need(getattr(res, 'mmcif_object', None) is not None, f'corrupt template cache PKL mmcif_object: {dom}')
        fid = str(res.mmcif_object.file_id).strip().lower()
        need(fid == pdb, f'template cache PKL file_id mismatch on {dom}: {fid} != {pdb}')
        live_chains = sorted(res.mmcif_object.chain_to_seqres.keys())
        need(chain_id in res.mmcif_object.chain_to_seqres and live_chains == ent['pkl_chain_ids'],
             f'template cache PKL chain_id mismatch on {dom}: live={live_chains} expected_chain={chain_id!r}')
        hdr_date = str(res.mmcif_object.header.get('release_date', '')).strip()
        need(hdr_date == ent['pkl_header_release_date'],
             f'template cache PKL release_date mismatch on {dom}: {hdr_date!r} != {ent["pkl_header_release_date"]!r}')
        return res, ent, eff_d, rule, ver, actual_sha


def install_template_version_gate(tf, gate):
    """Install zero-TOCTOU pre-read per-version mmCIF + externally anchored cache PKL gate BEFORE
    Protenix extracts any template coordinates! Closes NEXT383 #1 & NEXT389 #1."""
    need(isinstance(gate, PublicDates), 'PublicDates gate required')
    tf.banned_template_pdbs = gate
    hp = tf.online_featurizer._hit_processor
    from protenix.data.template.template_utils import SingleHitResult, get_pdb_id_and_chain

    def guarded_process(query_seq, hit, max_date, release_dates, obsolete_pdbs, strict=False):
        track = {}
        t_start = time.time()
        try:
            raw_pdb, raw_chain_id = get_pdb_id_and_chain(hit)
        except Exception as exc:
            return SingleHitResult(None, None, f'W14c: invalid template hit name: {exc}', None), {}
        p = str(raw_pdb).strip().lower()
        ch = str(raw_chain_id)
        cutoff_d = max_date.date() if isinstance(max_date, dt.datetime) else max_date
        # Pre-read date / allow-list / obsolete filter (NEVER silently remap obsolete IDs!)
        if p in gate.obsolete_map:
            return SingleHitResult(None, None, f'W14c: obsolete template ID denied before read: {p}', None), {}
        if p in gate:
            return SingleHitResult(None, None, f'W14c: unapproved template denied before read: {p}', None), {}
        eff_pre, _rule_pre, _ver_pre = gate.effective_template_date(p)
        if eff_pre > cutoff_d:
            return SingleHitResult(
                None, None,
                f'W14c: template {p} effective_date {eff_pre.isoformat()} > cutoff {cutoff_d.isoformat()} (denied before read)',
                None,
            ), {}

        # Mandatory externally anchored snapshot + zero-TOCTOU verified-bytes cache PKL load!
        # Any cache tampering, mmCIF tampering, unlisted chain with .pkl on disk, anchored chain missing,
        # chain case mismatch, or strict=True unlisted hit HARD-RAISES ValueError!
        cdir = Path(hp._template_cache_dir) if getattr(hp, '_template_cache_dir', None) else gate.template_cache_dir
        dom = f'{p}_{ch}'
        entries = gate.template_snapshot['entries']
        raw_pkl_p = cdir / f'{dom}.pkl'
        pkl_p = raw_pkl_p.resolve()
        if (
            (not strict)
            and (not os.path.lexists(raw_pkl_p))
            and (not pkl_p.exists())
            and (dom not in entries)
            and (not any(k.split('_', 1)[0] == p for k in entries))
        ):
            # Matches Protenix template_utils.py skip for genuinely uncached non-anchored HMM hits
            # (zero cache bytes read, zero template coordinates extracted).
            return SingleHitResult(None, None, None, None), track
        res, ent, eff_d, _rule, _ver, _pkl_sha = gate.load_verified_cache_pkl(p, ch, cache_dir=cdir)
        track['load'] = time.time() - t_start

        pkl_hdr_d = dt.date.fromisoformat(ent['pkl_header_release_date'])
        if eff_d > cutoff_d or pkl_hdr_d > cutoff_d:
            return SingleHitResult(
                None, None,
                f'W14c: template {p}_{ch} date exceeds cutoff {cutoff_d.isoformat()}',
                None,
            ), track

        t_aln = time.time()
        target_seq, mapping, actual_chain_id = hp._align_query_to_hit_index_mapping(
            query_seq, ch, res.mmcif_object, 0.0
        )
        need(actual_chain_id == ch, f'template actual_chain_id mismatch on {p}_{ch}: {actual_chain_id!r} != {ch!r}')
        hit_upd = hp._update_realigned_hit(hit, target_seq, mapping)
        track['align'] = time.time() - t_aln

        t_feat = time.time()
        feats, warn = hp._extract_template_features(
            res.mmcif_object, p, mapping, target_seq, query_seq, actual_chain_id, hp._zero_center_positions
        )
        dom_raw = feats.get('template_domain_names', b'')
        if isinstance(dom_raw, np.ndarray):
            dom_raw = dom_raw.item() if dom_raw.ndim == 0 else (dom_raw[0] if len(dom_raw) else b'')
        dom_str = dom_raw.decode('utf-8', errors='strict') if isinstance(dom_raw, bytes) else str(dom_raw)
        need(dom_str == f'{p}_{ch}', f'template_domain_names mismatch: {dom_str!r} != {p}_{ch!r}')
        feats['template_sum_probs'] = [hit_upd.sum_probs if hit_upd.sum_probs is not None else 0.0]
        feats['template_release_date'] = np.array(ent['pkl_header_release_date'].encode(), dtype=object)
        track['feature'] = time.time() - t_feat
        return SingleHitResult(hit_upd, feats, None, warn), track

    hp.process = guarded_process

    orig_get_template = tf.get_template

    def guarded_get_template(pdb_id, query_sequence, sequence_uid, query_release_date, chain_entity_type):
        prev_len = len(tf._last_strict_audit)
        feats, n_strict, ttrack = orig_get_template(pdb_id, query_sequence, sequence_uid, query_release_date, chain_entity_type)
        if len(tf._last_strict_audit) > prev_len:
            rec = tf._last_strict_audit[-1]
            cutoff_d = dt.date.fromisoformat(rec['cutoff'])
            cdir = Path(hp._template_cache_dir) if getattr(hp, '_template_cache_dir', None) else gate.template_cache_dir
            enriched = []
            for item in rec.get('selected_templates', []):
                dom = str(item.get('domain', ''))
                need('_' in dom, f'selected template missing domain chain_id: {dom!r}')
                dom_pdb, ch = dom.split('_', 1)
                kp = str(item['pdb']).strip().lower()
                need(dom_pdb == kp and ch == ch.strip() and bool(ch), f'selected template domain mismatch: {dom!r} vs {kp!r}')
                ent, eff_d, rule, ver = gate.resolve_snapshot_entry(kp, ch)
                need(eff_d <= cutoff_d, f'post-selection effective_date violation: {dom} {eff_d} > {cutoff_d}')
                # Defense-in-depth: confirm cache PKL on disk still matches verified snapshot!
                live_pkl_sha = core.sha256_file((cdir / f'{dom}.pkl').resolve())
                need(live_pkl_sha == ent['cache_pkl_sha256'], f'post-selection cache_pkl_sha256 drift on {dom}')
                enriched.append({
                    'domain': dom,
                    'pdb': kp,
                    'chain_id': ch,
                    'cache_release_date': ent['cache_release_date'],
                    'mmcif_first_revision_date': ent['mmcif_first_revision_date'],
                    'effective_release_date': eff_d.isoformat(),
                    'pkl_header_release_date': ent['pkl_header_release_date'],
                    'release_date': eff_d.isoformat(),
                    'mmcif_sha256': ver['mmcif_sha256'],
                    'cache_pkl_sha256': ent['cache_pkl_sha256'],
                    'parser_version': ent['parser_version'],
                    'snapshot_entry_sha256': ent['snapshot_entry_sha256'],
                    'date_rule': rule,
                })
            rec['selected_templates'] = enriched
            rec['max_selected_release_date'] = max((x['effective_release_date'] for x in enriched), default='')
        return feats, n_strict, ttrack

    tf.get_template = guarded_get_template
    return tf


def audit_templates(records, sl, gate, pkl_date, *, require_content_sha=False):
    """Consumption-time strict verification of template dates, local mmCIF versions, externally
    anchored cache PKL digests (case-sensitive chain_id), and external ban attestation."""
    need(isinstance(gate, PublicDates), 'PublicDates gate required')
    ba = gate.ban_attestation_receipt
    need(ba.get('zero_intersection') is True and ba.get('intersection_count') == 0, 'unverified ban cross-attestation')
    q = sl['pdb_id'].lower()
    rd = day(sl['release_date'])
    # Query side preserves earlier-date rule (e.g. 7og4 -> 2021-05-05, limit 2021-03-06).
    query_date = min(gate.ok.get(q, rd), rd, day(pkl_date) if sl['source_kind'] not in DIST else rd)
    limit = min(min(rd, query_date) - dt.timedelta(days=60), CUTOFF)
    if sl['source_kind'] in DIST:
        need(not records, 'unexpected protein template on distilled RNA')

    n = 0
    chain_records = []
    for r in records:
        actual = day(r['query_release_date'])
        need(str(r['pdb_id']).lower() == q and actual == query_date and actual <= rd, 'unapproved template query')
        need(r['cutoff'] == limit.isoformat(), 'template cutoff mismatch')
        need(r['n_selected'] == len(r['selected_templates']), 'template count mismatch')
        sel_out = []
        for t in r['selected_templates']:
            raw_k = t.get('pdb')
            need(isinstance(raw_k, str) and raw_k == raw_k.strip() and bool(_PDB4_LOWER.fullmatch(raw_k.lower())),
                 'unapproved template id')
            k = raw_k.lower()
            need(k != q, 'unapproved template self-hit')
            need(k not in gate.obsolete_map, 'unapproved template obsolete ID: ' + k)
            need(k in gate.ok, 'unapproved template not in public allow-list: ' + k)

            dom = t.get('domain')
            need(isinstance(dom, str) and '_' in dom and dom == dom.strip(), f'unapproved template domain: {dom!r}')
            dom_pdb, ch = dom.split('_', 1)
            need(dom_pdb == k and ch == ch.strip() and bool(ch), f'unapproved template domain/chain_id: {dom!r} vs {k!r}')
            if 'chain_id' in t:
                need(t['chain_id'] == ch, f'unapproved template chain_id mismatch: {t["chain_id"]!r} != {ch!r}')

            rep_raw = t.get('release_date')
            need(isinstance(rep_raw, str) and bool(rep_raw.strip()), 'unapproved template missing release_date')
            rep_d = day(rep_raw)

            ent, eff_d, rule, ver = gate.resolve_snapshot_entry(k, ch)
            need(rep_d == eff_d, f'unapproved template version date on {dom}: reported={rep_d.isoformat()} != effective={eff_d.isoformat()}')
            need(eff_d <= limit, f'unapproved template after cutoff on {dom}: {eff_d.isoformat()} > {limit.isoformat()}')

            # Verify live cache PKL digest on disk matches externally anchored snapshot!
            pkl_p = (gate.template_cache_dir / f'{dom}.pkl').resolve()
            need(pkl_p.is_file() and pkl_p.name == f'{dom}.pkl', f'missing template cache PKL on audit: {dom}')
            live_pkl_sha = core.sha256_file(pkl_p)
            need(live_pkl_sha == ent['cache_pkl_sha256'],
                 f'unapproved template cache_pkl_sha256 drift on {dom}: live={live_pkl_sha} != snap={ent["cache_pkl_sha256"]}')

            if require_content_sha or ('mmcif_sha256' in t):
                got_sha = _require_lower_hex64(t.get('mmcif_sha256'), f'template.mmcif_sha256({dom})')
                need(got_sha == ver['mmcif_sha256'] == ent['mmcif_sha256'], f'unapproved template content digest mismatch on {dom}')
            if require_content_sha or ('cache_pkl_sha256' in t):
                got_pkl = _require_lower_hex64(t.get('cache_pkl_sha256'), f'template.cache_pkl_sha256({dom})')
                need(got_pkl == ent['cache_pkl_sha256'], f'unapproved template cache_pkl_sha256 mismatch on {dom}')
            if 'mmcif_first_revision_date' in t:
                need(t['mmcif_first_revision_date'] == ver['first_revision_date'].isoformat(),
                     f'unapproved template first_revision_date mismatch on {dom}')
            if 'parser_version' in t:
                need(t['parser_version'] == gate.template_parser_version,
                     f'unapproved template parser_version mismatch on {dom}')

            sel_out.append({
                'pdb': k,
                'chain_id': ch,
                'domain': dom,
                'cache_release_date': ent['cache_release_date'],
                'mmcif_first_revision_date': ent['mmcif_first_revision_date'],
                'effective_release_date': eff_d.isoformat(),
                'pkl_header_release_date': ent['pkl_header_release_date'],
                'mmcif_sha256': ver['mmcif_sha256'],
                'cache_pkl_sha256': ent['cache_pkl_sha256'],
                'parser_version': ent['parser_version'],
                'snapshot_entry_sha256': ent['snapshot_entry_sha256'],
                'date_rule': rule,
            })
            n += 1
        chain_records.append({
            'sequence_uid': str(r.get('sequence_uid', '')),
            'pdb_id': q,
            'query_release_date': query_date.isoformat(),
            'cutoff': limit.isoformat(),
            'n_selected': len(sel_out),
            'templates': sel_out,
        })

    return {
        'policy': TEMPLATE_DATE_POLICY,
        'ban_attestation_sha256': ba['attestation_sha256'],
        'expected_ban_normalized_sha256': ba['expected_ban_normalized_sha256'],
        'valid_id_set_sha256': ba['valid_id_set_sha256'],
        'date_sha256': gate.date_sha256,
        'obsolete_map_sha256': gate.obsolete_map_sha256,
        'template_snapshot_sha256': gate.template_snapshot_sha256,
        'template_parser_version': gate.template_parser_version,
        'template_snapshot_n_entries': gate.template_snapshot['n_entries'],
        'pkl_release_date': pkl_date,
        'checked_chains': len(records),
        'checked_templates': n,
        'query_date': query_date.isoformat(),
        'schedule_date': rd.isoformat(),
        'date_limit': limit.isoformat(),
        'chain_records': chain_records,
        'selection_record_sha256': digest(chain_records),
        'violations': 0,
    }


def raw_grad_norms(fn, groups, world_size, device):
    """Record the existing clip call's native return, without changing its inputs or outputs."""
    import torch
    original = torch.nn.utils.clip_grad_norm_
    norms = []

    def observed(*args, **kwargs):
        out = original(*args, **kwargs)
        norms.append(float(out.item()))
        return out

    try:
        torch.nn.utils.clip_grad_norm_ = observed
        stats = fn(groups, world_size=world_size, device=device)
    finally:
        torch.nn.utils.clip_grad_norm_ = original
    raw = {}
    for key, parameters, _ in groups:
        value = norms.pop(0) if stats['n_' + key + '_part'] else 0.
        need(math.isfinite(value) and round(value, 5) == stats['gn_' + key + '_pre'], 'nonfinite or unmatched clip norm')
        raw[key] = value.hex()
    need(not norms, 'unmapped norm')
    return stats, raw


def public_bio(bio, sl, gate):
    need(str(bio['pdb_id']).lower() == sl['pdb_id'].lower(), 'PKL identity')
    scheduled = day(sl['release_date'])
    original = str(bio.get('release_date', ''))[:10]
    actual = day(original) if sl['source_kind'] not in DIST else scheduled
    query = min(scheduled, actual, gate.ok.get(sl['pdb_id'].lower(), scheduled))
    return dict(bio, release_date=query.isoformat()), original


def rnet_capture(provider, *args, **kwargs):
    """Only record chains touched by this crop, including cache hits."""
    reads = {}
    load = provider._load_chain

    def observe(seq):
        arr = load(seq)
        reads[seq] = arr
        return arr

    provider._load_chain = observe
    try:
        out = provider.build_rnet2_cond(*args, **kwargs)
    finally:
        provider._load_chain = load
    items = []
    for seq, arr in reads.items():
        row = provider.get_chain_receipt(seq)
        need(core.sha256_bytes(np.ascontiguousarray(arr, dtype='<f2').tobytes()) == row['fp16_tensor_sha256'], 'RNet2 cached bytes')
        need(core.sha256_file(Path(row['npz_path'])) == row['npz_sha256'], 'RNet2 NPZ digest')
        items.append(row)
    return out, items


def tensor_sha(v):
    return core.sha256_bytes(np.ascontiguousarray(v.detach().cpu().numpy()).tobytes())


def receipts(sl, cfg, sample, rcond, items, manifest_sha, auth_sha):
    from t001_dataset import det_rng
    from rnet2_s_only_branch import slot_dropped
    import torch
    aux = sl['source_kind'] == 'onehop'
    tag = sl['slot_seed_tag']
    force, source = resolve_plan(sl, cfg)
    draw = float(det_rng(tag + '|rna_msa_drop').random())
    prob = float(cfg['rna_msa_drop_prob'])
    requested = draw >= prob if force is None else force
    need(bool(sample['req_rna_msa']) == requested, 'MSA dropout truth')
    msa = dict(
        source=source, reason=('online_dropout' if force is None and not requested else source), force=force,
        requested=requested, tag=tag + '|rna_msa_drop', draw_hex=draw.hex(), prob_hex=prob.hex(),
        approval_sha256=sl.get('msa_off_approval_sha256') or (authz.ON if sl['source_kind'] == 'tier1_tfg' else None),
        source_chains_sha256=digest(sl.get('rna_msa_chains', [])), authority_sha256=auth_sha,
    )
    c = sample['cond_2d']
    draw2 = float(det_rng(tag + '|rfm_2d_drop').random())
    prob2 = float(cfg['rfm_drop_prob'])
    available = bool(c['rna_2d_available'])
    used = bool(c['rfm_used'])
    dropped = not aux and sl['rfm_route'] != 'OFF' and draw2 < prob2
    if dropped or sl['rfm_route'] == 'OFF':
        need(not (used or available), 'RFM off mismatch')
    elif sl['source_kind'] in DIST:
        need(used and available, 'missing active distilled prior')
    corrupt_draw = float(det_rng(tag + '|rfm_2d_corrupt').random())
    need(bool(c['corrupted']) == (used and corrupt_draw < float(cfg['rfm_corrupt_prob'])), 'RFM corruption truth')
    prior = dict(
        corrupt_draw_hex=corrupt_draw.hex(), key=sl['rfm_key'], route=sl['rfm_route'], view=sl['rfm_view'],
        source=c['prior_source'], rfm_used=used, available=available, corrupted=bool(c['corrupted']),
        online_dropout=dropped, tag=tag + '|rfm_2d_drop', draw_hex=draw2.hex(), prob_hex=prob2.hex(),
        corrupt_tag=tag + '|rfm_2d_corrupt', corrupt_prob_hex=float(cfg['rfm_corrupt_prob']).hex(),
        pair_sha256=None, valid_sha256=None,
    )
    if c.get('rfm_pair') is not None:
        prior.update(pair_sha256=tensor_sha(c['rfm_pair']), valid_sha256=tensor_sha(c['rfm_valid']))
    need(aux == (rcond is None), 'RNet2 presence')
    rn = dict(manifest_sha256=manifest_sha, chain_receipts=items, n_valid_tokens=0, reason='onehop_off')
    if not aux:
        p = float(cfg['rnet2_drop_prob'])
        disabled = slot_dropped(tag, True, p)
        x, m = rcond['s_rnet'], rcond['s_mask']
        need(
            'z_rnet' not in rcond and x.dtype == torch.float16 and m.dtype == torch.bool
            and tuple(x.shape) == (sample['cropped_n_tokens'], 384) and tuple(m.shape) == (x.shape[0],),
            'RNet2 type',
        )
        n = int(m.sum())
        need(bool(torch.isfinite(x).all()) and not bool(x[~m].any()), 'RNet2 masked values')
        need(n == rcond['n_valid_tokens'] and bool(n) == rcond['has_rnet2'] == bool(items), 'RNet2 mask receipts')
        need(disabled == rcond['dropped_by_slot_p'] and not (disabled and n), 'RNet2 dropout truth')
        if sl['source_kind'] in DIST and not disabled:
            need(n > 0, 'empty distilled RNet2')
        rn.update(
            reason='online_dropout' if disabled else ('active' if n else 'no_valid_tokens'),
            tag=tag + '|rnet2_drop', prob_hex=p.hex(), n_valid_tokens=n, s_sha256=tensor_sha(x), mask_sha256=tensor_sha(m),
        )
    return dict(msa_policy=msa, prior_receipt=prior, rnet2_receipt=rn)


def bound_digest(sl, meta):
    payload = {
        k: meta[k] for k in (
            'raw_input_sha256', 'msa_policy', 'prior_receipt', 'rnet2_receipt', 'template_receipt',
            'msa_feature_sha256', 'rna_unpair_num_alignments_raw', 'msa_rows', 'rna_nonq_depth', 'depth_feat_hex',
            'req_rna_msa', 'msa_source_used', 'distilled_a3m_receipts', 'rna_msa_index_sha256',
        )
    }
    return digest(dict(slot_sha256=sl['slot_sha256'], payload=payload))


def verify_delivery(sl, cfg, sample, tpl, rcond, meta, gate, authority_sha256):
    from stage2_prefetch_worker_v1_3 import _compute_full_input_sha256
    need(meta['source_kind'] == sl['source_kind'] and sample['pdb_id'] == sl['pdb_id'].lower(), 'wrong delivered slot')
    need(_compute_full_input_sha256(sample, tpl, rcond) == meta['raw_input_sha256'], 'worker tensor digest')
    need(meta['full_input_sha256'] == bound_digest(sl, meta), 'worker policy digest')
    need(meta['msa_feature_sha256'] == tensor_sha(sample['input_feature_dict']['msa']), 'MSA hash after transport')
    need(meta['msa_rows'] == sample['input_feature_dict']['msa'].shape[0] and meta['req_rna_msa'] == sample['req_rna_msa'], 'MSA evidence')
    raw = core.extract_msa_raw_int_counters(sample['input_feature_dict']) if sample['req_rna_msa'] else {}
    need(meta['rna_unpair_num_alignments_raw'] == int(raw.get('rna_unpair_num_alignments', 0)), 'MSA counters after transport')
    need(meta['rna_msa_index_sha256'] == core.EXPECTED_MSA357_SHA256, 'worker MSA index')
    need(meta['rna_nonq_depth'] == sample['rna_nonq_depth'] and meta['depth_feat_hex'] == float(sample['depth_feat']).hex(), 'MSA depth after transport')
    rn = meta['rnet2_receipt']
    rec = receipts(sl, cfg, sample, rcond, rn['chain_receipts'], rn['manifest_sha256'], authority_sha256)
    need(all(meta[k] == v for k, v in rec.items()), 'worker policy disagreement')
    need(meta['msa_source_used'] == rec['msa_policy']['reason'], 'MSA reason')
    dt_rec = audit_templates(tpl, sl, gate, meta['template_receipt']['pkl_release_date'], require_content_sha=True)
    need(dt_rec == meta['template_receipt'] and sample['release_date'] == dt_rec['query_date'], 'delivered template dates')
    return dt_rec


def check_injection(rec, n_cycle, active, max_ratio):
    """Fix 4 + W17c Enhancement 3 (NEXT389): require positive finite `max_ratio`, validate non-negative
    finite `host_rms` & `residual_rms`, recompute `residual_rms / max(host_rms, 1e-12)`, verify
    agreement with self-reported `ratio`, and enforce `<= cap`."""
    cap = authz.parse_positive_finite_ratio(max_ratio, 'check_injection.max_ratio')
    need(len(rec) == n_cycle, 'RNet2 injection count')
    for c, a in enumerate(rec):
        need(a['cycle'] == c and a['layer'] == 'L308' and a['active'] == active, 'RNet2 injection mask')
        for k in ('host_rms', 'residual_rms', 'ratio'):
            v = a.get(k)
            need(v is not None and not isinstance(v, bool) and isinstance(v, (int, float)),
                 f'RNet2 injection {k} must be numeric')
            fv = float(v)
            need(math.isfinite(fv) and fv >= 0.0, f'RNet2 injection {k} must be non-negative finite')
        host_rms = float(a['host_rms'])
        res_rms = float(a['residual_rms'])
        rep_ratio = float(a['ratio'])
        recomputed = res_rms / max(host_rms, 1e-12)
        need(math.isfinite(recomputed), 'RNet2 injection recomputed ratio non-finite')
        need(math.isclose(rep_ratio, recomputed, rel_tol=1e-12, abs_tol=1e-15),
             f'RNet2 injection ratio mismatch: reported={rep_ratio} != recomputed={recomputed}')
        need(0.0 <= rep_ratio <= cap and 0.0 <= recomputed <= cap,
             f'RNet2 injection ratio exceeds cap: reported={rep_ratio}, recomputed={recomputed}, cap={cap}')


def teacher_rows(obj, auth):
    """Load only the independently authorized rows selected by this verified tape."""
    wanted = {s['pdb_id'] for s in obj['slots'] if s['source_kind'] in DIST}
    out = {}
    paths = {}
    if auth['profile'] == 'legacy':
        table = core.parse_sha256sums_bytes(checked(authz.V.parent / 'SHA256SUMS', authz.OLDROOT))
        for key, folder in [('rfam', 'rfam_v3_accept_probe'), ('tfg', 'tfg_v3_smoke_accept')]:
            p = authz.V / folder / (PRE + key + '_teacher_manifest_shard0.jsonl')
            paths[str(p)] = table[str(p.relative_to(authz.V.parent))]
    else:
        for sk in DIST:
            paths.update(obj['stats']['source'][sk + '_provenance']['manifest_sha256s'])
    for p, h in paths.items():
        for line in checked(Path(p), h).splitlines():
            row = core.strict_json_loads(line)
            if row.get('pdb_id') in wanted:
                need(row['pdb_id'] not in out and row['outcome'] == 'ACCEPT', 'ambiguous or rejected teacher')
                out[row['pdb_id']] = row
    need(set(out) == wanted, 'missing accepted teachers')
    return out


def verify_teacher_input(row, sl, sample, baseline, meta, rnet_items):
    """Compare actual, uncorrupted teacher inputs before applying training dropout."""
    if sl['source_kind'] not in DIST:
        return
    need(sl['pkl_sha256'] == row['bioassembly_pkl_sha256'] and row['bioassembly_pkl'] == sl['bioassembly_pkl'], 'teacher PKL')
    need((sl['msa_source'] == 'distilled_signed_a3m') == row['req_rna_msa'], 'teacher MSA switch')
    prior = row['rfm_v4_prior']
    for k in ('rfm_key', 'rfm_route', 'rfm_view', 'layout_len'):
        need(prior[k] == sl[k], 'teacher ' + k)
    need(prior['bindings_sha256'] == core.EXPECTED_W12_BINDINGS_SHA256, 'teacher prior SHA')
    if not sample['is_cropped']:
        if baseline:
            need(
                baseline['msa_feature_sha256'] == row['msa_feature_sha256'] and baseline['msa_rows'] == row['msa_rows']
                and baseline['raw_count'] == row['rna_unpair_num_alignments'],
                'teacher A3M features',
            )
        if meta['req_rna_msa'] or not row['req_rna_msa']:
            need(
                meta['msa_feature_sha256'] == row['msa_feature_sha256']
                and meta['rna_unpair_num_alignments_raw'] == row['rna_unpair_num_alignments']
                and meta['rna_nonq_depth'] == row['rna_nonq_depth']
                and meta['depth_feat_hex'] == row['depth_feat_hex'],
                'teacher consumed MSA',
            )
        if meta['prior_receipt']['rfm_used']:
            n = int((sample['cond_2d']['rfm_valid'] > .5).sum())
            need(prior['n_valid_pairs'] == n and meta['prior_receipt']['source'] == prior['prior_source'], 'teacher prior view')
        if meta['rnet2_receipt']['n_valid_tokens']:
            fp = lambda rows: {x['seq_sha256']: x['fp16_tensor_sha256'] for x in rows}
            need(
                fp(row['rnet2_stats']['chain_receipts']) == fp(rnet_items)
                and row['rnet2_stats']['n_valid_tokens'] == meta['rnet2_receipt']['n_valid_tokens'],
                'teacher RNet2 tensor receipt',
            )
    meta['teacher_receipt'] = dict(
        row_sha256=digest(row), msa_before_dropout=baseline,
        prior_npz_sha256=prior['npz_file_sha256'], prior_bindings_sha256=prior['bindings_sha256'],
        whole_layout=not bool(sample['is_cropped']),
    )
