"""W14c-v4 (W17d) debug authority. One operator-pinned map, separate from all run artifacts.
No production credentials or Step-0 fallback. Legacy fixtures are read-only tests.
Closes NEXT383 #1/#2, W17a rfam15_10k regex fix, external-authority rnet2_max_rms_ratio,
NEXT389 #1/#2/Enh3 (anchored cache PKL snapshot, online audit loop, check_injection recomputation),
and NEXT391 (externally authorized paired student debug sizes [[384, 384], [512, 512]]).
ZERO `assert` statements (`python -O` resilient).
"""
from pathlib import Path
import hashlib, json, math, os, sys
import stage2_s2fix369_core as core

H = core.HUB
J = H / 'node4090/w17d_w14c_512_student_entry_closure'
X = J / 'src'
V = H / 'node4090/w14b_stage2_s2fix369_2/gpu_smoke_out'
PAR = H / 'phase0_full250630/stage1_2gpu_official_20261230/smoke3_2gpu/smoke_ckpt_step_0002'
A = J / 'authority/NON_PRODUCTION_DEBUG_authority.json'
PRE = 'NON_PRODUCTION_DEBUG_'
W15 = H / 'node4090/w15_tier1_legal_rna_msa/tier1_legal_msa_manifest.json'
HOST = 'e850a6b16b3d254ba9a7f67cefd9b59e111fb2036ae036d2703d050aff6ab611'
HEAD = 'ba90f7a937d6a670ec860908e9c91e4022d19a0aeed6c7e00e941f36c23743dd'
ARM = 'RNAPRO_V3_STAGE1_3500_2GPU_OFFICIAL'
EMA = 'b8cb28b11e939b7f955c05608a574bcd85231ddabea956848e0be61dc1741aa7'
SUM = '996a315616f6e260b9335b2586bd1893415c1ea4d89908626fa307a2cf68c59a'
FROZEN = '8e48623f3afc6580080ae05fff4f776acb45f8cf991887288d7d44389067c32e'
CONTRACT = 'b666b4a61d692fb6793e39932e76cfd4ec75af400b0873da64c1213829a7f9d1'
ON = 'af305ab8a27c41e3021192e8672adcf2fdf065c0b32ca5ed57bd9c39bfbefb6a'
OFF = '4c214f703380259a2561df4df29600e99cf668ded05b93007d4762a5335847f2'
OLDROOT = 'f3564de586e49d4ca2c63e72ff43185290b89be9010fb304d67c4fa127506785'

# Externally pinned zero-leak ban cross-attestation & public template anchors (NO banned IDs in plaintext!)
PIN_BAN_ATTESTATION_PATH = H / 'node4090/w17a_w14c_audit_and_w15_w16_provenance/task2_ban_attestation_and_dates/ban_cross_attestation_250630_v1.json'
PIN_BAN_ATTESTATION_SHA = 'bf72d873a31d635a6f39d81d9f4bd4d52cd45ca992fc360be739842265412a48'
PIN_BAN_NORM_SHA = '9577d07cda483f26f76b9f2d69be5225332f72d15114cd5a4498f21d888d3ebb'
PIN_BAN_COUNT = 1399
PIN_PUBLIC_DATES_SHA = '8b1ef12ddc01a0d5eb2d388c77ded91aa906eebce7440726c57b6f8d1a3ec142'
PIN_VALID_ID_SET_SHA = '1efe6bbb21bdd36496b51aabd5e898a4918140e0adb80d2dc49b029c96dfaf7e'
PIN_VALID_ID_DATE_PAIRS_SHA = '634232f2755b0270b333ecf120982146ad314f7dfb69f3b4f27c589b75f978fb'
PIN_OBSOLETE_MAP_SHA = '2bc08348d0efba438c109bb27be6fa25b611d371c60b8a8da3de387a4a0698ad'

# W17c (NEXT389 #1): externally anchored positive template snapshot binding actual loaded chain cache PKLs!
PIN_TEMPLATE_SNAPSHOT_PATH = J / 'authority/NON_PRODUCTION_DEBUG_template_snapshot.json'
PIN_TEMPLATE_SNAPSHOT_SHA = 'dd5e836bb208113876bc932aae8fdb3769f7d00020f352485ff98d5a414b49cf'
PIN_TEMPLATE_SNAPSHOT_SCHEMA = 'positive_template_snapshot_250630_v1'
PIN_TEMPLATE_PARSER_VERSION = (
    'protenix_template_v1'
    '|template_utils=ba75f5242614e2572445ddbed8060c2f9370f6d218757b9570013ddf5ee6f3b8'
    '|template_parser=80c02ce0e444f4b5427d0b8b749896e158b6dcbef75fc036f231840268ef3a77'
    '|gemmi=0.6.7'
)
PIN_TEMPLATE_SNAPSHOT_N_ENTRIES = 81

# W17d (NEXT391): externally authorized paired student debug sizes ONLY (matched crop_size == full_max_tokens).
ALLOWED_STUDENT_DEBUG_SIZES = [[384, 384], [512, 512]]

LEGACY = dict(
    schedule='2df58c894970eb5c5bb905379612cf112cb15c1d384ce1895597048c5a842233',
    steps='e742e3bc091c6d18c676ff97d30671b2864fd1b3e01282cfafa2d98c199a60aa',
    source='b4ef2b4f11ef2047ce79801c3cbe3e6d4b124c99ad34ca68ac6eb756f0e87a31',
)
ROSTER = {
    'rfam': ['RF00167'],
    'tfg': [
        'T1_RMDB_CLASSIC_033_RNAPZ11_STD_0002_dms',
        'T1_RMDB_CLASSIC_002_ADD71_STD_0001_dms',
        'T1_RMDB_CLASSIC_039_TRNAPH_DMS_0001_dms',
        'T1_RMDB_CLASSIC_032_NEIL1_DMS_0002_dms',
    ],
}
SEEDS = {'rfam': 'W14B_GPU_SMOKE_RFAM_ACC', 'tfg': 'W14_S2FIX369_TFG'}
FORMAT = 'rnapro_v3.ddp.1'
CHECKPOINT = dict(
    step=2, arm=ARM, host=HOST, head=HEAD, sums=SUM, ema_sha256=EMA, contract_sha256=CONTRACT,
    directory=str(PAR), frozen=FROZEN, format=FORMAT, bridge='DORMANT', seed=20261230,
)
EXPECTED_BAN_ATTESTATION_BLOCK = dict(
    path=str(PIN_BAN_ATTESTATION_PATH),
    sha256=PIN_BAN_ATTESTATION_SHA,
    expected_ban_normalized_sha256=PIN_BAN_NORM_SHA,
    ban_count=PIN_BAN_COUNT,
    public_dates_sha256=PIN_PUBLIC_DATES_SHA,
    valid_id_set_sha256=PIN_VALID_ID_SET_SHA,
    valid_id_date_pairs_sha256=PIN_VALID_ID_DATE_PAIRS_SHA,
    obsolete_map_sha256=PIN_OBSOLETE_MAP_SHA,
    cutoff_date=core.GLOBAL_CUTOFF_DATE,
)
EXPECTED_TEMPLATE_SNAPSHOT_BLOCK = dict(
    path=str(PIN_TEMPLATE_SNAPSHOT_PATH),
    sha256=PIN_TEMPLATE_SNAPSHOT_SHA,
    schema_version=PIN_TEMPLATE_SNAPSHOT_SCHEMA,
    parser_version=PIN_TEMPLATE_PARSER_VERSION,
    n_entries=PIN_TEMPLATE_SNAPSHOT_N_ENTRIES,
    cutoff_date=core.GLOBAL_CUTOFF_DATE,
    public_dates_sha256=PIN_PUBLIC_DATES_SHA,
    obsolete_map_sha256=PIN_OBSOLETE_MAP_SHA,
    ban_attestation_sha256=PIN_BAN_ATTESTATION_SHA,
)


def require(ok, label):
    if not ok:
        raise ValueError('W14c: ' + str(label))


def canonical(v):
    return json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def verified(p, pin):
    p = Path(p)
    require(p.is_absolute() and p.resolve() == p and p.is_file(), 'noncanonical pinned file')
    raw = p.read_bytes()
    require(sha(raw) == pin, 'digest ' + p.name)
    return raw


def parse_positive_finite_ratio(value, label='rnet2_max_rms_ratio'):
    require(value is not None and not isinstance(value, bool) and isinstance(value, (int, float)),
            label + ' required positive finite number')
    f = float(value)
    require(math.isfinite(f) and f > 0.0, label + ' must be finite > 0')
    return f


def require_rnet2_max_rms_ratio(auth):
    """Read explicitly pinned `expected_rnet2_max_rms_ratio` from external authority (NO default, NEVER from parent!)."""
    require(isinstance(auth, dict) and 'expected_rnet2_max_rms_ratio' in auth,
            'expected_rnet2_max_rms_ratio missing from external authority')
    ratio = parse_positive_finite_ratio(auth['expected_rnet2_max_rms_ratio'], 'expected_rnet2_max_rms_ratio')
    if 'expected_rnet2_max_rms_ratio_hex' in auth:
        require(auth['expected_rnet2_max_rms_ratio_hex'] == ratio.hex(),
                'expected_rnet2_max_rms_ratio_hex mismatch')
    return ratio


def parse_allowed_student_debug_sizes(raw, label='allowed_student_debug_sizes'):
    require(isinstance(raw, list) and len(raw) > 0, label + ' must be non-empty list of [crop_size, full_max_tokens] pairs')
    pairs = []
    seen = set()
    for item in raw:
        require(isinstance(item, list) and len(item) == 2, label + ' entries must be 2-element lists')
        c, f = item[0], item[1]
        require(type(c) is int and type(f) is int and c > 0 and f > 0, label + ' entries must be positive ints')
        require(c == f, label + ' entries must be matched pairs (crop_size == full_max_tokens)')
        pair = (c, f)
        require(pair not in seen, label + ' contains duplicate pair')
        seen.add(pair)
        pairs.append(pair)
    return tuple(pairs)


def require_allowed_student_debug_sizes(auth):
    """Read explicitly pinned paired student debug sizes from external authority (NO default, exact match required)."""
    require(isinstance(auth, dict) and 'allowed_student_debug_sizes' in auth,
            'allowed_student_debug_sizes missing from external authority')
    pairs = parse_allowed_student_debug_sizes(auth['allowed_student_debug_sizes'])
    expected_pairs = tuple((a, b) for a, b in ALLOWED_STUDENT_DEBUG_SIZES)
    require(pairs == expected_pairs,
            f'unapproved allowed_student_debug_sizes in external authority: {list(pairs)} != {list(expected_pairs)}')
    return pairs


def verify_student_debug_size(auth, crop_size, full_max_tokens):
    """Verify student (crop_size, full_max_tokens) is an explicitly authorized matched pair."""
    allowed = require_allowed_student_debug_sizes(auth)
    require(type(crop_size) is int and type(full_max_tokens) is int and crop_size > 0 and full_max_tokens > 0,
            'student debug crop_size/full_max_tokens must be positive ints')
    require(crop_size == full_max_tokens,
            f'mismatched student debug size ({crop_size}, {full_max_tokens}); must be matched pair in {list(allowed)}')
    require((crop_size, full_max_tokens) in allowed,
            f'unapproved student debug size ({crop_size}, {full_max_tokens}); allowed={list(allowed)}')
    return (crop_size, full_max_tokens)


def legacy():
    # Reference expectations are taken from the unmodified, independently signed fixtures,
    # never from the supplied candidate or from its transport manifest.
    tab = core.parse_sha256sums_bytes(verified(V.parent / 'SHA256SUMS', OLDROOT))
    expected = {}
    files = {}
    for src, dir_ in [('rfam', 'rfam_v3_accept_probe'), ('tfg', 'tfg_v3_smoke_accept')]:
        path = V / dir_ / (PRE + src + '_teacher_summary_shard0.json')
        row = core.strict_json_loads(verified(path, tab[str(path.relative_to(V.parent))]))
        sig = row['teacher_signature']
        require(row['NON_PRODUCTION_DEBUG'] is True and sig['step'] == 0 and sig['head'] == HEAD, 'legacy identity')
        expected[src] = dict(sig, files={k: v['sha256'] for k, v in sig['files'].items()})
        files[src] = {k: v['path'] for k, v in sig['files'].items()}
    return dict(
        profile='legacy', expected_teacher_signature=expected, signature_files=files,
        authority_sha256=OLDROOT, expected_head_sha256=HEAD, msa_off_sha256=OFF, msa_on_sha256=ON,
        legacy_schedule=dict(LEGACY), roster={'rfam': ['RF00167'], 'tfg': ['T1_XSI_KTA_PMC4755865']},
        seed_prefix=dict(SEEDS), expected_rnet2_max_rms_ratio=0.25,
        expected_rnet2_max_rms_ratio_hex=(0.25).hex(),
        allowed_student_debug_sizes=[list(p) for p in ALLOWED_STUDENT_DEBUG_SIZES],
        ban_attestation=dict(EXPECTED_BAN_ATTESTATION_BLOCK),
        template_snapshot=dict(EXPECTED_TEMPLATE_SNAPSHOT_BLOCK),
    )


def add_args(ap):
    ap.add_argument('--authority_json', type=Path, required=True)
    ap.add_argument('--expected_authority_sha256', required=True)


def step2():
    from w14c_anchor import AUTHORITY_SHA256
    doc = core.strict_json_loads(verified(A, AUTHORITY_SHA256))
    require(doc['profile'] == 'step2' and doc['production_authorized'] is False and doc['NON_PRODUCTION_DEBUG'] is True, 'scope')
    require(doc['parent'] == CHECKPOINT and doc['roster'] == ROSTER and doc['expected_head_sha256'] == HEAD, 'authority origin')
    require(doc['msa_on_sha256'] == ON and doc['msa_off_sha256'] == OFF and doc['legacy_schedule'] == LEGACY, 'approval provenance')
    require(doc.get('ban_attestation') == EXPECTED_BAN_ATTESTATION_BLOCK, 'ban_attestation authority binding')
    verified(PIN_BAN_ATTESTATION_PATH, PIN_BAN_ATTESTATION_SHA)
    require(doc.get('template_snapshot') == EXPECTED_TEMPLATE_SNAPSHOT_BLOCK, 'template_snapshot authority binding')
    verified(PIN_TEMPLATE_SNAPSHOT_PATH, PIN_TEMPLATE_SNAPSHOT_SHA)
    require_rnet2_max_rms_ratio(doc)
    require_allowed_student_debug_sizes(doc)
    for name, pin in doc['code'].items():
        require(Path(name).name == name, 'file name')
        verified(X / name, pin)
    for source in ('rfam', 'tfg'):
        e = doc['expected_teacher_signature'][source]
        require(e['head'] == HEAD and e['step'] == 2 and e['state_key'] == 'ema' and e['pins']['parent_ema_sha256'] == EMA, 'parent signature')
        require(set(doc['signature_files'][source]) == set(e['files']), 'file set')
        for k, h in e['files'].items():
            verified(doc['signature_files'][source][k], h)
    doc['authority_sha256'] = AUTHORITY_SHA256
    return doc


def expected_teacher_signature(source, profile):
    return {'legacy': legacy, 'step2': step2}[profile]()['expected_teacher_signature'][source]


def pool_plan(source, profile):
    auth = {'legacy': legacy, 'step2': step2}[profile]()
    return dict(
        num_shards=1, shards={'0': auth['roster'][source]}, seed_prefix=auth['seed_prefix'][source],
        signature_files=auth['signature_files'][source],
    )


def output_dir(p):
    p = Path(p)
    require(
        p.is_absolute() and p.resolve() == p and p.is_relative_to(J)
        and any(c.startswith(PRE) for c in p.relative_to(J).parts),
        'isolated debug destination',
    )


def _verify_cli(args):
    from w14c_anchor import AUTHORITY_SHA256
    require(Path(args.authority_json) == A and args.expected_authority_sha256 == AUTHORITY_SHA256, 'external authority required')
    require(args.unsafe_debug_only == 1 and args.allow_step0_debug == 0 and args.enable_tbm == 0, 'no production, no step0, no TBM')
    require(args.expected_confidence_head_sha256 == HEAD, 'confidence head not approved')
    if hasattr(args, 'out_dir'):
        output_dir(args.out_dir)
    return step2()


def _bind_parent(args, path):
    require(str(path) == str(PAR / 'ema_eval.pt') and args.expected_parent_ema_sha256 == EMA, 'unapproved parent')
    require(args.expected_parent_step == 2 and args.expected_parent_arm == ARM, 'unapproved step or arm')


def _verify_cli_rnet2_ratio(args, auth):
    expected_ratio = require_rnet2_max_rms_ratio(auth)
    val = getattr(args, 'rnet2_max_rms_ratio', None)
    got = parse_positive_finite_ratio(val, 'rnet2_max_rms_ratio')
    require(got.hex() == expected_ratio.hex(), 'rnet2_max_rms_ratio mismatch vs external authority')
    return expected_ratio


def _verify_cli_ban_attestation(args, auth):
    ba = auth['ban_attestation']
    raw_p = getattr(args, 'ban_attestation_json', None)
    raw_sha = getattr(args, 'expected_ban_attestation_sha256', '')
    require(raw_p is not None and str(raw_p).strip() != '', 'ban_attestation_json required')
    require(isinstance(raw_sha, str) and len(raw_sha) == 64 and raw_sha == raw_sha.lower(), 'expected_ban_attestation_sha256 required')
    p = Path(raw_p)
    require(p.is_absolute() and p.resolve() == p and str(p) == ba['path'], 'unapproved ban_attestation_json path')
    require(raw_sha == ba['sha256'], 'unapproved expected_ban_attestation_sha256')
    verified(p, raw_sha)
    return ba


def _verify_cli_template_snapshot(args, auth):
    ts = auth['template_snapshot']
    raw_p = getattr(args, 'template_snapshot_json', None)
    raw_sha = getattr(args, 'expected_template_snapshot_sha256', '')
    require(raw_p is not None and str(raw_p).strip() != '', 'template_snapshot_json required')
    require(isinstance(raw_sha, str) and len(raw_sha) == 64 and raw_sha == raw_sha.lower(), 'expected_template_snapshot_sha256 required')
    p = Path(raw_p)
    require(p.is_absolute() and p.resolve() == p and str(p) == ts['path'], 'unapproved template_snapshot_json path')
    require(raw_sha == ts['sha256'], 'unapproved expected_template_snapshot_sha256')
    verified(p, raw_sha)
    return ts


def verify_student(args):
    auth = _verify_cli(args)
    _bind_parent(args, args.init_from_stage1_ema)
    require(str(args.expected_parent_dir) == str(PAR), 'parent directory required')
    _verify_cli_ban_attestation(args, auth)
    _verify_cli_template_snapshot(args, auth)
    _verify_cli_rnet2_ratio(args, auth)
    verify_student_debug_size(auth, getattr(args, 'crop_size', None), getattr(args, 'full_max_tokens', None))
    return auth


def verify_schedule(args):
    auth = _verify_cli(args)
    require(args.stage_tag == 'STAGE2_DEBUG_SMOKE' and args.world_size == 2 and args.main_per_rank == 4 and args.total_steps == 3 and args.seed == 20261231, 'schedule approval')
    require(args.verify_real_pkl_bytes == 1 and args.force_onehop_on_last_step == 1, 'schedule input policy')
    return auth


def verify_teacher(args, source):
    auth = _verify_cli(args)
    _bind_parent(args, args.ckpt_path)
    _verify_cli_rnet2_ratio(args, auth)
    require(args.shard_id == 0 and args.num_shards == 1 and args.n_cycle == 4 and args.n_step == 200, 'unauthorized sampler or shard')
    require(args.seed_prefix == SEEDS[source], 'seed prefix')
    files = auth['signature_files'][source]
    require(str(args.rfm_v4_bindings) == files['rfm_bindings'] and args.expected_rfm_bindings_sha256 == core.EXPECTED_W12_BINDINGS_SHA256, 'wrong RFM binding')
    if source == 'rfam':
        require(args.rfam_acs == ','.join(ROSTER[source]) and args.n_sample == 4, 'rfam plan')
        require(str(args.rfam_jsonl) == files['rfam_index'] and str(args.w4_sha256sums) == files['w4_sha256sums'] and Path(args.a3m_root) == core.W4_DIR, 'rfam source')
    else:
        require(args.hint_ids == ','.join(ROSTER[source]) and args.dance_replicas == 4, 'tfg plan')
        require(str(args.tier1_dir / 'tier1_hints_index.jsonl') == files['tier1_index'], 'tfg source')
        require(not args.explicit_msa_off_arm and str(args.tfg_msa_manifest) == str(W15) and args.expected_tfg_msa_manifest_sha256 == ON, 'unauthorized ON/OFF policy')
        require(not args.msa_off_approval_json and not args.expected_msa_off_approval_sha256, 'ambiguous MSA approval')
    return auth


def check_signature(auth, source, actual):
    expected = auth['expected_teacher_signature'][source]
    paths = auth['signature_files'][source]
    require(set(actual['files']) == set(paths) and all(v['path'] == paths[k] for k, v in actual['files'].items()), 'file path mismatch')
    require(canonical({k: v for k, v in actual.items() if k != 'files'}) == canonical({k: v for k, v in expected.items() if k != 'files'}), 'expected_teacher_signature mismatch')
    core.require_teacher_signature(actual=actual, expected=expected)


def validate_archive(
    ck,
    expected_sd,
    *,
    expected_parent_step=None,
    expected_parent_arm=None,
    expected_parent_host_sha256=HOST,
    expected_use_rfm=True,
    expected_use_rnet2=True,
    expected_prebuild_tbm=True,
    expected_rnet2_max_rms_ratio=None,
    expected_contract_sha256=CONTRACT,
    expected_frozen_sha256=FROZEN,
    allow_general_stage1_step=False,
):
    """In-memory schema & external-authority check (NO hardcoded 0.25, NEVER self-fills ratio from parent!)."""
    import torch
    exp_ratio = parse_positive_finite_ratio(expected_rnet2_max_rms_ratio, 'expected_rnet2_max_rms_ratio')
    require(isinstance(ck, dict) and set(ck) == {'version', 'ema_only', 'step', 'frozen_sha256', 'contract', 'ema'}, 'structured parent schema')
    require(ck['version'] == FORMAT and ck['ema_only'] is True, 'ema_only/version')
    require(type(ck['step']) is int and type(expected_parent_step) is int, 'parent step')
    if allow_general_stage1_step:
        require(ck['step'] == expected_parent_step and ck['step'] >= 1, 'parent step')
    else:
        require(ck['step'] == expected_parent_step == 2, 'parent step')
    require(expected_parent_host_sha256 == HOST and expected_parent_arm == ARM, 'parent host or arm')
    contract = ck['contract']
    require(isinstance(contract, dict) and set(contract) == {'config', 'manifest', 'format', 'world_size', 'frozen_sha256'}, 'nested contract')
    require(contract['format'] == FORMAT and type(contract['world_size']) is int and contract['world_size'] == 2, 'contract version or world')
    require(contract['frozen_sha256'] == ck['frozen_sha256'] == expected_frozen_sha256, 'frozen host')
    cfg, m = contract['config'], contract['manifest']
    require(cfg['arm'] == ARM and cfg['seed'] == 20261230 and cfg['total_steps'] == 3500 and cfg['crop_size'] == cfg['full_max_tokens'] == 512, 'approved stage1 config')
    require(cfg['enable_tbm'] is False and m['tbm_build_id'] == 'DORMANT', 'dormant bridge')
    for k, v in [('use_rfm', expected_use_rfm), ('use_rnet2', expected_use_rnet2), ('prebuild_tbm_bridge', expected_prebuild_tbm), ('enable_rna_msa', True), ('deterministic', True)]:
        require(cfg[k] is v is True, 'switch ' + k)
    require('rnet2_max_rms_ratio' in cfg, 'parent config missing rnet2_max_rms_ratio')
    parent_ratio = parse_positive_finite_ratio(cfg['rnet2_max_rms_ratio'], 'parent rnet2_max_rms_ratio')
    require(parent_ratio.hex() == exp_ratio.hex(), f'parent rnet2_max_rms_ratio mismatch: parent={parent_ratio} != authorized={exp_ratio}')
    require(sha(canonical(contract)) == expected_contract_sha256, 'nested contract config/manifest digest')
    sd = ck['ema']
    require(isinstance(sd, dict) and len(sd) == 3831 and set(sd) == set(expected_sd), 'parent key set')
    for k, t in sd.items():
        e = expected_sd[k]
        require(isinstance(t, torch.Tensor) and t.shape == e.shape and t.dtype == e.dtype and t.layout == torch.strided and bool(torch.isfinite(t).all()), 'tensor ' + k)
        if k.startswith('tbm_bridge.'):
            require(torch.equal(t.detach().cpu(), e.detach().cpu()), 'bridge changed ' + k)
    return sd, ck['step'], contract


def validate_archive_for_authority(ck, expected_sd, auth):
    """Validate ANY Stage 1 parent archive (0.25 smoke OR future 0.75 Stage 1 EMA@2500/3500) using ONLY external authority fields."""
    require(isinstance(auth, dict) and isinstance(auth.get('parent'), dict), 'external authority missing parent block')
    par = auth['parent']
    exp_ratio = require_rnet2_max_rms_ratio(auth)
    return validate_archive(
        ck,
        expected_sd,
        expected_parent_step=par.get('step'),
        expected_parent_arm=par.get('arm'),
        expected_parent_host_sha256=par.get('host'),
        expected_use_rfm=True,
        expected_use_rnet2=True,
        expected_prebuild_tbm=True,
        expected_rnet2_max_rms_ratio=exp_ratio,
        expected_contract_sha256=par.get('contract_sha256'),
        expected_frozen_sha256=par.get('frozen'),
        allow_general_stage1_step=True,
    )


def metadata():
    import stat
    m = core.parse_sha256sums_bytes(verified(PAR / 'SHA256SUMS', SUM))
    require(set(m) == {'metadata.json', 'state.pt', 'ema_eval.pt'} and m['ema_eval.pt'] == EMA, 'external manifest')
    require({p.name for p in PAR.iterdir()} == set(m) | {'SHA256SUMS'}, 'checkpoint directory membership')
    doc = core.strict_json_loads(verified(PAR / 'metadata.json', m['metadata.json']))
    require(set(doc) == {'contract', 'ranks', 'shared_sha256', 'step'} and type(doc['step']) is int and doc['step'] == 2, 'metadata/step')
    require(sha(canonical(doc['contract'])) == CONTRACT and doc['shared_sha256'] == 'abda09c1abe9a1ab623271d5adb2693ca1e09b7aba9f8d49f9b177423b88237f', 'metadata binding')
    require([r['rank'] for r in doc['ranks']] == [0, 1] and all(r['cursor']['next_step'] == 3 for r in doc['ranks']), 'metadata ranks/cursor')
    state = PAR / 'state.pt'
    require(state.resolve() == state and stat.S_ISREG(state.stat().st_mode) and core.sha256_file(state) == m['state.pt'], 'full state archive digest')
    return m, doc


def open_parent(model, auth, *, host_sha=HOST):
    import io, torch
    require(auth == step2() and host_sha == HOST, 'external approved parent required')
    exp_ratio = require_rnet2_max_rms_ratio(auth)
    model_ratio = parse_positive_finite_ratio(getattr(model, 'rnet2_max_rms_ratio', None), 'model.rnet2_max_rms_ratio')
    require(model_ratio.hex() == exp_ratio.hex(), 'model rnet2_max_rms_ratio mismatch vs external authority')
    require(str(model.frozen_sha256) == FROZEN and model.verify_frozen_intact(), 'loaded model frozen parameters')
    require(model.use_rfm_branch and model.use_rnet2_s_only and model.prebuild_tbm_bridge, 'loaded switches')
    require(model.checkpoint_diagnostics()['rnet2_z_params'] == 0, 'S only')
    core.verify_confidence_head_sha256(model.host, HEAD, stage='before_parent')
    m, meta = metadata()
    raw = verified(PAR / 'ema_eval.pt', m['ema_eval.pt'])
    ck = torch.load(io.BytesIO(raw), weights_only=True, map_location='cpu')
    del raw
    loaded, step, ct = validate_archive(
        ck,
        model.trainable_state_dict(),
        expected_parent_step=2,
        expected_parent_arm=ARM,
        expected_parent_host_sha256=host_sha,
        expected_rnet2_max_rms_ratio=exp_ratio,
    )
    require(step == meta['step'] and canonical(ct) == canonical(meta['contract']), 'EMA/metadata discrepancy')
    model.load_trainable_state_dict(loaded)
    after = model.trainable_state_dict()
    require(set(after) == set(loaded) and all(torch.equal(after[k].detach().cpu(), v) for k, v in loaded.items()), 'post-load state')
    require(model.verify_frozen_intact(), 'frozen drift')
    core.verify_confidence_head_sha256(model.host, HEAD, stage='after_parent')
    return step, EMA, ct


def load_student_parent(model, args, auth):
    require(verify_student(args) == auth, 'authorization changed at load')
    return open_parent(model, auth)


EVAL_RNET = '913568309241cff2061313d662c2d3d1188f1892c458ae1d41b23cd584af144e'
PANEL = J / 'authority/NON_PRODUCTION_DEBUG_panel.jsonl'


def eval_cli(out_dir, device='cpu'):
    a = step2()
    ratio = require_rnet2_max_rms_ratio(a)
    return [
        '--panel', str(PANEL), '--approved_panel_sha256', a['eval']['panel_sha256'], '--tag', PRE + 'w14c_6u79',
        '--out_dir', str(out_dir), '--device', device, '--expected_rnet2_manifest_sha256', EVAL_RNET,
        '--unsafe_debug_only', '1', '--ckpt', str(PAR / 'ema_eval.pt'), '--expected_parent_step', '2',
        '--expected_parent_arm', ARM, '--expected_parent_ema_sha256', EMA, '--expected_confidence_head_sha256', HEAD,
        '--authority_json', str(A), '--expected_authority_sha256', a['authority_sha256'],
        '--rnet2_max_rms_ratio', str(ratio),
        '--seed_prefix', 'W14C_381_EVAL', '--n_cycle', '10', '--n_sample', '5', '--n_step', '200',
    ]


def verify_eval(args):
    auth = _verify_cli(args)
    _bind_parent(args, args.ckpt)
    _verify_cli_rnet2_ratio(args, auth)
    require(not args.teacher_signature_json and not args.expected_teacher_signature_sha256, 'no self-supplied actual/expected pairs')
    require(args.panel == PANEL and args.approved_panel_sha256 == auth['eval']['panel_sha256'], 'external eval panel')
    require(args.use_rfm == args.use_rnet2 == args.enable_rna_msa == 1 and not args.allow_custom_rna_msa_index, 'eval inputs')
    require(args.rfm_v4_mode == 'eval_full' and args.rfm_v4_bindings == core.FULL6107_BINDINGS_PATH and
            args.expected_rfm_bindings_sha256 == core.EXPECTED_FULL6107_BINDINGS_SHA256, 'approved Full6107 only')
    require(args.expected_rnet2_manifest_sha256 == EVAL_RNET and
            args.rnet2_search_dirs == ','.join(auth['eval']['rnet_dirs']), 'RNet2 binding')
    require(args.rna_msa_index_json == core.PHASE0 / 'stage0_shards/rna_msa_sequence357.json', 'MSA357')
    require(not args.run_pure_repair and not args.trunk_only and (args.n_cycle, args.n_sample, args.n_step) == (10, 5, 200) and
            args.seed_prefix == 'W14C_381_EVAL' and args.large_token_threshold == 800, 'eval procedure')
    require(not args.oof_approval_json and not args.rfm_v4_folds and not args.tbm_approval_json, 'competing eval policy')
    return auth
