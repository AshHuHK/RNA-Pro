"""§381 admission checks for the externally approved isolated W14c runs only.

Transport checks and semantic checks are separate. No train/production profile.
Historic CPU fixtures have independently pinned source receipts. They cannot be
used by the schedule CLI, by its replay function, or in live teacher runs.
"""
from __future__ import annotations

import hashlib
import io
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np

import stage2_s2fix369_core as core

X = Path(__file__).resolve().parent
J = X.parent
WB = core.HUB / "node4090/w14b_stage2_s2fix369_2/gpu_smoke_out"
PREFIX = "NON_PRODUCTION_DEBUG_"
EXCLUSION = "T1_RMDB_CLASSIC_046_ETOBCR_SHP_0002_shape"
RF_SEED = "W14B_GPU_SMOKE_RFAM_ACC"
TF_SEED = "W14_S2FIX369_TFG"
# Separate immutable historical evidence. F is §381's published ACCEPT-only
# projection of a five-row artifact. R covers the §377 quality/eligibility test.
HISTORY = {
    "F": ("rfam", "rfam_v3_accept_probe", RF_SEED,
          "3d3f48336d19070cd4ad6e22d8621707269162380a9c88cec83b59b1f4d3c60f",
          "09d81787dbe26c5509c13a1ff66d1a8191a4fa3b227373a682debdf707cadceb"),
    "T": ("tfg", "tfg_v3_smoke_accept", TF_SEED,
          "e5e26fbe97d0e06fad6f6c6570b1635e8396a405db1834e7ba0ae5165e87388a",
          "a1285b5014b1c8996c34853a4de6b53aa70b4c81daf3dfe19b2cef9d141ae4b5"),
    "J": ("tfg", "tfg_v3_smoke", "W14B_GPU_SMOKE_TFG",
          "31f7d755a1ff53279d4750de0bcf6ec93fd2de70941561faf23d399ed9accb89",
          "355573b9c6997538076dee4af19aea4574ce3fcea6bc5dff1002c31eb94e2d89"),
    "R": ("rfam", "rfam_v3_smoke", "W14B_GPU_SMOKE_RFAM",
          "fa384eb49db57195e2127b77c282bc861dee6fbde2c1c9197986c21ecf5752cb",
          "c8009fb07db26a12606f580b7386295ea93b69cea2489c1aba944780514185c5"),
}
OLD_SAMPLERS = {
    "J": "38441feef3169756cf79b6dc2b61c74b9cd9f297577fcde23e4d2edfad7d0999",
    "R": "52fa72faa824c34717afcc559cf0832c0d25cc10bd25d377c4503819b1a899aa",
}


def require(condition, label):
    if not condition:
        raise ValueError("W14c/" + label)


def equal(actual, expected, label):
    # JSON primitive types are part of the contract (False != 0, 1 != 1.0).
    require(core.strict_json_dumps(actual) == core.strict_json_dumps(expected), label)


def fields(obj, expected, label):
    require(type(obj) is dict, label + ": object")
    for key, value in expected.items():
        require(key in obj, label + ": missing " + key)
        equal(obj[key], value, label + ": " + key)


def authority_module():
    import w14c_authority as wa
    require(Path(wa.__file__).resolve() == X / "w14c_authority.py", "authority import")
    return wa


def _auth(source, profile):
    wa = authority_module()
    if profile == "step2":
        auth = wa.step2()
    else:
        require(profile in HISTORY and HISTORY[profile][0] == source, "historical source/profile")
        auth = deepcopy(wa.legacy())
        if profile in OLD_SAMPLERS:
            auth["expected_teacher_signature"][source]["pins"]["sampler_policy_sha256"] = OLD_SAMPLERS[profile]
        if source == "tfg":
            auth["roster"][source] = ["T1_XSI_KTA_PMC4755865", EXCLUSION]
        elif profile == "R":
            auth["roster"][source] = ["RF00005", "RF01315", "RF02334"]
    return auth


def historical_options(profile):
    """External immutable expectations for legacy regression tests only."""
    source = HISTORY[profile][0]
    sig = _auth(source, profile)["expected_teacher_signature"][source]
    return dict(authority_profile=profile, expected_teacher_signature=sig,
                expected_confidence_head_sha256=sig["head"])


def historical_data(profile):
    source, directory, _, msha, ssha = HISTORY[profile]
    prefix = PREFIX + source + "_teacher_"
    mp = WB / directory / (prefix + "manifest_shard0.jsonl")
    sp = WB / directory / (prefix + "summary_shard0.json")
    rows = [core.strict_json_loads(line) for line in core.read_verified_bytes(mp, msha).splitlines()]
    summary = core.strict_json_loads(core.read_verified_bytes(sp, ssha))
    fields(summary, dict(manifest_jsonl=str(mp), manifest_sha256=msha, batch_sealed=True), "historical seal")
    if profile == "F":
        rows = [r for r in rows if r["rfam_ac"] == "RF00167"]
    return rows, summary


def _check_signature(obj, sig, paths, label):
    fields(obj, dict(pins=sig["pins"]), label)
    actual = obj.get("teacher_signature")
    require(type(actual) is dict, label + ": missing teacher_signature")
    require(set(paths) == set(sig["files"]), label + ": authorised file set")
    pinned = dict(sig, files={k: {"path": str(paths[k]), "sha256": h} for k, h in sig["files"].items()})
    # Match exact paths before opening any file named by a candidate record.
    fields(actual, pinned, label + ": teacher_signature")
    equal(actual, pinned, label + ": unexpected teacher_signature fields")
    core.require_teacher_signature(actual=actual, expected=sig)


def _allowed_path(path, roots, label):
    p = Path(path)
    require(p.is_absolute() and p.resolve() == p and
            any(root in p.parents for root in roots) and p.name.startswith(PREFIX), label)
    return p


def _evidence_paths(row, key, root, source, historical_row):
    pid = row["pdb_id"]
    native = key + "_native.npz" if source == "rfam" else PREFIX + pid + "_guided_unrepaired.npz"
    npz = root / (PREFIX + "native_predictions") / native
    pkl = root / (PREFIX + "bioassemblies") / (PREFIX + pid + ".pkl.gz")
    for k, path in (("native_npz", npz), ("bioassembly_pkl", pkl)):
        require(row.get(k) == str(path) and path.resolve() == path and root in path.parents,
                "export path " + k)
        core.require_hex64(row.get(k + "_sha256"), name=k + "_sha256", reject_monotone=True)
        if historical_row is not None:
            fields(row, {k: historical_row[k], k+"_sha256": historical_row[k+"_sha256"]},
                   "pinned historical export")


def _read_rnet(seqs, signed_manifest):
    """Inventory, requested chain bytes and fp16 s-only tensors. No z access."""
    dirs = [core.W4_DIR/"rnet2_s_only", core.W5_DIR/"tier1_tfg_hints_pack/rnet2_s_only_backfill",
            core.HUB/"nodeA/rnet2_cache_w0_46", core.PHASE0/"rnet2_v4_union744"]
    hashes = [core.sha256_seq_rna(s) for s in seqs]
    inventory, bound = [], {}
    for d in dirs:
        pin = core.PINNED_RNET2_DIR_ANCHORS[str(d)]
        mf = d / pin["manifest_name"]
        data = core.strict_json_loads(core.read_verified_bytes(mf, pin["manifest_sha256"]))
        equal(data["weights_sha256"], core.EXPECTED_RNET2_WEIGHT_SHA256, "RNet2 weights")
        sums = {}
        if "sums_sha256" in pin:
            sums = core.parse_sha256sums_bytes(core.read_verified_bytes(d/"SHA256SUMS", pin["sums_sha256"]))
        items = {it["seq_sha256"]: it for it in data.get("items", [])}
        if not items:
            items = {Path(k).stem: {"npz_sha256": v} for k,v in sums.items()
                     if k.startswith("chains/") and k.endswith(".npz")}
        require(items, "RNet2 empty inventory")
        inventory.append(dict(path=str(mf), sha256=pin["manifest_sha256"],
                              sums_sha256=pin.get("sums_sha256"), n_bound_chains=len(items)))
        for h, seq in zip(hashes, seqs):
            if h not in items:
                continue
            item = items[h]
            rel = f"chains/{h}.npz"
            sha = item["npz_sha256"]
            if rel in sums:
                equal(sums[rel], sha, "RNet2 inventory conflict")
            raw = core.read_verified_bytes(d/rel, sha)
            with np.load(io.BytesIO(raw), allow_pickle=False) as z:
                arr = z["s_rnet"]
                require(int(z["seq_len"]) == len(seq) and arr.shape == (len(seq),384)
                        and arr.dtype == np.float16 and np.isfinite(arr).all(), "RNet2 tensor")
                tensor_sha = core.sha256_bytes(np.ascontiguousarray(arr, dtype="<f2").tobytes())
            if h in bound:
                equal(bound[h]["npz_sha256"], sha, "RNet2 contradictory chain bindings")
            else:
                bound[h] = dict(seq_sha256=h, length=len(seq), npz_path=str(d/rel), npz_sha256=sha,
                                fp16_tensor_sha256=tensor_sha, fp32_s_sha256=item.get("fp32_s_sha256"))
    equal(core.canonical_json_sha256(inventory), signed_manifest, "RNet2 manifest")
    n = sum(map(len, seqs))
    return dict(chain_receipts=[bound[h] for h in hashes], rnet2_manifest_sha256=signed_manifest,
                dropped_by_slot_p=False, has_rnet2=True, n_masked_dup=0, n_masked_overlen=0,
                n_masked_unknown_base=0, n_masked_unverified_pos=0, n_rna_tokens=n,
                n_valid_tokens=n, rnet2_z_allocated=False)


def _read_prior(seqs, rfm_key, signed_bindings):
    equal(signed_bindings, core.EXPECTED_W12_BINDINGS_SHA256, "prior W12")
    hashes, lens = [core.sha256_seq_rna(s) for s in seqs], list(map(len,seqs))
    route, view, length = core.classify_rfm_route_and_view(lens)
    if route == "OFF":
        return dict(rfm_key=None, rfm_used=False, rfm_route=route, rfm_view=view, layout_len=length,
                    bindings_sha256=signed_bindings)
    binding = core.strict_json_loads(core.read_verified_bytes(
        core.DEFAULT_W12_BINDINGS_PATH, signed_bindings))["bindings"][rfm_key]
    starts = [0] if length <= 1024 else [0, length-1024]
    fields(binding, dict(pdb_id=rfm_key, target_chain_shas=hashes, target_chain_lengths=lens,
                         window_mode=view, window_starts=starts, model_sha256=core.EXPECTED_W12_CKPT_SHA256,
                         mode="full", teacher="full", temp_T=1.), "prior binding")
    raw = core.read_verified_bytes(Path(binding["npz_path"]), binding["file_sha256"])
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        valid, pair = z["rfm_valid"], z["rfm_pair"]
        n = sum(lens)
        require(valid.dtype == np.bool_ and valid.shape == (n,n) and pair.shape == (n,n,24)
                and np.isfinite(pair).all() and not np.any(pair[~valid, :20]), "prior tensors")
        equal(core.strict_json_loads(z["chain_shas"].item()), hashes, "prior chain shas")
        equal(z["window_starts"].tolist(), starts, "prior starts")
        for k in ("model_sha256", "teacher", "pdb_id", "window_mode", "temp_T"):
            equal(z[k].item(), binding[k], "prior " + k)
        equal(z["msa_policy"].item(), "PHYSICALLY_DISABLED_ZERO_MSA_V4", "prior MSA")
        offsets = np.cumsum([0]+[v+8 for v in lens[:-1]])
        pos = np.concatenate([np.arange(v)+off for off,v in zip(offsets,lens)])
        bits = sum(((pos>=start)&(pos<start+1024)).astype(np.uint8)<<i for i,start in enumerate(starts))
        require(np.array_equal(bits, z["window_bits"]), "prior window bits")
        observed = (bits[:,None] & bits[None,:]) != 0
        np.fill_diagonal(observed,False)
        require(np.array_equal(valid,observed), "prior pair mask")
    return dict(rfm_key=rfm_key, rfm_used=True, rfm_route=route, rfm_view=view, layout_len=length,
                prior_source="rfmv4_nomsa_full_"+view, npz_file_sha256=binding["file_sha256"],
                model_sha256=core.EXPECTED_W12_CKPT_SHA256, bindings_sha256=signed_bindings,
                crosswalk_sha256=core.CROSSWALK369_SHA256, n_valid_pairs=int(valid.sum()))


def _tape(rows, key):
    """Independent CPU replay of MSADrawTape, 4 cycles, cutoff 16384, lower bound 1."""
    import torch
    h = hashlib.sha256()
    digests = hashlib.sha256()
    h.update(f"S={rows!r};cutoff=16384;".encode())
    for i in range(4):
        g = torch.Generator(device="cpu")
        g.manual_seed(int.from_bytes(hashlib.sha256(f"{key}|msa_draw|cyc={i}".encode()).digest()[:8], "little"))
        k = int(torch.randint(1, rows+1, (1,), generator=g).item())
        indices = torch.randperm(rows, generator=g)[:min(k,16384)].numpy()
        data = indices.astype("<i8",copy=False).tobytes()
        h.update(f"cycle_indices[{i}]:{indices.dtype}:{indices.shape}:".encode()+data)
        digests.update(hashlib.sha256(f"{indices.dtype}{indices.shape}".encode()+data).hexdigest().encode())
    h.update(f"lower_bound=1;n_cycle=4;seed_tag={key!r};tape_sha256={digests.hexdigest()!r};".encode())
    return h.hexdigest()


def _msa(seqs, raw_msa, key):
    # Featurization requires centre labels only, no CCD or model/host import.
    from protenix.data.msa.msa_featurizer import InferenceMSAFeaturizer
    lens = list(map(len,seqs))
    centres = np.recarray(sum(lens), dtype=[("asym_id_int", "i4"), ("chain_id", "U8"),
                     ("res_id", "i4"), ("centre_atom_mask", "?")])
    centres.asym_id_int = np.repeat(np.arange(len(seqs)), lens)
    centres.chain_id = np.repeat([chr(65+i) for i in range(len(seqs))], lens)
    centres.res_id = np.concatenate([np.arange(1,l+1) for l in lens])
    centres.centre_atom_mask = True
    entries = []
    for i,s in enumerate(seqs):
        rna = dict(sequence=s,count=1)
        if raw_msa:
            rna["unpairedMsa"] = raw_msa[i].decode()
        entries.append({"rnaSequence":rna})
    result = InferenceMSAFeaturizer.make_msa_feature(
        bioassembly=entries, atom_array=centres, msa_pair_as_unpair=True, use_rna_msa=bool(raw_msa))
    arr = np.ascontiguousarray(result["msa"], dtype="<i8")
    require(arr.ndim == 2 and arr.shape[0] >= 1 and arr.shape[1] == sum(lens), "MSA shape")
    count = core.extract_msa_raw_int_counters(result)["rna_unpair_num_alignments"] if raw_msa else 0
    return dict(msa_rows=int(arr.shape[0]), msa_feature_sha256=core.sha256_bytes(arr.tobytes()),
                msa_tape_sha256=_tape(int(arr.shape[0]), key), rna_unpair_num_alignments=count)


def _verify_msa(row, source, key, ref, seqs, auth, profile, seed):
    raw, receipts = [], []
    sig = auth["expected_teacher_signature"][source]
    paths = auth["signature_files"][source]
    on = source == "rfam" or profile == "step2"
    fields(row, {"req_rna_msa":on}, "MSA authorization")
    require(not any(k in row for k in ("force_rna_msa","drop_rna_msa","use_rna_msa","msa_source")),
            "teacher MSA routing override")
    if source == "rfam":
        sums = core.parse_sha256sums_bytes(core.read_verified_bytes(
            Path(paths["w4_sha256sums"]), sig["files"]["w4_sha256sums"]))
        rel = ref["a3m_relpath"]
        path = core.W4_DIR / rel
        entries = [dict(a3m_path=str(path), a3m_sha256=sums[rel], seq_sha256=ref["seq_sha256"])]
        require(not any(k in row for k in ("msa_off_approved","msa_off_approval_sha256","rna_msa_chains")),
                "unexpected Rfam OFF/chain fields")
    else:
        approval = auth["msa_on_sha256"] if on else auth["msa_off_sha256"]
        fields(row, dict(msa_off_approved=not on, msa_off_approval_sha256=None if on else approval),
               "MSA OFF approval")
        equal(sig["pins"]["msa_manifest_sha256"], approval, "MSA approval pin")
        if on:
            mapping = core.strict_json_loads(core.read_verified_bytes(Path(paths["tfg_msa_manifest"]),approval))
            entries = mapping[key]
        else:
            entries = []
    equal(len(entries), len(seqs) if on else 0, "A3M chain count")
    for i, entry in enumerate(entries):
        path = Path(entry["a3m_path"])
        require(path.resolve() == path and entry["seq_sha256"] == core.sha256_seq_rna(seqs[i]),
                "A3M reference identity")
        data = core.read_verified_bytes(path, entry["a3m_sha256"], label="A3M")
        raw.append(data)
        info = dict(a3m_path=str(path), **core.verify_a3m_bytes_and_query(data, seqs[i]))
        if source == "rfam":
            equal(row.get("a3m_info"),info,"Rfam A3M receipt")
        else:
            receipts.append(dict(chain_idx=i,seq_sha256=entry["seq_sha256"],**info))
    if source == "tfg":
        equal(row.get("rna_msa_chains"),receipts,"TFG A3M receipts")
    expected = _msa(seqs, raw, seed+"|"+key+"|MSA")
    if profile in ("T","J") and "msa_rows" not in row:
        # The pinned W14b TFG writer did not export the merged row count.
        # Both feature and tape are nonetheless independently reconstructed.
        expected.pop("msa_rows")
    fields(row, expected, "MSA replay")
    nonq, depth = core.depth_features(req_rna_msa=on, msa_raw=expected if on else {})
    fields(row, dict(rna_nonq_depth=nonq, depth_feat_raw=depth, depth_feat_hex=depth.hex()), "MSA depth")
    return expected


def _verify_features(row, source, key, ref, seqs, auth, profile, seed, rfm_key):
    fields(row, dict(domain="RNA", release_date=core.GLOBAL_CUTOFF_DATE, sequences=seqs),
           "source identity")
    sig = auth["expected_teacher_signature"][source]
    pins = sig["pins"]
    for label in ("rfm_v4_prior","rnet2_stats"):
        require(type(row.get(label)) is dict, "missing "+label)
    if source == "rfam" or profile == "step2" or "sampler_policy" in row:
        equal(core.canonical_json_sha256(row.get("sampler_policy")),pins["sampler_policy_sha256"],"sampler")
        fields(row["sampler_policy"],dict(n_cycle=4,n_step=200,seed_prefix=seed), "sampler")
    prior = _read_prior(seqs,rfm_key,pins["rfm_v4_full_bindings_sha256"])
    equal(row["rfm_v4_prior"], prior, "rfm_v4_prior")
    rnet = _read_rnet(seqs,pins["rnet2_manifest_sha256"])
    equal(row["rnet2_stats"], rnet, "rnet2_stats")
    msa = _verify_msa(row,source,key,ref,seqs,auth,profile,seed)
    return dict(**msa, rfm=core.canonical_json_sha256(prior), rnet2=core.canonical_json_sha256(rnet))


def _eligible(ref, source):
    seqs = [ref["sequence"]] if source == "rfam" else ref["sequences"]
    seqs = [s.strip().upper().replace("T","U") for s in seqs]
    if source == "tfg":
        core.require_valid_cutoff_date(ref["release_or_pub_date"], ctx="tier1")
        if ref["modality"] in core.INELIGIBLE_DEFAULT_MODALITIES:
            return seqs, "independent_validation_rdat_2d_excluded_by_default"
    return seqs, core.check_canonical_rna_eligibility(seqs,min_len=30,max_len=1500)[1]


def _check_exclusion(item, reason, n):
    fields(item,dict(outcome="INELIGIBLE",ineligible_reason=reason,length=n),"eligibility")
    require(not any(k in item for k in ("rejection_reasons","expected_mode_tags","native_npz",
            "native_npz_sha256","bioassembly_pkl","bioassembly_pkl_sha256","export_pdb_id",
            "selection_meta","gates","rfm_v4_prior","rnet2_stats","sequences","msa_feature_sha256")),
            "ineligible target has emitted evidence")
    equal(item.get("n_modes_emitted",0),0,"ineligible target has modes")


GUIDE_SHA = "f4d7bf9e9b047898d0e0760e9827ed3949258677473341957d42ca1a33733a7f"


def verify_guide(row, ref, paired, approved):
    # Only signed single-reagent DMS guides are read for the current profile.
    # Matching SHAPE IDs are metadata-only and cannot also be teacher targets.
    mod = ref["modality"]
    pair = paired.get(ref.get("seq_sha256"))
    partners = [] if pair is None else pair["dms_hints" if mod=="chemical_probing_1d_shape" else "shape_hints"]
    require(not set(approved).intersection(partners), "SHAPE/DMS partner overlap")
    evidence = dict(in_same_seq_shape_dms_26_pairs=pair is not None,source_asset_id=ref["source_asset_id"],
                    holdout_isolated_from_selection=True,holdout_reagent_never_read=True,
                    partner_hints=partners,validation_holdout_meta=ref.get("validation_holdout_meta") or {})
    fields(row,dict(in_same_seq_shape_dms_26_pairs=pair is not None,same_seq_pair_evidence=evidence),
           "TFG holdout isolation")
    if row["conformer_tag"]=="guided_top1":
        guide = core.strict_json_loads(core.read_verified_bytes(J/"auth"/(PREFIX+"guide381.json"),GUIDE_SHA))
        item = guide["items"][ref["hint_id"]]
        fields(ref,dict(modality="chemical_probing_1d_dms",payload_sha256=item["payload_sha256"],
                        release_or_pub_date=item["release_date"]), "DMS signed guide")
        core.read_verified_bytes(core.W5_DIR/"tier1_tfg_hints_pack"/ref["payload_relpath"],ref["payload_sha256"])
        fields(row.get("selection_meta"),dict(guide_edges=item["guide_edges"],n_guide_edges=item["n_guide_edges"]),
               "DMS guide evidence")


def _targets(summary, approved, refs, cw, common, sig, paths):
    records = summary.get("target_records")
    require(type(records) is list and records, "TFG empty target_records")
    require(all(type(x) is dict for x in records), "TFG malformed target_records")
    equal([x.get("hint_id") for x in records], approved, "TFG target roster")
    fields(summary, dict(n_planned_targets=len(approved), same_seq_shape_dms_audit_n_pairs=
                         core.audit_same_seq_shape_dms_pairs(list(refs.values()))["n_shared_seq_shas"]),
           "TFG summary")
    modes = []
    targets = {}
    for record in records:
        hid = record["hint_id"]
        ref = refs[hid]
        fields(record, dict(common,modality=ref["modality"]),"TFG target")
        seqs, reason = _eligible(ref,"tfg")
        st = record.get("outcome")
        require(st in ("ACCEPT","REJECT","INELIGIBLE"), "TFG target outcome")
        if reason is not None:
            _check_exclusion(record, reason, sum(map(len,seqs)))
            _check_signature(record,sig,paths,"TFG exclusion")
        else:
            require(st in ("ACCEPT","REJECT") and "ineligible_reason" not in record,
                    "TFG false exclusion")
            tags, links = core.derive_expected_tfg_modes_from_crosswalk(ref, cw[hid])
            require(len(tags)>0,"TFG empty mode set")
            fields(record,dict(expected_mode_tags=tags,n_modes_emitted=len(tags)),"TFG planned modes")
            require(type(record.get("rejection_reasons")) is list and
                    (bool(record["rejection_reasons"]) == (st == "REJECT")), "TFG target outcome/reasons")
            modes.extend((hid,tag,links[tag.lower()]) for tag in tags)
        targets[hid] = record
    return targets, modes


def validate(source, manifests, manifest_shas, summaries, summary_shas, profile, expected_sig,
             head, unsafe_debug_only, refs, cw=None):
    """Read the externally bound roster, all transport artifacts, then the actual tensors.

    A single shard is the complete approved set for both isolated profiles.
    Production and other shard plans are on HOLD pending external approval.
    """
    require(unsafe_debug_only is True, "production HOLD")
    require(type(expected_sig) is dict and expected_sig, "external expected_teacher_signature required")
    auth = _auth(source,profile)
    sig = auth["expected_teacher_signature"][source]
    paths = auth["signature_files"][source]
    equal(expected_sig,sig,"external signature not approved")
    equal(head,auth["expected_head_sha256"],"external head")
    approved = auth["roster"][source]
    require(approved and len(approved)==len(set(approved)) and all(k in refs for k in approved),
            "external roster")
    legacy = profile in HISTORY
    seed = HISTORY[profile][2] if legacy else auth["seed_prefix"][source]
    old = {}
    if legacy:
        originals, _ = historical_data(profile)
        old = {r["pdb_id"]:r for r in originals}
    roots = (J,WB/HISTORY[profile][1]) if legacy else (J,)
    require(manifests and len(manifests)==1, "single authorised manifest required")
    mp = _allowed_path(manifests[0], roots, "manifest path")
    norm = core.validate_external_digest_map(manifests,manifest_shas,label=source+"_manifests")
    raw = core.read_verified_bytes(mp, norm[str(mp)], label="teacher manifest")
    rows = [core.strict_json_loads(line) for line in raw.splitlines()]
    require(rows and all(type(r) is dict for r in rows), "empty or malformed manifest")
    common = dict(contract_version=core.CONTRACT_VERSION, package_edition=(
        "W14b_S2FIX369_2" if legacy else core.PACKAGE_EDITION), NON_PRODUCTION_DEBUG=True)
    header = dict(common,shard_id=0,num_shards=1,seed_prefix=seed)
    if not legacy:
        header["authority_sha256"] = auth["authority_sha256"]
        authority_module().output_dir(mp.parent)
    summary = None
    norm_s = {}
    if profile not in ("F","R") or summaries is not None or summary_shas is not None:
        require(summaries and len(summaries)==1,"single authorised summary required")
        sp = _allowed_path(summaries[0],roots,"summary path")
        require(sp.parent == mp.parent and sp!=mp, "summary path/batch mismatch")
        norm_s = core.validate_external_digest_map(summaries,summary_shas,label=source+"_summaries")
        summary = core.strict_json_loads(core.read_verified_bytes(sp,norm_s[str(sp)],label="teacher summary"))
        fields(summary,dict(header, schema_version=source+"_teacher_summary_s2fix369_2",
                            batch_sealed=True,conservation_ok=True,manifest_jsonl=str(mp),
                            manifest_sha256=norm[str(mp)]), "summary")
        _check_signature(summary, sig, paths, "summary")
    targets = {}
    modes = []
    if source == "tfg":
        targets, modes = _targets(summary,approved,refs,cw,common,sig,paths)
        paired = {v["seq_sha256"]:v for v in core.audit_same_seq_shape_dms_pairs(list(refs.values()))["pairs"]}
        equal(len(rows), len(modes), "TFG emitted mode count")
        fields(summary,dict(n_conformer_rows=len(rows)),"TFG summary")
        granted = None
        if legacy:
            granted = core.strict_json_loads(core.read_verified_bytes(
                Path(paths["msa_off_approval"]),auth["msa_off_sha256"]))
            fields(granted,dict(scope="tier1_tfg",msa_off_authorized=True,NON_PRODUCTION_DEBUG=True),
                   "OFF authority")
        fields(summary,dict(msa_off_approval=granted), "TFG OFF summary")
    else:
        equal([r.get("rfam_ac") for r in rows],approved,"Rfam target roster")
        if summary is not None:
            fields(summary,dict(n_planned=len(approved)), "Rfam summary")
    proof = {}
    for i,row in enumerate(rows):
        fields(row,dict(header,schema_version=source+"_teacher_manifest_s2fix369_2"),"row")
        _check_signature(row,sig,paths,"row")
        st = row.get("outcome")
        require(st in ("ACCEPT","REJECT","INELIGIBLE"),"row outcome")
        if source == "rfam":
            key = approved[i]
            ref = refs[key]
            pid = rfm_key = "rfam15_"+key.lower()
            fields(row,dict(pdb_id=pid,rfam_id=str(ref.get("rfam_id",""))),"Rfam identity")
        else:
            key,tag,link = modes[i]
            ref = refs[key]
            pid, rfm_key = link["export_pdb_id"], link["rfm_key"]
            target = targets[key]
            fields(row,dict(source_hint_id=key,conformer_tag=tag,pdb_id=pid,export_pdb_id=pid,
                            expected_mode_tags=target["expected_mode_tags"],rfm_key=rfm_key),"TFG mode")
            fields(row,dict(outcome=target["outcome"], rejection_reasons=target["rejection_reasons"],
                            paired_modes_complete=st=="ACCEPT"),"TFG summary vs row")
        seqs, reason = _eligible(ref,source)
        n = sum(map(len,seqs))
        fields(row,dict(length=n),"length")
        if reason is not None:
            _check_exclusion(row,reason,n)
            continue
        require(st in ("ACCEPT","REJECT") and "ineligible_reason" not in row, "false eligibility exclusion")
        if source == "rfam":
            fields(row,dict(clan=str(ref.get("clan",""))),"Rfam clan")
        else:
            fields(row,dict(n_chains=len(seqs)), "TFG chains")
            verify_guide(row, ref, paired, approved)
        root = WB/HISTORY[profile][1] if legacy else mp.parent
        _evidence_paths(row,key,root,source,old[pid] if legacy else None)
        proof[pid] = _verify_features(row,source,key,ref,seqs,auth,profile,seed,rfm_key)
    if summary is not None:
        counts = Counter(x["outcome"] for x in (targets.values() if targets else rows))
        fields(summary,dict(outcome_counts=dict(counts)),"summary")
    meta = dict(summary_sha256s=norm_s, authority_sha256=auth["authority_sha256"],
                planned_targets=approved, feature_receipts=proof,
                teacher_signature_sha256=core.canonical_json_sha256(sig))
    return norm, targets, meta
