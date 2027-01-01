"""Offline sequence-feature boundary. Input arrays retain physical-strand coordinates."""
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch

RESIDUE = {"emb": 1280, "reactivity": 10, "ens_res": 5, "msa_res": 8}
PAIR = {"ens_pair": 1, "msa_pair": 4}


def compose_features(layout, row, feature_dir=None, *, drop=(), require_embedding=False):
    """Channel-first names, channel-last values. Finite, available positions alone contribute."""
    shape = len(layout.coordinates)
    device = layout.tokens.device
    values, available = {}, {}
    for name, width in {**RESIDUE, **PAIR}.items():
        dims = (shape, shape) if name in PAIR else (shape,)
        values[name] = torch.zeros(*dims, width, device=device)
        available[name] = torch.zeros(*dims, device=device, dtype=torch.bool)
    for label, seq in layout.chains.items():
        arrays = {}
        if feature_dir is not None:
            path = Path(feature_dir) / (sha256(seq.encode("ascii")).hexdigest() + ".npz")
            if path.is_file():
                with np.load(path, allow_pickle=False) as bundle:
                    arrays.update({k: bundle[k] for k in bundle.files})
        arrays.update(row.get("features", {}).get(label, {}))
        if require_embedding and "emb" not in arrays:
            raise ValueError(f"Missing 1280-channel RiNALMo embedding for {label}")
        start = layout.index(label, 1)
        span = slice(start, start + len(seq))
        for key, width in {**RESIDUE, **PAIR}.items():
            if key not in arrays or key in drop:
                continue
            x = torch.as_tensor(arrays[key], dtype=torch.float32, device=device)
            dims = (len(seq), len(seq)) if key in PAIR else (len(seq),)
            if width == 1 and tuple(x.shape) == dims:
                x = x[..., None]
            if tuple(x.shape) != (*dims, width) or not x.isfinite().all():
                raise ValueError(f"Bad {key} features for {label}; expected {(*dims, width)} finite values")
            idx = (span, span) if key in PAIR else span
            mask = torch.as_tensor(arrays.get(key + "_mask", np.ones(dims, bool)), device=device).bool()
            if tuple(mask.shape) != dims:
                raise ValueError(f"Bad {key} mask for {label}")
            values[key][idx] = x
            available[key][idx] = mask
    if "ens_pair" in drop:
        values["inter_thermo"] = []
    elif "inter_thermo" in row:
        blocks = []
        seen = set()
        for entry in row["inter_thermo"]:
            a, b = entry["chains"]
            key = frozenset((a, b))
            if a == b or a not in layout.chains or b not in layout.chains or key in seen:
                raise ValueError("Invalid or repeated dimer prior")
            seen.add(key)
            la, lb = len(layout.chains[a]), len(layout.chains[b])
            descriptor = torch.as_tensor(entry["descriptor"], dtype=torch.float32, device=device)
            if tuple(descriptor.shape) != (10,) or not descriptor.isfinite().all():
                raise ValueError("Dimer descriptor requires ten finite, training-standardized values")
            # One CPU scatter and one transfer per chain pair. The sparse table
            # uses one-based local chain coordinates, including after permutation.
            prob_array = np.zeros((la, lb, 1), dtype=np.float32)
            entries = np.asarray(entry["bpp"], dtype=np.float64)
            if entries.size:
                if entries.ndim != 2 or entries.shape[1] != 3 or not np.isfinite(entries).all():
                    raise ValueError("Invalid sparse dimer BPP table")
                ij = entries[:,:2].astype(np.int64)
                vals = entries[:,2]
                if (not np.array_equal(ij,entries[:,:2]) or np.any(ij<=0)
                        or np.any(ij[:,0]>la) or np.any(ij[:,1]>lb)
                        or np.any((vals<0)|(vals>1))
                        or len(np.unique((ij[:,0]-1)*lb+ij[:,1]-1)) != len(ij)):
                    raise ValueError("Repeated or invalid pair probability")
                prob_array[ij[:,0]-1,ij[:,1]-1,0] = vals
            prob = torch.from_numpy(prob_array).to(device)
            i, j = layout.index(a, 1), layout.index(b, 1)
            blocks.append((slice(i,i+la), slice(j,j+lb), prob, descriptor))
        if len(blocks) != len(layout.chains)*(len(layout.chains)-1)//2:
            raise ValueError("Provide a dimer prior for every physical strand pair")
        values["inter_thermo"] = blocks
    return values, available
