"""Partial-state features, labels and public hints; crossing_counts recovered from rnadit/state.py."""
from dataclasses import dataclass
import torch


def crossing_counts(partner: torch.Tensor) -> torch.Tensor:
    """For every (i, j), how many committed pairs would cross it. O(L^2) by prefix sums.

    This is a state-derived, inference-available feature. Almost all pairs in the
    domain are nested, and a stack of 2D convolutions could not see this long-range
    relation directly.
    """
    B, L = partner.shape
    device = partner.device
    A = torch.zeros(B, L + 1, L + 1, device=device, dtype=torch.int32)
    rows, cols = (partner > torch.arange(L, device=device)).nonzero(as_tuple=True)
    A[rows, cols + 1, partner[rows, cols] + 1] = 1
    C = A.cumsum(1).cumsum(2)  # C[x, y] = pairs with k < x and l < y

    idx = torch.arange(L, device=device)
    i, j = idx[:, None], idx[None, :]

    def rect(k_lo, k_hi, l_lo, l_hi):  # half-open
        k_hi = torch.maximum(k_hi, k_lo)
        l_hi = torch.maximum(l_hi, l_lo)
        k_lo, k_hi, l_lo, l_hi = (x.expand(L, L) for x in (k_lo, k_hi, l_lo, l_hi))
        return C[:, k_hi, l_hi] - C[:, k_lo, l_hi] - C[:, k_hi, l_lo] + C[:, k_lo, l_lo]

    zero, full = torch.zeros_like(i), torch.full_like(i, L)
    # i < k < j < l, then k < i < l < j
    a = rect(i + 1, j + 0 * i, j + 1 + 0 * i, full)
    b = rect(zero, i + 0 * j, i + 1 + 0 * j, j + 0 * i)
    upper = a + b
    tri = (i < j).unsqueeze(0)
    upper = upper * tri
    return upper + upper.transpose(1, 2)



@dataclass
class State:
    status: torch.Tensor
    partner: torch.Tensor
    layout: object

    @classmethod
    def empty(cls, layout):
        free = layout.valid & layout.domain.any(-1)
        return cls((~free).long(), torch.full_like(layout.tokens, -1), layout)

    def clone(self):
        return State(self.status.clone(), self.partner.clone(), self.layout)

    def commit(self, edges, unpaired=()):
        for i, j in edges:
            if not self.layout.domain[i,j] or self.status[i] != 0 or self.status[j] != 0:
                raise ValueError("A committed pair conflicts with sequence chemistry, spacing or an earlier hint")
            self.status[i] = self.status[j] = 2
            self.partner[i], self.partner[j] = j, i
        for i in unpaired:
            if self.status[i] == 2:
                raise ValueError("Unpaired hint overlaps committed pair")
            self.status[i] = 1
        return self

    def domain(self):
        free = self.status == 0
        return self.layout.domain & free[:, None] & free[None, :]

    def features(self):
        L = len(self.status)
        paired = (self.partner[:, None] == torch.arange(L, device=self.status.device)).float()
        cross = crossing_counts(self.partner[None])[0].float()
        fields = torch.stack((paired,self.domain().float(),torch.log1p(cross),(cross == 0).float()),-1)
        return {"token": self.status[None], "pair": fields[None],
                "undecided_fraction": ((self.status == 0).sum()/self.layout.valid.sum()).reshape(1)}


def public_hints(layout, row):
    hints = row.get("hints") or {}
    known_keys = {"pairs","unpaired","loops","paired_somewhere","paired_unknown","partner_regions"}
    if set(hints) - known_keys:
        raise ValueError(f"Unsupported hint fields: {sorted(set(hints)-known_keys)}")
    edges = layout.edges(hints.get("pairs", []))
    unpaired = [layout.index(*residue) for residue in hints.get("unpaired", [])]
    assignments = {}
    loop_types = ("hairpin","bulge","internal")
    for loop in hints.get("loops",[]):
        kind = loop["type"]
        if kind not in loop_types or not loop["sites"]:raise ValueError("Invalid typed loop")
        members = tuple(sorted(layout.index(*site) for site in loop["sites"]))
        for i in members:
            if i in assignments and assignments[i] != (kind,members):raise ValueError("Overlapping typed loops")
            assignments[i] = (kind,members)
        unpaired.extend(members)
    state = State.empty(layout).commit(edges, unpaired)
    L = len(layout.valid)
    fields = torch.zeros(L,L,8,device=layout.valid.device)
    for i,j in edges:
        fields[i,j,0] = fields[j,i,0] = 1
    for i in unpaired:
        fields[i,:,1] = fields[:,i,1] = 1
    for i, (kind,_) in assignments.items():
        channel = 5 + loop_types.index(kind)
        fields[i,:,channel] = fields[:,i,channel] = 1
    for residue in [*hints.get("paired_somewhere", []),*hints.get("paired_unknown", [])]:
        i = layout.index(*residue)
        if i in unpaired or not layout.domain[i].any():
            raise ValueError("Contradictory paired_somewhere hint")
        fields[i,:,2] = fields[:,i,2] = 1
    for anchor, partner_chain, low, high in hints.get("partner_regions", []):
        i = layout.index(*anchor)
        left, right = layout.index(partner_chain,low), layout.index(partner_chain, high)
        if right < left or i in unpaired or not layout.domain[i,left:right+1].any():
            raise ValueError("Infeasible weak partner region")
        fields[i,left:right+1,3] = 1
        fields[left:right+1,i,3] = 1
        fields[i,:,4] = fields[:,i,4] = 1
    return state, fields


def annotated_targets(layout, row):
    if "pairs" not in row:
        raise ValueError("Training records require explicit pairs (an empty list is permitted)")
    # An observed reference edge outside the model's action space still
    # precludes supervising either of its endpoints as unpaired.
    edges = []
    gold = torch.full_like(layout.tokens,-1)
    unknown = ~layout.valid.clone()
    used = set()
    for i,j in layout.edges(row["pairs"]):
        if i in used or j in used:
            raise ValueError(f"Non-matching reference pairs in {row['id']}")
        used.update((i,j))
        if layout.domain[i,j]:
            gold[i], gold[j] = j, i
            edges.append((i,j))
        else:
            unknown[i] = unknown[j] = True
    for residue in row.get("unknown",[]):
        unknown[layout.index(*residue)] = True
    if ((gold >= 0) & unknown).any():
        raise ValueError("Reference positive has an unknown anchor")
    unresolved = unknown[:,None] | unknown[None,:]
    for x,y in layout.edges(row.get("unknown_pairs", [])):
        unresolved[x,y] = unresolved[y,x] = True
    for a,b in row.get("unknown_chain_pairs",[]):
        idx_a, idx_b = list(layout.chains).index(a), list(layout.chains).index(b)
        for left,right in ((idx_a,idx_b),(idx_b,idx_a)):
            unresolved |= (layout.chain[:,None]==left) & (layout.chain[None,:]==right)
    return edges, gold, unknown, unresolved


def completion_loss(model, cache, layout, row, initial, rng, masks=2):
    edges,gold,unknown,unresolved = annotated_targets(layout,row)
    positive_only = bool(row.get("positive_only",False))
    if ((initial.partner >= 0) & (initial.partner != gold)).any():
        raise ValueError("Public paired hint is inconsistent with the reference training state")
    if ((initial.status == 1) & (gold >= 0)).any():
        raise ValueError("Public unpaired hint overlaps reference pair")
    losses = []
    for _ in range(masks):
        state = initial.clone()
        hide = rng.random()
        state.commit([(a,b) for a,b in edges if state.status[a]==0 and rng.random() >= hide])
        known_unpaired = ~(unknown | (gold >= 0) | (unresolved & layout.domain).any(1))
        if not positive_only:
            state.commit([], [i for i in known_unpaired.nonzero().flatten().tolist() if rng.random() >= hide])
        pair,single = model(cache,state)
        legal = state.domain()
        anchors = (state.status==0) & ~unknown
        if positive_only:
            anchors &= gold >= 0
        if not anchors.any():
            continue
        # Build supervision only for scored anchors so masked rows cannot produce -inf gradients.
        ids = anchors.nonzero().flatten()
        logits = torch.cat((single[ids,None],pair[ids].masked_fill(~legal[ids],float("-inf"))),dim=1)
        allowed = torch.cat(((gold[ids] < 0)[:,None], (gold[ids] < 0)[:,None] & unresolved[ids] & legal[ids]),dim=1)
        paired = gold[ids] >= 0
        allowed[paired,gold[ids][paired]+1] = True
        losses.append((logits.logsumexp(-1)-logits.masked_fill(~allowed,float("-inf")).logsumexp(-1)).mean())
    return torch.stack(losses).mean() if losses else None
