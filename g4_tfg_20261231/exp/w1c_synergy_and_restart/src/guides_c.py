"""Wave 1C. Keep the locked Wave 1B guides and extend CoordHog below t=12."""
import guides_v2 as v2
import kernels


COORD_STAGE = "CoordTwoStage"
V2_ARMS = {"HogOnly": v2.HOG, "TwoStage": v2.STAGED,
           "ExplicitCoord": v2.COORD, "CoordHog": v2.BOTH}


class CoordTwoStage(v2.GuideV2):
    def __init__(self, a, seq, rings):
        # _setup is called before the V2 per-channel normalizers are constructed.
        super().__init__(a, seq, tuple(map(tuple, rings)), (), v2.BOTH, None)
        self.arm = self.meta["arm"] = COORD_STAGE

    def _setup(self, a, seq, rings, stems):
        super()._setup(a, seq, rings, stems)
        atom = {(i, str(n)): j for j, (i, n) in enumerate(zip(a.token.tolist(), a.names))}
        self.plan_idx = self.ids([[[atom[i, n] for n in kernels.RING] for i in row] for row in rings])
        self.weights.update(plan=.20, pore_minr=.15)

    def energies(self, x, t):
        costs, log = super().energies(x, t)
        # Re-evaluate on each visit, including both crossings during Restart.
        if t < v2.SWITCH:
            late, stats = v2._late(x, self.plan_idx)
            costs.update(late)
            log.update(stats)
        return costs, log


def build_c(a, seq, rings, stems, arm):
    """Caller supplies the desired directed graph and the unprefixed arm name."""
    if arm == COORD_STAGE:
        return CoordTwoStage(a, seq, rings)
    if arm not in V2_ARMS:
        raise ValueError(f"Unsupported Wave 1C guide {arm!r}")
    return v2.build_v2(a, seq, rings, stems, V2_ARMS[arm])
