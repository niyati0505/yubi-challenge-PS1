# AI Assistance Audit Notes (Running Log)

This file records real bugs, edge-case oversights, and mathematical/engineering issues encountered and resolved during development.

---

### 1. Local Arc-Elasticity Noise Amplification (`src/bond_engine/elasticity.py`)
- **Symptom**: `test_recover_known_elasticity_within_ci` failed with `arc_elasticity = -5.456` vs true `-2.25` (while log-log OLS gave `-2.210`).
- **Root Cause**: `_arc_elasticity` originally picked the two immediately adjacent sorted points (`idx - 1` and `idx`) around `ref_price`. On 30 points across `[94, 106]`, `dP/P` between adjacent points is `~0.4%`, so `1%` log-normal demand noise dominated `dQ/Q` and blew up the ratio `dQ_rel / dP_rel`.
- **Fix**: Widened `_arc_elasticity` to use a symmetric local window `half_win = max(1, n // 5)` around `ref_price`, keeping the estimator local while ensuring `dP_rel` exceeds observation noise.
