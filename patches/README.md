# Patches for installed dependencies

These patches track local fixes applied to installed packages that are not yet
upstreamed. Re-apply them after any `pip install --upgrade` of the affected package.

---

## `qualibration_libs_fitting_nan_on_failure.patch`

**Package:** `qualibration-libs` v0.2.1
**File:** `qualibration_libs/analysis/fitting.py`
**Function:** `fit_oscillation_decay_exp` → inner `apply_fit`

**Problem:** When `scipy.curve_fit` raises `RuntimeError` (max iterations exceeded,
failed to converge, etc.), the except block prints debug info but implicitly returns
`None`. `xr.apply_ufunc(vectorize=True)` then receives `None` and crashes with:

    AttributeError: 'NoneType' object has no attribute 'ndim'

This surfaces as a crash in the Ramsey analysis (`06a_ramsey.py`) whenever the
oscillation fit does not converge (e.g. weak fringes, bad initial decay guess).

**Fix:** Return `np.full(n_params + n_cov, np.nan)` on failure so the result is
marked as failed (NaN) rather than crashing the entire analysis pipeline.

**To re-apply after upgrade:**

```bash
cd $CONDA_PREFIX/Lib/site-packages
patch -p1 < /path/to/qua-libs/patches/qualibration_libs_fitting_nan_on_failure.patch
```

**Upstream:** Should be reported/PR'd to the qualibration-libs maintainers (Theo Laudat, QM).
