"""Small final-only time and fixed-window fits; never imported into numerical utilities."""
import json
import math
from pathlib import Path

import numpy as np
from fixed_control_regularization import LAMBDA_VALUE, CONTROL_PENALTY_MATRIX
from scipy.stats import linregress


def fit_window(times, norms, indices):
    x = times[indices]
    y = norms[indices]
    row = {
        "sample_count": int(len(indices)),
        "first_index": int(indices[0]) if len(indices) else None,
        "last_index": int(indices[-1]) if len(indices) else None,
        "interval": [float(x[0]), float(x[-1])] if len(indices) else None,
        "status": "FIT_UNDEFINED",
        "decay_rate": None,
        "slope": None,
        "intercept": None,
        "R2": None,
    }
    if len(indices) < 2:
        row["reason"] = "INSUFFICIENT_SAMPLES"
        return row
    if not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(y <= 0):
        row["reason"] = "NONFINITE_OR_NONPOSITIVE_FIXED_WINDOW_SAMPLES"
        return row
    result = linregress(x, np.log(y))
    row.update(
        status="COMPUTED",
        decay_rate=float(-result.slope),
        slope=float(result.slope),
        intercept=float(result.intercept),
        R2=float(result.rvalue**2) if math.isfinite(float(result.rvalue)) else None,
    )
    for key in ("decay_rate", "slope", "intercept"):
        if not math.isfinite(row[key]):
            row[key] = None
            row["status"] = "FIT_UNDEFINED"
            row["reason"] = "NONFINITE_REGRESSION_RESULT"
    return row


def write_final_report(*, case, save_folder, times, mix_norm, computation_seconds,
                       accepted_iterations, original_stop_reason, final_objective,
                       gpu_model):
    times = np.asarray(times).reshape(-1)
    norms = np.asarray(mix_norm).reshape(-1)
    indices = np.arange(len(times), dtype=np.int64)
    # Fixed physical windows are never shifted after examining the data.
    fits = {
        "primary_half_window": fit_window(times, norms, indices[len(times)//2:]),
        "additional_full_window": fit_window(times, norms, indices),
        "doswell_twenty_percent_window": fit_window(times, norms, indices[int(.2*len(times)):]),
    }
    # The original plot has its own pre-existing >1e-16 mask and 20% index rule.
    # Preserve that fit too, explicitly distinguished from the fixed physical window.
    original_plot_indices = indices[norms > 1e-16]
    if len(original_plot_indices) > 10:
        original_plot_indices = original_plot_indices[int(.2*len(original_plot_indices)):]
        fits["original_plot_twenty_percent"] = fit_window(times, norms, original_plot_indices)
    else:
        fits["original_plot_twenty_percent"] = {
            "status": "ORIGINAL_PLOT_INSUFFICIENT_POSITIVE_SAMPLES",
            "sample_count": int(len(original_plot_indices)),
            "decay_rate": None, "R2": None,
        }
    summary = {
        "case": case,
        "algorithm": "ORIGINAL_CG_800_MATCHED_STREAMFUNCTION_CONTROL",
        "initialization": {"D1": "init1", "D2": "init2"}[case],
        "gpu_model": gpu_model,
        "computation_seconds": float(computation_seconds),
        "computation_hours": float(computation_seconds / 3600),
        "time_scope": "Initial forward through original optimizer stop, including original history norms, adjoint and gradient; excludes initialization, matrix assembly, final save, fits and plots.",
        "accepted_iterations": int(accepted_iterations),
        "original_stop_reason": original_stop_reason,
        "final_objective": final_objective if math.isfinite(final_objective) else None,
        "final_objective_nonfinite": not math.isfinite(final_objective),
        "parameters": {
            "Nr": 500, "Nphi": 500, "T": 5.0, "Mt": 5000, "Mv": 5000,
            "lambda_value": LAMBDA_VALUE, "control_penalty_matrix": CONTROL_PENALTY_MATRIX,
            "norm_solver": "CG", "norm_maxiter": 800,
            "norm_tol": 1e-10, "CN_solver": "BiCGSTAB", "CN_maxiter": 300,
            "CN_tol": 1e-10, "max_outer_iterations": 100,
        },
        "fits": fits,
    }
    path = Path(save_folder)
    path.mkdir(parents=True, exist_ok=True)
    with (path / "benchmark_summary.json").open("w") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("Final time and decay rates: " + json.dumps(summary, allow_nan=False), flush=True)
    return summary
