"""Train and evaluate a frozen periodic MLP for the host-grid energy residual."""

from numbers import Integral, Real

import numpy as np
from scipy.optimize import minimize


_SCHEMA = "poremc-host-mlp-v1"
_PARAMETER_LIMIT = 1e12
_WIDTH_LIMIT = 256


def _finite_array(value, name):
    array = np.asarray(value)
    if array.dtype.kind not in "iuf" or not np.isfinite(array).all():
        raise ValueError(f"host MLP {name} must be a finite numeric array")
    if np.any(np.abs(array.astype(float)) > _PARAMETER_LIMIT):
        raise ValueError(f"host MLP {name} exceeds {_PARAMETER_LIMIT:g}")
    return array.astype(float, copy=False)


def _finite_scalar(value, name, *, upper=_PARAMETER_LIMIT):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"host MLP {name} must be a positive number")
    if not 0 < value <= upper:
        raise ValueError(f"host MLP {name} must be in (0, {upper:g}]")
    return float(value)


def normalize_host_mlp(data, species):
    """Validate a JSON-compatible model against the named simulation species."""
    if not isinstance(data, dict) or set(data) != {"schema", "species"} or data["schema"] != _SCHEMA:
        raise ValueError(f"host MLP model must follow {_SCHEMA}")
    entries = data["species"]
    if not isinstance(entries, dict) or not entries:
        raise ValueError("host MLP needs at least one named species")
    known_sites = {m.name: m.n_atoms for m in species}
    normalized = {}
    for name, entry in entries.items():
        if name not in known_sites:
            raise ValueError(f"host MLP model contains unknown species {name!r}")
        keys = {"input_weights", "hidden_bias", "output_weights", "output_bias_K", "cap_K"}
        if not isinstance(entry, dict) or set(entry) != keys:
            raise ValueError(f"host MLP for {name!r} must contain exactly {', '.join(sorted(keys))}")
        weights = _finite_array(entry["input_weights"], "input_weights")
        sites = known_sites[name]
        if (
            weights.ndim != 3 or weights.shape[0] != sites
            or not 1 <= weights.shape[1] <= _WIDTH_LIMIT or weights.shape[2] != 6
        ):
            raise ValueError(f"host MLP input_weights for {name!r} must have shape ({sites}, width, 6)")
        shape = (sites, weights.shape[1])
        hidden = _finite_array(entry["hidden_bias"], "hidden_bias")
        output = _finite_array(entry["output_weights"], "output_weights")
        bias = _finite_array(entry["output_bias_K"], "output_bias_K")
        if hidden.shape != shape or output.shape != shape or bias.shape != (sites,):
            raise ValueError(f"host MLP bias or output shape differs for {name!r}")
        normalized[name] = {
            "input_weights": weights.tolist(),
            "hidden_bias": hidden.tolist(),
            "output_weights": output.tolist(),
            "output_bias_K": bias.tolist(),
            "cap_K": _finite_scalar(entry["cap_K"], "cap_K"),
        }
    return {"schema": _SCHEMA, "species": normalized}


def _periodic_features(fractional):
    phase = 2 * np.pi * np.remainder(fractional, 1.0)
    return np.stack((np.cos(phase), np.sin(phase)), axis=-1).reshape((*phase.shape[:-1], 6))


def _site_prediction(features, weights, hidden_bias, output_weights, output_bias, cap):
    activations = np.tanh(features @ np.asarray(weights).T + hidden_bias)
    return np.clip(activations @ output_weights + output_bias, -cap, cap)


def predict_host_mlp(model, species_name, positions, cell):
    """Return the correction in K, summed over sites in each supplied molecule.

    Positions have shape (..., sites, 3) in Å. Lattice vectors are rows.
    Species without an entry contribute zero. Pass a normalized model.
    """
    xyz = np.asarray(positions, dtype=float)
    if xyz.ndim < 2 or xyz.shape[-1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("host MLP positions must be finite with shape (..., sites, 3)")
    entry = model["species"].get(species_name)
    if entry is None:
        return np.zeros(xyz.shape[:-2])
    if xyz.shape[-2] != len(entry["output_bias_K"]):
        raise ValueError("host MLP molecule has the wrong number of sites")
    lattice = np.asarray(cell, dtype=float)
    if lattice.shape != (3, 3) or not np.isfinite(lattice).all():
        raise ValueError("host MLP cell must be a finite 3 by 3 matrix")
    fractional = xyz @ np.linalg.inv(lattice)
    if not np.isfinite(fractional).all():
        raise ValueError("host MLP fractional positions must be finite")
    features = _periodic_features(fractional)
    predicted = np.zeros(xyz.shape[:-2])
    for site in range(xyz.shape[-2]):
        predicted += _site_prediction(
            features[..., site, :], entry["input_weights"][site], entry["hidden_bias"][site],
            entry["output_weights"][site], entry["output_bias_K"][site], entry["cap_K"],
        )
    return predicted


def _integer(value, name, minimum, maximum=None):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"host MLP {name} must be an integer of at least {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"host MLP {name} must be at most {maximum}")
    return int(value)


def _fit_site(features, labels, rng, width, max_iter, ridge):
    mean = float(np.mean(labels))
    scale = float(np.std(labels))
    if scale <= np.finfo(float).eps * max(1, abs(mean)):
        return (
            np.zeros((width, 6)), np.zeros(width), np.zeros(width), mean,
            {"converged": True, "iterations": 0, "status": "constant labels"},
        )
    targets = (labels - mean) / scale
    weights = rng.normal(0.0, 0.6, (width, 6))
    hidden_bias = rng.uniform(-1.0, 1.0, width)
    hidden = np.tanh(features @ weights.T + hidden_bias)
    design = np.column_stack((hidden, np.ones(len(features))))
    regularization = np.diag(np.r_[np.full(width, ridge), 0.0])
    fit = np.linalg.solve(
        design.T @ design / len(features) + regularization,
        design.T @ targets / len(features),
    )
    initial = np.r_[weights.ravel(), hidden_bias, fit]

    def unpack(params):
        return params[:6 * width].reshape(width, 6), params[6 * width:7 * width], params[7 * width:-1], params[-1]

    def objective(params):
        weights, hidden_bias, output_weights, output_bias = unpack(params)
        activations = np.tanh(features @ weights.T + hidden_bias)
        error = activations @ output_weights + output_bias - targets
        loss = np.mean(error ** 2) + ridge * (np.sum(weights ** 2) + np.sum(output_weights ** 2))
        output_gradient = (2 / len(features)) * error
        hidden_gradient = output_gradient[:, None] * output_weights * (1 - activations ** 2)
        return loss, np.r_[
            (hidden_gradient.T @ features + 2 * ridge * weights).ravel(),
            hidden_gradient.sum(axis=0),
            activations.T @ output_gradient + 2 * ridge * output_weights,
            output_gradient.sum(),
        ]

    result = minimize(objective, initial, jac=True, method="L-BFGS-B", options={"maxiter": max_iter})
    weights, hidden_bias, output_weights, output_bias = unpack(result.x)
    return (
        weights, hidden_bias, scale * output_weights, scale * output_bias + mean,
        {"converged": bool(result.success), "iterations": int(result.nit), "status": str(result.message)},
    )


def fit_host_mlp(simulation, *, samples=2048, validation=512, width=24, seed=12345,
                 cap_K=1000.0, max_iter=80, ridge=1e-4):
    """Train against exact host-minus-grid site energies from a configured sampler.

    Training and validation use independent uniform draws in the simulation
    cell. Nonfinite or out-of-range labels are excluded from both objectives
    and reported explicitly. Validation metrics apply to the retained interval.
    The fit is offline and does not update as the Monte Carlo chain evolves.
    """
    width = _integer(width, "width", 1, _WIDTH_LIMIT)
    samples = _integer(samples, "samples", max(8, width + 1))
    validation = _integer(validation, "validation", 1)
    max_iter = _integer(max_iter, "max_iter", 1)
    seed = _integer(seed, "seed", 0)
    cap = _finite_scalar(cap_K, "cap_K")
    ridge = _finite_scalar(ridge, "ridge", upper=1.0)
    train_seed, validation_seed, weights_seed = np.random.SeedSequence(seed).spawn(3)
    train_fractional = np.random.default_rng(train_seed).random((samples, 3))
    validation_fractional = np.random.default_rng(validation_seed).random((validation, 3))
    weights_rng = np.random.default_rng(weights_seed)
    fractional = np.concatenate((train_fractional, validation_fractional))
    features = _periodic_features(fractional)
    coordinates = fractional @ simulation.cell
    entries = {}
    diagnostics = {}
    fitted_types = {}
    for molecule in simulation.species:
        entry = {"input_weights": [], "hidden_bias": [], "output_weights": [], "output_bias_K": [], "cap_K": cap}
        site_diagnostics = []
        types = zip(molecule.sigma, molecule.epsilon, molecule.charge)
        for site, parameters in enumerate(types):
            label = f"{molecule.name} site {site}"
            key = tuple(parameters)
            if key not in fitted_types:
                labels = np.asarray(simulation.host_residual_site_energies(
                    coordinates, species=molecule.name, site=site,
                ), dtype=float)
                if labels.shape != (samples + validation,):
                    raise ValueError(f"host MLP received the wrong number of residual energies for {label}")
                finite = np.isfinite(labels)
                in_range = finite & (np.abs(labels) <= cap)
                train = np.flatnonzero(in_range[:samples])
                test = np.flatnonzero(in_range[samples:]) + samples
                if len(train) < max(8, width + 1):
                    raise ValueError(f"host MLP has too few usable training points for {label}; draw more samples or adjust cap_K")
                if len(test) == 0:
                    raise ValueError(f"host MLP has no usable validation points for {label}; draw more samples or adjust cap_K")
                weights, bias, output, offset, optimizer = _fit_site(
                    features[train], labels[train], weights_rng, width, max_iter, ridge,
                )
                predicted = _site_prediction(features[test], weights, bias, output, offset, cap)
                residual = predicted - labels[test]
                train_nonfinite = int(np.count_nonzero(~finite[:samples]))
                validation_nonfinite = int(np.count_nonzero(~finite[samples:]))
                metrics = {
                    "train_retained": int(len(train)),
                    "validation_retained": int(len(test)),
                    "train_nonfinite": train_nonfinite,
                    "validation_nonfinite": validation_nonfinite,
                    "train_outside_cap": samples - len(train) - train_nonfinite,
                    "validation_outside_cap": validation - len(test) - validation_nonfinite,
                    "validation_grid_rmse_K": float(np.sqrt(np.mean(labels[test] ** 2))),
                    "validation_grid_mlp_rmse_K": float(np.sqrt(np.mean(residual ** 2))),
                    "validation_grid_mlp_mae_K": float(np.mean(np.abs(residual))),
                    "optimizer": optimizer,
                }
                fitted_types[key] = ((weights.tolist(), bias.tolist(), output.tolist(), float(offset)), metrics)
            coefficients, metrics = fitted_types[key]
            for name, values in zip(("input_weights", "hidden_bias", "output_weights", "output_bias_K"), coefficients):
                entry[name].append(values)
            site_diagnostics.append({"site": site, **metrics})
        entries[molecule.name] = entry
        diagnostics[molecule.name] = site_diagnostics
    model = normalize_host_mlp({"schema": _SCHEMA, "species": entries}, simulation.species)
    report = {
        "seed": seed, "train_draws_per_site": samples, "validation_draws_per_site": validation,
        "width": width, "max_iter": max_iter, "ridge": ridge, "cap_K": cap,
        "validation_measure": "uniform fractional positions with finite absolute host residual <= cap_K",
        "unique_site_types": len(fitted_types), "species": diagnostics,
    }
    return model, report
