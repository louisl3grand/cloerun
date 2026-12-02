"""Wrapper for the CMB lensing cross-correlation likelihoods of
`cloelike.EuclidLikelihood_CMBLensingCross`: CMB lensing convergence x
photometric galaxy clustering (``CMBLxGC``).

The data dictionary cloelike reads is built by an external loader function,
named in the config's ``data.loader`` (e.g. the Q1 pickle converter
``cloe_bridge.q1_to_cloelike:load_cmblxgc_data``), so that cloerun does not
depend on any particular data layout. The loader is called as
``loader(file, **data.loader_kwargs)``, plus ``z_arr=`` the ``data.z_grid``
grid if given, and must return a dict
with ``cells`` (keyed ``("CMBL", "POS", 1, i)``), ``ells``, ``z_arr``,
``dndz_pos``, ``cov`` and, for ``mode: coupled``, ``mixmat`` (same keys,
values with ``.array`` and ``.lower``). Any data-side correction, such as the
kappa Monte-Carlo transfer function, is applied by the loader.
"""

from __future__ import annotations

import sys
from typing import Any

import numpy as np

from cloerun._core.config import CMBL_BLOCKS, RunConfig
from cloerun._core.loader import (
    load_background,
    load_from_path,
    load_nonlinear_perturbations,
    load_perturbations,
)
# Shared with the photometric probes: same parameters, mocks and outputs.
from cloerun._core.probes.photo_cls import (  # noqa: F401
    DERIVED_OUTPUTS,
    _build_settings,
    derived_outputs,
    loglike,
    obs_labels,
    parameter_names,
    set_data_vector_masked,
    tracked_packages,
    use_noise_free_mock,
    vector_parameter_names,
)

# Blocks of each probe, in the order cloelike concatenates them.
_BLOCKS = {
    "CMBLxGC": ("CMBLxGC",),
}

_REQUIRED_DATA_KEYS = ("cells", "ells", "z_arr", "dndz_pos")


def _likelihood_class(kind: str):
    """Return the cloelike likelihood class of the probe, imported lazily so
    that cloerun works with a cloelike that has no CMB lensing module.

    Parameters
    ----------
    kind: str
        Probe kind.

    Returns
    -------
    likelihood: type
    """
    module = load_from_path("cloelike.EuclidLikelihood_CMBLensingCross")
    return {"CMBLxGC": module.EuclidLikelihood_CMBLxGC}[kind]


def _load_data(cfg: RunConfig) -> dict[str, Any]:
    """Call the configured loader and check what it returns.

    Parameters
    ----------
    cfg: RunConfig
        The run's parsed configuration.

    Returns
    -------
    data: dict[str, Any]
        The data dictionary passed to the cloelike likelihood.
    """
    data_cfg = cfg.data
    for path in data_cfg.pythonpath:
        if path not in sys.path:
            sys.path.insert(0, path)
    loader = load_from_path(data_cfg.loader)
    mode = cfg.probe.get("mode", "coupled")
    kwargs = dict(data_cfg.loader_kwargs)
    if data_cfg.z_grid is not None:
        grid = data_cfg.z_grid
        kwargs["z_arr"] = np.linspace(grid["min"], grid["max"], int(grid["num"]))
    data = dict(loader(data_cfg.file, **kwargs))

    missing = [key for key in _REQUIRED_DATA_KEYS if key not in data]
    if mode == "coupled" and data.get("mixmat") is None:
        missing.append("mixmat")
    if missing:
        raise ValueError(f"Data loader '{data_cfg.loader}' returned no {missing}")
    if "cov" not in data and cfg.scale_cuts:
        raise ValueError(f"Data loader '{data_cfg.loader}' returned no 'cov'")
    if mode != "coupled":
        data.pop("mixmat", None)
    return data


def _data_keys(kind: str, n_pos: int) -> list[tuple]:
    """Keys of every spectrum of the probe, as `cloelike` reads them.

    Parameters
    ----------
    kind: str
        Probe kind.
    n_pos: int
        Number of positions bins.

    Returns
    -------
    keys: list[tuple]
    """
    return [(*CMBL_BLOCKS[block], 1, i) for block in _BLOCKS[kind] for i in range(1, n_pos + 1)]


def _build_scale_cuts(cfg: RunConfig, keys: list[tuple]) -> dict[tuple, list[float]]:
    """Multipole range of every spectrum of the probe, keyed as the data.

    Parameters
    ----------
    cfg: RunConfig
        The run's parsed configuration.
    keys: list[tuple]
        Keys of the spectra, see `_data_keys`.

    Returns
    -------
    scale_cuts: dict[tuple, list[float]]
    """
    kind = cfg.probe["kind"]
    missing = [block for block in _BLOCKS[kind] if block not in cfg.scale_cuts]
    if missing:
        raise ValueError(f"'scale_cuts' is missing the range of block(s) {missing}")
    prefixes = {CMBL_BLOCKS[block]: block for block in _BLOCKS[kind]}
    overrides = cfg.scale_cuts["overrides"]
    unknown = [key for key in overrides if key not in keys]
    if unknown:
        raise ValueError(f"'scale_cuts.overrides' has pairs not in the data: {unknown}")
    scale_cuts = {key: overrides.get(key, cfg.scale_cuts[prefixes[key[:2]]]) for key in keys}
    uncut = ["-".join(map(str, key)) for key, bounds in scale_cuts.items() if bounds is None]
    if uncut:
        raise ValueError(f"'scale_cuts' gives no multipole range for {uncut}")
    return scale_cuts


def build_likelihood(cfg: RunConfig):
    """Build the CMB lensing cross-correlation likelihood instance for this run.

    Parameters
    ----------
    cfg: RunConfig
        The run's parsed configuration.

    Returns
    -------
    likelihood: EuclidLikelihood_CMBLxGC
        The built likelihood instance.
    """
    kind = cfg.probe["kind"]
    mode = cfg.probe.get("mode", "coupled")
    data = _load_data(cfg)
    keys = _data_keys(kind, np.shape(data["dndz_pos"])[0])
    absent = [key for key in keys if key not in data["cells"]]
    if absent:
        raise ValueError(f"Data loader '{cfg.data.loader}' returned no spectra {absent}")
    # The sdv mode gives no scale cuts: cloelike only reads them in the loglike.
    scale_cuts = _build_scale_cuts(cfg, keys) if cfg.scale_cuts else None

    background_name = cfg.probe["background"]
    return _likelihood_class(kind)(
        data=data,
        settings=_build_settings(cfg, scale_cuts),
        Background=load_background(background_name),
        LinPerturbations=load_perturbations(
            cfg.probe.get("linear_perturbations", background_name)
        ),
        NonLinPerturbations=load_nonlinear_perturbations(
            cfg.probe["nonlinear_perturbations"], cfg.probe.get("baryon_boost")
        ),
        mode=mode,
    )


def theory_spectra(likelihood, cfg: RunConfig, parameters: dict[str, Any]) -> dict:
    """Theory spectra of the probe at ``parameters``, keyed as the data.

    Parameters
    ----------
    likelihood: EuclidLikelihood_CMBLxGC
        A likelihood instance built by `build_likelihood`.
    cfg: RunConfig
        The run's parsed configuration.
    parameters: dict[str, Any]
        Full parameter dictionary.

    Returns
    -------
    spectra: dict[tuple, np.ndarray]
    """
    likelihood.get_theory_vector_full(parameters)
    keys = _data_keys(cfg.probe["kind"], likelihood.n_pos_bins)
    return {key: np.asarray(likelihood.theory_prediction[key]) for key in keys}


def write_spectra(path: str, spectra: dict) -> None:
    """Write spectra returned by `theory_spectra` to a ``.npz`` file, one
    array per spectrum, named as ``"CMBL-POS-1-2"``.

    Parameters
    ----------
    path: str
        Output file.
    spectra: dict
        Output of `theory_spectra`.
    """
    np.savez(path, **{"-".join(map(str, key)): value for key, value in spectra.items()})
