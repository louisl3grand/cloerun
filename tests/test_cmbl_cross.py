import sys
import types

import numpy as np
import pytest

from cloerun._core.config import CMBLDataConfig, PhotoDataConfig, RunConfig

_LOADER_MODULE = "_cloerun_test_cmbl_loader"


def _fake_loader(file, n_bins=2, n_ell=4, with_mixmat=True, **kwargs):
    """Data dictionary with the layout cloelike's CMBLxGC reads."""
    z = np.linspace(0.01, 2.0, 20)
    data = {
        "cells": {("CMBL", "POS", 1, i): np.zeros(n_ell) for i in range(1, n_bins + 1)},
        "ells": np.linspace(100, 1000, n_ell),
        "z_arr": z,
        "dndz_pos": np.ones((n_bins, len(z))),
        "cov": np.eye(n_bins * n_ell),
        "file": file,
        "kwargs": kwargs,
    }
    if with_mixmat:
        data["mixmat"] = {key: object() for key in data["cells"]}
    return data


@pytest.fixture
def loader_module():
    module = types.ModuleType(_LOADER_MODULE)
    module.load = _fake_loader
    module.load_without_mixmat = lambda file, **kw: _fake_loader(file, with_mixmat=False, **kw)
    sys.modules[_LOADER_MODULE] = module
    yield module
    del sys.modules[_LOADER_MODULE]


def _raw_config(**data_overrides):
    data = {
        "loader": f"{_LOADER_MODULE}:load",
        "base_directory": "data",
        "file": "cls.pkl",
        "loader_kwargs": {"cov_key": "cov_all"},
        "pythonpath": "extra",
        "z_grid": {"min": 0.01, "max": 3.0, "num": 5},
        **data_overrides,
    }
    return {
        "probe": {
            "kind": "CMBLxGC", "background": "CAMB",
            "nonlinear_perturbations": "CAMB", "mode": "coupled",
        },
        "data": data,
        "scale_cuts": {"CMBLxGC": [100, 1500], "overrides": {"CMBL-POS-1-2": [200, 800]}},
        "fixed_parameters": {"b1_photo_poly0": 1.0},
        "sampled_parameters": {"b1_photo_poly0": {"dist": "flat", "min": 0.1, "max": 3.0}},
        "sampler": {"kind": "nautilus"},
        "output": {"directory": "chains", "name": "test"},
    }


def test_config_parses_cmbl_data_and_scale_cuts(tmp_path):
    cfg = RunConfig.from_dict(_raw_config(), config_dir=tmp_path)
    assert isinstance(cfg.data, CMBLDataConfig)
    assert cfg.data.file == str(tmp_path / "data" / "cls.pkl")
    assert cfg.data.pythonpath == [str((tmp_path / "extra").resolve())]
    assert cfg.data.loader_kwargs == {"cov_key": "cov_all"}
    assert cfg.scale_cuts["CMBLxGC"] == [100, 1500]
    assert cfg.scale_cuts["overrides"] == {("CMBL", "POS", 1, 2): [200, 800]}


def test_config_without_loader_uses_photo_layout(tmp_path):
    raw = _raw_config()
    raw["data"] = {
        "nz_positions": "nz_pos.txt", "nz_shear": "nz_she.txt",
        "cells": "cells.fits", "covariance": "cov.npz",
    }
    cfg = RunConfig.from_dict(raw, config_dir=tmp_path)
    assert isinstance(cfg.data, PhotoDataConfig)


def test_config_rejects_unknown_blocks_for_cmbl(tmp_path):
    raw = _raw_config()
    raw["scale_cuts"] = {"CMBLxFoo": [10, 750]}
    with pytest.raises(ValueError, match="Unexpected 'scale_cuts'"):
        RunConfig.from_dict(raw, config_dir=tmp_path)


def test_config_requires_file_with_loader(tmp_path):
    raw = _raw_config()
    del raw["data"]["file"]
    with pytest.raises(ValueError, match="file"):
        RunConfig.from_dict(raw, config_dir=tmp_path)


def test_loader_registry():
    from cloerun._core.loader import CMBL_PROBES, PROBES

    assert "CMBLxGC" in CMBL_PROBES
    assert PROBES["CMBLxGC"] == "cloerun._core.probes.cmbl_cross"


# The probe module imports cloelike (through photo_cls).
def _cmbl_cross():
    pytest.importorskip("cloelike")
    from cloerun._core.probes import cmbl_cross

    return cmbl_cross


def test_load_data_calls_loader(tmp_path, loader_module):
    cmbl_cross = _cmbl_cross()
    cfg = RunConfig.from_dict(_raw_config(), config_dir=tmp_path)
    data = cmbl_cross._load_data(cfg)
    assert data["file"] == str(tmp_path / "data" / "cls.pkl")
    assert data["kwargs"]["cov_key"] == "cov_all"
    np.testing.assert_allclose(data["kwargs"]["z_arr"], np.linspace(0.01, 3.0, 5))
    assert "mixmat" in data


def test_load_data_needs_every_spectrum(tmp_path, loader_module):
    cmbl_cross = _cmbl_cross()
    loader_module.load_missing = lambda file, **kw: {
        **_fake_loader(file, **kw),
        "cells": {("CMBL", "POS", 1, 1): np.zeros(4)},
    }
    raw = _raw_config(loader=f"{_LOADER_MODULE}:load_missing")
    cfg = RunConfig.from_dict(raw, config_dir=tmp_path)
    with pytest.raises(ValueError, match="no spectra"):
        cmbl_cross._load_data(cfg)


def test_load_data_needs_mixmat_when_coupled(tmp_path, loader_module):
    cmbl_cross = _cmbl_cross()
    raw = _raw_config(loader=f"{_LOADER_MODULE}:load_without_mixmat")
    cfg = RunConfig.from_dict(raw, config_dir=tmp_path)
    with pytest.raises(ValueError, match="mixmat"):
        cmbl_cross._load_data(cfg)


def test_build_scale_cuts(tmp_path):
    cmbl_cross = _cmbl_cross()
    cfg = RunConfig.from_dict(_raw_config(), config_dir=tmp_path)
    keys = cmbl_cross._data_keys("CMBLxGC", 3, 0)
    assert keys == [("CMBL", "POS", 1, i) for i in (1, 2, 3)]
    cuts = cmbl_cross._build_scale_cuts(cfg, {key: None for key in keys})
    assert cuts[("CMBL", "POS", 1, 1)] == [100, 1500]
    assert cuts[("CMBL", "POS", 1, 2)] == [200, 800]


def test_b1_photo_poly_from_b_g():
    from cloerun._core.derived_parameters import SPV3_BIAS_COEFFS, b1_photo_poly_from_b_g

    parameters = {"b_g": 2.0}
    b1_photo_poly_from_b_g(parameters)
    assert [parameters[f"b1_photo_poly{i}"] for i in range(4)] == [
        2.0 * c for c in SPV3_BIAS_COEFFS
    ]
