"""Shared helpers for the tests: the dataset spec and the exact sampler call of the pipeline."""
import os
import numpy as np
from fdlib import distortions as D

HERE = os.path.dirname(os.path.abspath(__file__))
MESH = os.path.join(HERE, "data", "frontal_mesh_512.npy")


def mesh2d():
    return np.load(MESH).astype(np.float64)[:, :2]


def dataset_spec(gender):
    """Spec generate_dataset.py uses for --gender (female / male / all)."""
    return D.spec_for_gender(gender)


def draw(spec, i, seed=0, gender="female", severity=None, **kw):
    """One sample_params draw with the dataset's natural settings."""
    rng = np.random.default_rng([seed, i])
    sev = D.parse_severity("natural")(rng) if severity is None else float(severity)
    return D.sample_params(rng, spec, sev, 1.0, sample_all=True, sigma_scale=0.30,
                           gender=gender if gender in ("male", "female") else "", **kw)
