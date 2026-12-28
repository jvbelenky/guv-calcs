"""A wavelength with no k2 measured must not leave the resistant pool immune to it."""

import numpy as np
import pandas as pd
import pytest

from guv_calcs.efficacy._averaging import compute_average_multiwavelength, compute_average_single
from guv_calcs.efficacy._computation import combine_wavelengths
from guv_calcs.efficacy._kinetics import extract_kinetic_params
from guv_calcs.efficacy.constants import (
    COL_CATEGORY,
    COL_K1,
    COL_K2,
    COL_MEDIUM,
    COL_RESISTANT,
    COL_SPECIES,
    COL_WAVELENGTH,
)
from guv_calcs.efficacy.math import log4


def _rows(records):
    return pd.DataFrame(
        [
            {
                COL_SPECIES: "Virus",
                COL_CATEGORY: "Viruses",
                COL_MEDIUM: "Aerosol",
                COL_WAVELENGTH: wv,
                COL_K1: k1,
                COL_K2: k2,
                COL_RESISTANT: res,
            }
            for wv, k1, k2, res in records
        ]
    )


@pytest.fixture
def df():
    # 222 nm: one record with a measured tail, one without; 254 nm: no tail measured
    return _rows(
        [
            (222, 12.4, 1.6, "0.31%"),
            (222, 4.0, np.nan, np.nan),
            (254, 1.0, np.nan, np.nan),
        ]
    )


def test_missing_k2_is_the_records_own_k1():
    row = _rows([(254, 1.0, np.nan, np.nan)]).iloc[0]
    assert extract_kinetic_params(row) == {"k1": 1.0, "k2": 1.0, "f": 0.0}


def test_averaged_time_falls_as_254_rises(df):
    def t(irr254):
        return compute_average_multiwavelength(df, log4, None, {222: 1.0, 254: irr254}, None)

    # 254 nm reaches the resistant pool: a 50x higher 254 irradiance cuts the time sharply
    assert t(50.0) < 0.2 * t(1.0)


def test_combined_rows_time_falls_as_254_rises(df):
    def times(irr254):
        out, cols = combine_wavelengths(df, {222: 1.0, 254: irr254})
        col = [c for c in out.columns if "99.99%" in c][0]
        return out[col].to_numpy(dtype=float)

    assert np.all(times(50.0) < 0.2 * times(1.0))


def test_single_wavelength_average_unchanged(df):
    d = df[df[COL_WAVELENGTH] == 222]
    # A wavelength with a measured tail keeps its mean k2 as before (missing counted as 0)
    expected = log4(1.0, d[COL_K1].mean(), 0.8, 0.0031 / 2)
    assert compute_average_single(d, log4, None, 1.0, None) == pytest.approx(expected)
