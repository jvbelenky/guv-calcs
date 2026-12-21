"""Pure utility functions for kinetic parameter handling."""

import warnings
from collections.abc import Callable

import pandas as pd

from .constants import (
    COL_F_MODEL,
    COL_K1,
    COL_K2,
    COL_K2_MODEL,
    COL_MEDIUM,
    COL_RESISTANT,
    COL_SPECIES,
    COL_WAVELENGTH,
)


def parse_resistant(val) -> float:
    """Parse resistant fraction: '0.33%' -> 0.0033, NaN -> 0.0."""
    if pd.isna(val):
        return 0.0
    if isinstance(val, str):
        val = val.strip().rstrip("%")
        return float(val) / 100 if val else 0.0
    return float(val)


def resolve_tails(df: pd.DataFrame) -> pd.DataFrame:
    """Add the model k2/f columns used by every calculation.

    Every population is assumed to have a resistant tail; a record that reports
    none was censored, not evidence of f = 0. Within a species and medium, a
    record with a measured tail keeps it; one without takes the mean measured f
    and k2 = k1 * mean(k2/k1) of the tailed records. With no tail measured for
    the species and medium, f = 0 and k2 = k1 (a missing k2 never means immune).
    """
    df = df.copy()
    f = df[COL_RESISTANT].apply(parse_resistant)
    tailed = df[COL_K2].notna() & (f > 0) & (df[COL_K1] > 0)
    ratio = (df[COL_K2] / df[COL_K1]).where(tailed)
    keys = [df[COL_SPECIES], df[COL_MEDIUM]]
    group_f = f.where(tailed).groupby(keys).transform("mean")
    group_ratio = ratio.groupby(keys).transform("mean")

    df[COL_F_MODEL] = f.where(tailed, group_f.fillna(0.0))
    df[COL_K2_MODEL] = df[COL_K2].where(tailed, df[COL_K1] * group_ratio.fillna(1.0))
    return df


def extract_kinetic_params(row) -> dict:
    """Extract model k1, k2, f from a row (see resolve_tails)."""
    k1 = row[COL_K1] if pd.notna(row[COL_K1]) else 0.0
    if COL_K2_MODEL in row.index:
        return {"k1": k1, "k2": row[COL_K2_MODEL], "f": row[COL_F_MODEL]}
    tailed = pd.notna(row[COL_K2])
    return {
        "k1": k1,
        "k2": row[COL_K2] if tailed else k1,
        "f": parse_resistant(row[COL_RESISTANT]) if tailed else 0.0,
    }


def filter_wavelengths(df: pd.DataFrame, fluence_dict: dict) -> tuple[pd.DataFrame, dict]:
    """Filter df to species with data for all wavelengths. Modifies fluence_dict in-place."""
    wavelengths = df[COL_WAVELENGTH].unique()
    remove = []
    for key in fluence_dict.keys():
        if key not in wavelengths:
            msg = f"No data is available for wavelength {key} nm. eACH will be an underestimate."
            warnings.warn(msg, stacklevel=3)
            remove.append(key)
    for key in remove:
        del fluence_dict[key]

    required_wavelengths = fluence_dict.keys()
    filtered_species = df.groupby(COL_SPECIES)[COL_WAVELENGTH].apply(
        lambda x: all(wv in x.values for wv in required_wavelengths)
    )
    valid_species = filtered_species[filtered_species].index
    df = df[df[COL_SPECIES].isin(valid_species)]
    df = df[df[COL_WAVELENGTH].isin(required_wavelengths)]
    return df, fluence_dict


def compute_row(
    row,
    fluence_arg: float | dict,
    function: Callable,
    sigfigs: int = 1,
    **kwargs,
) -> float | None:
    """Apply function to row using kinetic params. Returns None if wavelength not in fluence_dict."""
    if isinstance(fluence_arg, dict):
        fluence = fluence_arg.get(row[COL_WAVELENGTH])
        if fluence is None:
            return None
    elif isinstance(fluence_arg, (float, int)):
        fluence = fluence_arg

    params = extract_kinetic_params(row)
    return round(function(irrad=fluence, **params, **kwargs), sigfigs)
