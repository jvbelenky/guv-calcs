"""The resistant tail is a population property: records with no tail reported
were censored (they did not measure far enough), not evidence of f = 0."""

import numpy as np
import pandas as pd
import pytest

from guv_calcs import InactivationData
from guv_calcs.efficacy import eACH_UV, log4, survival_fraction
from guv_calcs.efficacy._kinetics import extract_kinetic_params, resolve_tails
from guv_calcs.efficacy.constants import (
    COL_F_MODEL,
    COL_K1,
    COL_K2,
    COL_K2_MODEL,
    COL_MEDIUM,
    COL_RESISTANT,
    COL_SPECIES,
    COL_WAVELENGTH,
)


def _rows(*records):
    return pd.DataFrame(
        [
            {COL_SPECIES: s, COL_MEDIUM: m, COL_WAVELENGTH: wv, COL_K1: k1, COL_K2: k2, COL_RESISTANT: f}
            for s, m, wv, k1, k2, f in records
        ]
    )


class TestResolveTails:
    def test_measured_tail_is_kept(self):
        df = resolve_tails(_rows(("A", "Aerosol", 222, 10.0, 1.0, "0.5%")))
        assert df[COL_K2_MODEL].iloc[0] == 1.0
        assert df[COL_F_MODEL].iloc[0] == pytest.approx(0.005)

    def test_untailed_record_takes_species_tail(self):
        df = resolve_tails(
            _rows(
                ("A", "Aerosol", 222, 10.0, 1.0, "0.4%"),
                ("A", "Aerosol", 222, 20.0, 4.0, "0.6%"),  # k2/k1 = 0.1, 0.2
                ("A", "Aerosol", 254, 6.0, np.nan, np.nan),
            )
        )
        row = df.iloc[2]
        assert row[COL_F_MODEL] == pytest.approx(0.005)
        assert row[COL_K2_MODEL] == pytest.approx(6.0 * 0.15)
        # raw columns are untouched
        assert pd.isna(row[COL_K2])

    def test_tail_does_not_cross_medium_or_species(self):
        df = resolve_tails(
            _rows(
                ("A", "Aerosol", 222, 10.0, 1.0, "0.5%"),
                ("A", "Surface", 222, 8.0, np.nan, np.nan),
                ("B", "Aerosol", 222, 8.0, np.nan, np.nan),
            )
        )
        for i in (1, 2):
            assert df[COL_F_MODEL].iloc[i] == 0.0
            # with no tail, k2 must not read as "immune"
            assert df[COL_K2_MODEL].iloc[i] == 8.0

    def test_extract_kinetic_params_uses_model_columns(self):
        df = resolve_tails(
            _rows(
                ("A", "Aerosol", 222, 10.0, 1.0, "0.5%"),
                ("A", "Aerosol", 254, 6.0, np.nan, np.nan),
            )
        )
        p = extract_kinetic_params(df.iloc[1])
        assert p == {"k1": 6.0, "k2": pytest.approx(0.6), "f": pytest.approx(0.005)}

    def test_table_has_model_columns(self):
        df = InactivationData.get_full()
        assert {COL_K2_MODEL, COL_F_MODEL} <= set(df.columns)
        assert df.loc[df[COL_K1].notna(), COL_K2_MODEL].notna().all()


class TestMultiWavelengthTail:
    # HCoV-OC43 222 nm (Welch 2022) with a 254 nm record that reports no tail
    K1 = [12.40, 6.47]
    K2 = [1.60, 6.47 * 1.60 / 12.40]
    F = [0.0031, 0.0031]

    def test_second_wavelength_reaches_the_tail(self):
        times = [log4(irrad=[1.0, e], k1=self.K1, k2=self.K2, f=self.F) for e in (0, 1, 5, 20)]
        assert all(a > b for a, b in zip(times, times[1:]))

    @pytest.mark.parametrize("f", [[0.0031, 0.0031], [0.0031, 0.0033]])
    def test_each_equals_initial_survival_slope(self, f):
        irrad = [1.0, 3.0]
        h = 1e-3
        slope = -np.log(survival_fraction(h, irrad, self.K1, self.K2, f)) / h * 3600
        assert eACH_UV(irrad, self.K1, self.K2, f) == pytest.approx(slope, rel=1e-4)


class TestDatasetTails:
    def test_combined_254_shortens_coronavirus_times(self):
        """Adding 254 nm must shorten every combined coronavirus 4-log time."""
        col = "Seconds to 99.99% inactivation"

        def times(e254):
            df = InactivationData(fluence={222: 1.0, 254: e254}).combined_full_df
            df = df[(df[COL_SPECIES] == "Human coronavirus") & (df[COL_MEDIUM] == "Aerosol")]
            assert len(df) > 0
            return df[col].values

        assert (times(20.0) < times(0.1)).all()

    def test_averaged_time_within_study_range(self):
        """The averaged 4-log time sits inside the range of the individual records."""
        data = InactivationData(fluence=1.0).subset(species="Human coronavirus", medium="Aerosol", wavelength=222)
        per_row = data.full_df["Seconds to 99.99% inactivation"]
        avg = data.average_value(function="log4")
        assert per_row.min() <= avg <= per_row.max()
