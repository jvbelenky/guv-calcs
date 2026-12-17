"""Lamp configuration data and keyword resolution utilities."""

import re

LAMP_CONFIGS = {
    "aerolamp": {
        "ies_file": "aerolamp.ies",
        "spectrum_file": "aerolamp.csv",
        "aliases": ["aerolamp devkit", "devkit", "aerolamp devkit v1"],
        "guv_type": "krcl",
        "peak_wavelength": 222,
        "placement": {
            "mode": "edge",
            "angle": 90,
        },
        "fixture": {
            "housing_width": 0.1,
            "housing_length": 0.118,
            "housing_height": 0.076,
        },
    },
    # AiriA Cirrus wall fixtures beam horizontally: housing_height is the depth
    # off the wall, housing_width runs along it, housing_length is vertical.
    "airia_aa_c_100": {
        "ies_file": "airia_aa_c_100.ies",
        "aliases": ["aa-c-100", "cirrus_aa-c-100"],
        "guv_type": "lphg",
        "peak_wavelength": 254,
        "photometric_axis": "horizontal_0",
        "placement": {
            "mode": "horizontal",
            "angle": 0,
        },
        "fixture": {
            "housing_width": 0.362,
            "housing_length": 0.117,
            "housing_height": 0.189,
        },
    },
    "airia_aa_c_200": {
        "ies_file": "airia_aa_c_200.ies",
        "aliases": ["aa-c-200", "cirrus_aa-c-200"],
        "guv_type": "lphg",
        "peak_wavelength": 254,
        "photometric_axis": "horizontal_0",
        "placement": {
            "mode": "horizontal",
            "angle": 0,
        },
        "fixture": {
            "housing_width": 0.591,
            "housing_length": 0.117,
            "housing_height": 0.189,
        },
    },
    "airia_aa_c_350": {
        "ies_file": "airia_aa_c_350.ies",
        "aliases": ["aa-c-350", "cirrus_aa-c-350"],
        "guv_type": "lphg",
        "peak_wavelength": 254,
        "photometric_axis": "horizontal_0",
        "placement": {
            "mode": "horizontal",
            "angle": 0,
        },
        "fixture": {
            "housing_width": 0.886,
            "housing_length": 0.117,
            "housing_height": 0.189,
        },
    },
    "airia_aa_c_1400": {
        "ies_file": "airia_aa_c_1400.ies",
        "aliases": ["aa-c-1400", "ai-c-1400", "cirrus_aa-c-1400"],
        "guv_type": "lphg",
        "peak_wavelength": 254,
        "photometric_axis": "horizontal_0",
        "placement": {
            "mode": "horizontal",
            "angle": 0,
        },
        "fixture": {
            "housing_width": 0.591,
            "housing_length": 0.153,
            "housing_height": 0.504,
        },
    },
    "airia_aa_c_2300": {
        "ies_file": "airia_aa_c_2300.ies",
        "aliases": ["aa-c-2300", "ai-c-2300", "cirrus_aa-c-2300"],
        "guv_type": "lphg",
        "peak_wavelength": 254,
        "photometric_axis": "horizontal_0",
        "placement": {
            "mode": "horizontal",
            "angle": 0,
        },
        "fixture": {
            "housing_width": 0.886,
            "housing_length": 0.153,
            "housing_height": 0.504,
        },
    },
    "beacon": {
        "ies_file": "beacon.ies",
        "spectrum_file": "beacon.csv",
        "aliases": ["beacon_v1"],
        "legacy": True,
        "guv_type": "krcl",
        "peak_wavelength": 222,
        "placement": {
            "mode": "edge",
            "angle": 0,
            # "max_tilt": 45,
        },
        "fixture": {
            "housing_width": 0.12,
            "housing_length": 0.12,
            "housing_height": 0.08,
        },
    },
    "faruv_krypton_11": {
        "ies_file": "faruv_krypton_11.ies",
        "spectrum_file": "faruv_krypton_11.csv",
        "aliases": ["krypton-11", "krypton_11_r", "k-11"],
        "guv_type": "krcl",
        "peak_wavelength": 222,
        "placement": {
            "mode": "downlight",
            "angle": 0,
        },
    },
    "faruv_krypton_36": {
        "ies_file": "faruv_krypton_36.ies",
        "spectrum_file": "faruv_krypton_36.csv",
        "aliases": ["krypton-36", "krypton_36_r", "k-36"],
        "guv_type": "krcl",
        "peak_wavelength": 222,
        "placement": {
            "mode": "downlight",
            "angle": 0,
        },
    },
    "lumenizer_zone": {
        "ies_file": "lumenizer_zone.ies",
        "spectrum_file": "lumenizer_zone.csv",
        "aliases": ["lumenizer"],
        # "guv_type": "krcl",
        "peak_wavelength": 222,
        "placement": {
            "mode": "downlight",
            "max_tilt": 45,
            "angle": 0,
        },
        "fixture": {
            "housing_width": 0.2,
            "housing_length": 0.2,
            "housing_height": 0.08,
        },
    },
    "nukit_lantern": {
        "ies_file": "nukit_lantern.ies",
        "spectrum_file": "nukit_lantern.csv",
        "aliases": ["lantern"],
        # "guv_type": "krcl",
        "peak_wavelength": 222,
        "placement": {
            "mode": "edge",
            "angle": 0,
        },
        "fixture": {
            "housing_width": 0.086,
            "housing_length": 0.140,
            "housing_height": 0.045,
        },
    },
    "nukit_torch_go": {
        "ies_file": "nukit_torch_go.ies",
        "spectrum_file": "nukit_torch_go.csv",
        "aliases": ["torch_go", "nukit_torch_go_r01"],
        "guv_type": "krcl",
        "peak_wavelength": 222,
        "placement": {
            "angle": 0,
        },
        "fixture": {
            "housing_width": 0.05,
            "housing_length": 0.05,
            "housing_height": 0.164,
        },
    },
    "nukit_torch_v1": {
        "ies_file": "nukit_torch_v1.ies",
        "spectrum_file": "nukit_torch_v1.csv",
        "aliases": ["nukit_torch", "torch", "torch_v1"],
        "legacy": True,
        # "guv_type": "krcl",
        "peak_wavelength": 222,
        "placement": {
            # "mode": "corner",
            # "max_tilt": 45,
            "angle": 0,
        },
        "fixture": {
            "housing_width": 0.042,
            "housing_length": 0.154,
            "housing_height": 0.05,
        },
    },
    "sterilray": {
        "ies_file": "sterilray.ies",
        "spectrum_file": "sterilray.csv",
        "aliases": ["sabre","germbuster_sabre","sterilray_germbuster","sterilray_germbuster_sabre"],
        # "guv_type": "krcl",
        "peak_wavelength": 222,
        "placement": {
            "mode": "horizontal",
            "angle": 0,
        },
        "fixture": {
            "housing_width": 0.60,
            "housing_length": 0.10,
            "housing_height": 0.08,
        },
    },
    "ushio_b1": {
        "ies_file": "ushio_b1.ies",
        "spectrum_file": "ushio_b1.csv",
        "aliases": ["ushio_diffused", "b1"],
        "guv_type": "krcl",
        "peak_wavelength": 222,
        "placement": {
            "mode": "corner",
            "max_tilt": 45,
            "angle": 0,
        },
        # "fixture": {
            # "housing_width": 0.15,
            # "housing_length": 0.08,
            # "housing_height": 0.06,
        # },
    },
    "ushio_b1.5": {
        "ies_file": "ushio_b1.5.ies",
        "spectrum_file": "ushio_b1.5.csv",
        "aliases": ["ushio_diffused", "b1.5","b15"],
        "guv_type": "krcl",
        "peak_wavelength": 222,
        "placement": {
            "mode": "corner",
            "max_tilt": 45,
            "angle": 0,
        },
        # "fixture": {
            # "housing_width": 0.18,
            # "housing_length": 0.10,
            # "housing_height": 0.07,
        # },
    },
    "uvpro222_b1": {
        "ies_file": "uvpro222_b1.ies",
        "spectrum_file": "uvpro222_b1.csv",
        "aliases": ["uvpro_b1", "bioabundance_b1"],
        "guv_type": "krcl",
        "peak_wavelength": 222,
        "placement": {
            "mode": "corner",
            # "max_tilt": 45,
            "angle": 0,
        },
        "fixture": {
            "housing_width": 0.1,
            "housing_length": 0.155,
            "housing_height": 0.105,
        },
    },
    "uvpro222_b2": {
        "ies_file": "uvpro222_b2.ies",
        "spectrum_file": "uvpro222_b2.csv",
        "aliases": ["uvpro_b2", "bioabundance_b2"],
        "guv_type": "krcl",
        "peak_wavelength": 222,
        "placement": {
            "mode": "edge",
            # "max_tilt": 45,
            "angle": 0,
        },
        "fixture": {
            "housing_width": 0.1,
            "housing_length": 0.155,
            "housing_height": 0.105,
        },
    },
    "visium": {
        "ies_file": "visium.ies",
        "spectrum_file": "visium.csv",
        "aliases": ["visium_diffused"],
        "guv_type": "krcl",
        "peak_wavelength": 222,
        "placement": {
            "mode": "downlight",
            "angle": 0,
        },
        "fixture": {
            "housing_width": 0.12,
            "housing_length": 0.12,
            "housing_height": 0.06,
        },
    },
}


def _normalize(token: str) -> str:
    """Normalize keyword: lowercase, collapse whitespace/underscores/dashes to underscore."""
    return re.sub(r"[\s_\-]+", "_", str(token).strip().lower())


def resolve_keyword(token: str) -> tuple[str, dict]:
    """
    Return (canonical_key, config) for a keyword or alias.

    Supports flexible matching:
    - Case insensitive: "Ushio_B1" -> "ushio_b1"
    - Whitespace/underscores/dashes normalized: "ushio b1" -> "ushio_b1"
    - Alias lookup: "ushio" -> "ushio_b1"

    Raises:
        KeyError: If token doesn't match any key or alias
    """
    normalized = _normalize(token)

    # Direct key match (keys are already normalized in LAMP_CONFIGS)
    if normalized in LAMP_CONFIGS:
        return normalized, LAMP_CONFIGS[normalized]

    # Alias lookup - normalize aliases too for flexible matching
    for key, config in LAMP_CONFIGS.items():
        normalized_aliases = [_normalize(a) for a in config.get("aliases", [])]
        if normalized in normalized_aliases:
            return key, config

    raise KeyError(f"{token!r} not found. Valid keys: {list(LAMP_CONFIGS.keys())}")


def get_valid_keys() -> list[str]:
    """Return list of valid canonical lamp keys."""
    return list(LAMP_CONFIGS.keys())


def is_legacy(key: str) -> bool:
    """True for a preset kept only so old work still loads (a retired product)."""
    _, config = resolve_keyword(key)
    return bool(config.get("legacy", False))


def get_config(key: str) -> dict:
    """Get config dict for a lamp key or alias."""
    _, config = resolve_keyword(key)
    return config
