"""Streamlit app to make the YAML config of a retrieval. Run with: streamlit run app.py"""

import streamlit as st
import yaml

# Must be the first Streamlit command
st.set_page_config(
    page_title="Exo Skryer Config Generator",
    page_icon="🔭",
    layout="wide"
)

class FlowStyleDict(dict):
    """Dict written on one line in the YAML."""
    pass


class CustomDumper(yaml.SafeDumper):
    """YAML dumper for one line dicts and null values."""
    pass


def represent_flow_dict(dumper, data):
    """Write a dict on one line."""
    return dumper.represent_mapping('tag:yaml.org,2002:map', data.items(), flow_style=True)


def represent_none(dumper, _):
    """Write None as null."""
    return dumper.represent_scalar('tag:yaml.org,2002:null', 'null')


CustomDumper.add_representer(FlowStyleDict, represent_flow_dict)
CustomDumper.add_representer(type(None), represent_none)


# Options, with the names of kernel_registry.py. transit_1_5d_map, transit_2d, transit_3d and emission_1_5d are not in
# the app
RT_SCHEMES = ["emission_1d", "transit_1d", "transit_1_5d"]
TRANSIT_SCHEMES = ("transit_1d", "transit_1_5d")
MULTID_SCHEMES = ("transit_1_5d",)

# Parameter name tags of the limbs, or _joint
ANCHOR_TAGS = {
    "transit_1_5d": ("east", "west"),
}

# Transmission precision
RT_PRECISION_OPTIONS = ["float32", "float64"]
# All sectors at once, or one at a time (less memory)
SECTOR_LOOP_OPTIONS = ["vmap", "map"]

# Emission solvers
EM_SCHEMES = ["eaa", "toon89", "dda", "sh4", "adding_doubling"]

# T-p profiles
VERT_TP_OPTIONS = [
    "isothermal",
    "guillot",
    "modified_guillot",
    "barstow",
    "strat_rcb",
    "line",
    "milne",
    "modified_milne",
    "picket_fence",
    "mands",
]

# Parameters of each T-p profile
VERT_TP_PARAMS = {
    "isothermal": "T_iso",
    "guillot": "T_int, T_eq, log_10_k_ir, log_10_gam_v, log_10_g, f_hem",
    "modified_guillot": "as guillot, plus the modification parameters (see the vert_Tp docs)",
    "barstow": "T_strat",
    "strat_rcb": "T_strat, T_deep, log_10_p_strat, log_10_p_rcb (bar; p_rcb > p_strat), optional kappa_ad",
    "line": "T_int, T_eq, f_hem, log_10_k_ir, log_10_g, log_10_gam_v1, log_10_gam_v2, alpha",
    "milne": "T_int, log_10_k_ir, log_10_g",
    "modified_milne": "T_int, log_10_k_ir, log_10_g, T_ratio, log_10_p_t, beta",
    "picket_fence": "T_int, T_eq, log_10_k_ir, log_10_gam_v, log_10_R, Beta, log_10_g, f_hem",
    "mands": "a1, a2, log_10_P1, log_10_P2, log_10_P3, T_ref",
}

# Altitude and gravity
VERT_ALT_OPTIONS = ["p_ref", "variable_g", "hypsometric"]

# Chemistry
VERT_CHEM_OPTIONS = [
    "constant_vmr",
    "constant_vmr_clr",
    "ce",
    "fastchem_grid_jax",
    "chemulator",
    "rate_ce",
    "easychem_jax",
    "quench_approx",
    "atmodeller",
]

# Schemes that use physics.co_convention: o_fixed keeps O fixed, co_total keeps C + O fixed
CO_BACKENDS = ("ce", "rate_ce", "fastchem_grid_jax", "chemulator", "easychem_jax", "quench_approx", "atmodeller")
CO_CONVENTIONS = ["o_fixed", "co_total"]
# Schemes that read the FastChem grid
FASTCHEM_GRID_BACKENDS = ("ce", "fastchem_grid_jax", "quench_approx")
# Solar S/O and N/O, AG26
SOLAR_S_TO_O = 0.0229
SOLAR_N_TO_O = 0.138

# Mean molecular weight
VERT_MU_OPTIONS = ["dynamic", "constant", "auto"]

# Cloud profiles
VERT_CLOUD_OPTIONS = ["None", "f_sed", "f_sed_beta", "slab", "constant"]

# Line opacity: correlated-k or opacity sampling
OPAC_LINE_OPTIONS = ["ck", "os", "None"]

# Rayleigh, same for ck and os
OPAC_RAY_OPTIONS = ["ck", "os", "None"]

# CIA, same for ck and os
OPAC_CIA_OPTIONS = ["ck", "os", "None"]

# Cloud opacity
OPAC_CLOUD_OPTIONS = [
    "None", "grey_const", "grey_profile", "grey_qc", "powerlaw", "prt_deck_powerlaw",
    "f18", "f18_skew",
    "direct_nk", "nk_f18_blend",
    "madt_rayleigh", "lxmie",
    "deck_haze", "haze", "deck",
]

# Schemes without an n,k file
_OPAC_CLOUD_NO_FILE = {"direct_nk", "nk_f18_blend", "f18", "f18_skew",
                        "grey_const", "grey_profile", "grey_qc", "powerlaw", "prt_deck_powerlaw", "None", "none",
                        "deck_haze", "haze", "deck"}

# Special opacity (H-)
OPAC_SPECIAL_OPTIONS = ["ck", "os", "on", "None"]

# Cloud size distribution
CLOUD_DIST_OPTIONS = ["mono", "log_normal", "lognormal"]

# brown_dwarf has no stellar flux
EMISSION_MODES = ["planet", "brown_dwarf"]

# Correlated-k mixing rules
CK_MIX_OPTIONS = ["RORR", "PRAS", "TRANS"]
# No TRANS for emission
CK_MIX_OPTIONS_EMISSION = ["RORR", "PRAS"]
# No PRAS for the limb schemes
CK_MIX_OPTIONS_MULTID = ["RORR", "TRANS"]


def _ck_mix_options(rt_scheme) -> list:
    """Mixing rules of an RT scheme."""
    if rt_scheme == "emission_1d":
        return CK_MIX_OPTIONS_EMISSION
    if rt_scheme in MULTID_SCHEMES:
        return CK_MIX_OPTIONS_MULTID
    return CK_MIX_OPTIONS

# Samplers
SAMPLING_ENGINES = [
    "jaxns", "dynesty", "blackjax_ns", "nuts", "ultranest", "nautilus", "pymultinest", "nessai", "blackjax_smc",
    "pocomc",
]

# Platforms
RUNTIME_PLATFORMS = ["cpu", "cuda", "rocm"]

# cutoff is not available
REFRACTION_OPTIONS = ["None"]

# Line opacity species
COMMON_LINE_SPECIES = ["H2O", "CO", "CO2", "CH4", "NH3", "H2S", "HCN", "C2H2", "SO2", "OH", "Na", "K"]

# Rayleigh species, a selection of registry_ray.py
COMMON_RAY_SPECIES = ["H2", "He", "N2", "CO", "CO2", "CH4", "O2", "NH3", "Ar", "H2O", "H2S", "HCN", "SO2", "C2H2"]

# CIA pairs, H- is a special opacity
COMMON_CIA_PAIRS = ["H2-H2", "H2-He", "H2-H", "He-H"]

# Special opacity species
COMMON_SPECIAL_SPECIES = ["H-"]

# delta is a fixed value
DISTRIBUTION_TYPES = ["uniform", "delta"]

# logit samples in unconstrained space
TRANSFORM_TYPES = ["identity", "logit"]


def init_session_state():
    """Set the defaults of the session state."""
    defaults = {
        # Physics
        'rt_scheme': 'emission_1d',
        'vert_tp': 'guillot',
        'vert_cloud': 'None',
        'opac_cloud': 'None',
        # Species
        'line_species': [],
        'ray_species': ['H2', 'He'],
        'cia_species': ['H2-H2', 'H2-He'],
        # H-
        'special_hminus_enabled': False,
        'special_hminus_bf': True,
        'special_hminus_ff': True,
        # Parameters
        'params': [],
        # Sampler
        'sampling_engine': 'dynesty',
        # Chemistry
        'easychem_mode': 'scan',
        'easychem_max_steps': 64,
        'easychem_tol': 1.0e-11,
        'easychem_throw': False,
        'easychem_p0_bar': 1.0,
        'easychem_e_ref': 'H',
        'fastchem_grid_solver_mode': 'vmap',
        'fastchem_grid_bounds_mode': 'clip',
        'atmodeller_solver_multistart': 10,
        'atmodeller_solver_atol': 1.0e-6,
        'atmodeller_solver_rtol': 1.0e-6,
        'atmodeller_solver_max_steps': 256,
        'atmodeller_solver_jac': 'fwd',
    }
    # Keep the values already set in this session
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def add_parameter(name: str, dist: str, value: float = None, low: float = None,
                  high: float = None, transform: str = "identity", init: float = None, **extra):
    """Add a parameter to the list.

    Parameters
    ----------
    name : str
        Parameter name.
    dist : str
        delta (fixed value) or uniform (low to high).
    transform : str
        identity or logit.
    init : float, optional
        Initial value.
    extra
        Other YAML keys, e.g. marginalise and jitter_model.
    """
    param = {"name": name, "dist": dist, "transform": transform}
    if dist == "delta":
        param["value"] = value
    else:
        param["low"] = low
        param["high"] = high
        if init is not None:
            param["init"] = init
    param.update({k: v for k, v in extra.items() if v is not None})
    st.session_state.params.append(param)


def remove_parameter(index: int):
    """Remove a parameter from the list."""
    if 0 <= index < len(st.session_state.params):
        st.session_state.params.pop(index)


def _parse_text_list(raw: str) -> list[str]:
    if not raw:
        return []
    parts = []
    for line in raw.replace(",", "\n").splitlines():
        item = line.strip()
        if item:
            parts.append(item)
    return parts


def _parse_mapping_lines(raw: str) -> dict[str, str]:
    mappings: dict[str, str] = {}
    if not raw:
        return mappings
    for line in raw.splitlines():
        item = line.strip()
        if not item or ":" not in item:
            continue
        key, value = item.split(":", 1)
        key = key.strip()
        value = value.strip()
        if key and value:
            mappings[key] = value
    return mappings


def _param_name_for_rt(base_name: str) -> str:
    """Add _joint to a parameter name if the RT scheme needs a tag."""
    name = str(base_name)
    rt = st.session_state.get("rt_scheme")
    if rt in ANCHOR_TAGS:
        if name.endswith(tuple(f"_{t}" for t in ("joint",) + ANCHOR_TAGS[rt])):
            return name
        return f"{name}_joint"
    return name


def _add_cloud_profile_params(add):
    """Add the parameters of the selected cloud profile, f_sed if none is selected."""
    profile = st.session_state.get("vert_cloud", "None")
    add("log_10_q_c", "uniform", low=-12, high=0, transform="logit", init=0)
    if profile == "constant":
        return
    # Top and thickness of the slab
    if profile == "slab":
        add("log_10_p_top_slab", "uniform", low=-6, high=2, transform="logit", init=-2)
        add("log_10_dp_slab",    "uniform", low=-2, high=2, transform="logit", init=0.5)
        return
    # Cloud base, and the decrease above it
    add("log_10_p_base", "uniform", low=-8, high=3, transform="logit", init=0)
    if profile == "f_sed_beta":
        add("log_10_alpha_top", "uniform", low=-2, high=1, transform="logit", init=0.3)
        add("log_10_beta_0",    "uniform", low=-2, high=2, transform="logit", init=0)
    else:
        add("log_10_f_sed", "uniform", low=-2, high=2, transform="logit", init=0)


def _none_if_disabled(value):
    if value in (None, "None", "none", "off", "false", "0", ""):
        return None
    return value


def _none_string_if_disabled(value):
    """As _none_if_disabled, but gives the string "None"."""
    return "None" if _none_if_disabled(value) is None else value


def build_config() -> dict:
    """Config from the session state."""
    config = {}

    # Data
    config['data'] = {}
    # Observed spectra, stellar spectrum and NASA-9 tables
    if st.session_state.get('obs_path'):
        config['data']['obs'] = st.session_state.obs_path
    if st.session_state.get('obs_east_path'):
        config['data']['obs_east'] = st.session_state.obs_east_path
    if st.session_state.get('obs_west_path'):
        config['data']['obs_west'] = st.session_state.obs_west_path
    if st.session_state.get('obs_cov_path'):
        config['data']['obs_cov'] = st.session_state.obs_cov_path
    if st.session_state.get('stellar_path'):
        config['data']['stellar'] = st.session_state.stellar_path
    if st.session_state.get('nasa9_path'):
        config['data']['nasa9'] = st.session_state.nasa9_path

    # Physics
    config['physics'] = {
        'nlay': st.session_state.get('nlay', 99),
        'vert_Tp': st.session_state.get('vert_tp', 'guillot'),
        'vert_alt': st.session_state.get('vert_alt', 'p_ref'),
        'vert_chem': st.session_state.get('vert_chem', 'constant_vmr'),
        'vert_mu': st.session_state.get('vert_mu', 'dynamic'),
        # Written as "None" if off: the opacities must be set, and a missing opac_special is on
        'vert_cloud': _none_string_if_disabled(st.session_state.get('vert_cloud', 'None')),
        'opac_line': _none_string_if_disabled(st.session_state.get('opac_line', 'ck')),
        'opac_ray': _none_string_if_disabled(st.session_state.get('opac_ray', 'os')),
        'opac_cia': _none_string_if_disabled(st.session_state.get('opac_cia', 'os')),
        'opac_cloud': _none_string_if_disabled(st.session_state.get('opac_cloud', 'None')),
        'opac_special': _none_string_if_disabled(st.session_state.get('opac_special', 'None')),
        'cloud_dist': st.session_state.get('cloud_dist', 'mono'),
        'rt_scheme': st.session_state.get('rt_scheme', 'emission_1d'),
        # Emission
        'em_scheme': st.session_state.get('em_scheme', 'eaa')
        if st.session_state.get('rt_scheme') == 'emission_1d'
        else None,
        'emission_mode': st.session_state.get('emission_mode', 'planet')
        if st.session_state.get('rt_scheme') == 'emission_1d'
        else None,
        # 1D schemes only
        'contri_func': (
            st.session_state.get('contri_func', False)
            if st.session_state.get('rt_scheme') not in MULTID_SCHEMES
            else False
        ),
        # Transmission
        'refraction': "None" if st.session_state.get('rt_scheme') in TRANSIT_SCHEMES else None,
    }
    rt = st.session_state.get('rt_scheme')
    if rt in TRANSIT_SCHEMES:
        # Transmission options, only if not the default
        if st.session_state.get('rt_precision', 'float32') != 'float32':
            config['physics']['rt_precision'] = st.session_state.rt_precision
        if rt in MULTID_SCHEMES and st.session_state.get('sector_loop', 'vmap') != 'vmap':
            config['physics']['sector_loop'] = st.session_state.sector_loop
        if st.session_state.get('iceberg_cloud', False):
            config['physics']['iceberg_cloud'] = True
    if (
        st.session_state.get('vert_chem') in CO_BACKENDS
        and st.session_state.get('co_convention', 'o_fixed') != 'o_fixed'
    ):
        config['physics']['co_convention'] = st.session_state.co_convention
    # Remove empty values
    config['physics'] = {k: v for k, v in config['physics'].items() if v is not None}

    # Opacities. opac_line: ck needs opac.ck
    use_ck = bool(st.session_state.get('use_ck', False)) or st.session_state.get('opac_line', 'ck') == 'ck'
    config['opac'] = {
        'wl_master': st.session_state.get('wl_master', ''),
        'full_grid': st.session_state.get('full_grid', True),
        'ck': use_ck,
    }
    if use_ck:
        ck_mix = st.session_state.get('ck_mix', 'RORR')
        # No TRANS for emission
        if ck_mix not in _ck_mix_options(st.session_state.get('rt_scheme')):
            ck_mix = 'RORR'
        config['opac']['ck_mix'] = ck_mix
    # pchip is the default
    if st.session_state.get('T_interp', 'pchip') == 'linear':
        config['opac']['T_interp'] = 'linear'

    # Line species
    if st.session_state.line_species:
        config['opac']['line'] = []
        for species in st.session_state.line_species:
            entry = {'species': species['name']}
            if species.get('path'):
                entry['path'] = species['path']
            config['opac']['line'].append(FlowStyleDict(entry))

    # Rayleigh species
    if st.session_state.ray_species:
        config['opac']['ray'] = [FlowStyleDict({'species': s}) for s in st.session_state.ray_species]

    # CIA pairs
    if st.session_state.cia_species:
        config['opac']['cia'] = []
        for pair in st.session_state.cia_species:
            entry = {'species': pair}
            cia_path = st.session_state.get(f'cia_path_{pair}')
            if cia_path:
                entry['path'] = cia_path
            config['opac']['cia'].append(FlowStyleDict(entry))

    # H-
    if st.session_state.get("special_hminus_enabled", False):
        bf_on = bool(st.session_state.get("special_hminus_bf", True))
        ff_on = bool(st.session_state.get("special_hminus_ff", True))
        config['opac']['special'] = [FlowStyleDict({'species': 'H-', 'bf': bf_on, 'ff': ff_on})]

    # Cloud n,k file
    if st.session_state.get('cloud_opac_path'):
        config['opac']['cloud'] = [FlowStyleDict({'path': st.session_state.cloud_opac_path})]

    # Parameters, one line each
    if st.session_state.params:
        config['params'] = [FlowStyleDict(p) for p in st.session_state.params]

    # Chemistry
    vert_chem = st.session_state.get('vert_chem', 'constant_vmr')
    if vert_chem == 'easychem_jax':
        easychem_species = _parse_text_list(st.session_state.get('easychem_species', ''))
        # Species, elements and solver
        easychem_block = {
            'species': easychem_species,
            'solver': {
                'mode': st.session_state.get('easychem_mode', 'scan'),
                'max_steps': int(st.session_state.get('easychem_max_steps', 64)),
                'tol': float(st.session_state.get('easychem_tol', 1.0e-11)),
                'throw': bool(st.session_state.get('easychem_throw', False)),
            },
            'p0_bar': float(st.session_state.get('easychem_p0_bar', 1.0)),
            'e_ref': st.session_state.get('easychem_e_ref', 'H'),
        }
        easychem_elements = _parse_text_list(st.session_state.get('easychem_elements', ''))
        if easychem_elements:
            easychem_block['elements'] = easychem_elements
        config['easychem_jax'] = easychem_block

    elif vert_chem in FASTCHEM_GRID_BACKENDS:
        grid_path = st.session_state.get('fastchem_grid_path', '')
        # FastChem grid file, interpolation and species names
        fc_block = {
            'grid_path': grid_path,
            'solver': {
                'mode': st.session_state.get('fastchem_grid_solver_mode', 'vmap'),
                'interp': st.session_state.get('fastchem_grid_solver_interp', 'pchip'),
            },
            'bounds': {
                'mode': st.session_state.get('fastchem_grid_bounds_mode', 'clip'),
            },
        }
        species_map = _parse_mapping_lines(st.session_state.get('fastchem_grid_species_map', ''))
        if species_map:
            fc_block['species_map'] = species_map
        config['fastchem_grid_jax'] = fc_block

    elif vert_chem == 'chemulator':
        # Emulator model and the S/O and N/O ratios
        ch_block = {
            'source': st.session_state.get('chemulator_source', 'bundled'),
            's_to_o': float(st.session_state.get('chemulator_s_to_o', SOLAR_S_TO_O)),
            'n_to_o': float(st.session_state.get('chemulator_n_to_o', SOLAR_N_TO_O)),
            'clamp': bool(st.session_state.get('chemulator_clamp', True)),
        }
        if st.session_state.get('chemulator_model', '').strip():
            ch_block['model'] = st.session_state.chemulator_model.strip()
        config['chemulator'] = ch_block

    # Quenched species
    if vert_chem == 'quench_approx':
        quench_species = _parse_text_list(st.session_state.get('quench_species', ''))
        if quench_species:
            config['quench_approx'] = {'quench_species': quench_species}

    elif vert_chem == 'atmodeller':
        # Gas species and solver
        species_network = _parse_text_list(st.session_state.get('atmodeller_species_network', ''))
        config['atmodeller'] = {
            'species_network': species_network,
            'solver': {
                'max_starts': int(st.session_state.get('atmodeller_solver_multistart', 10)),
                'atol': float(st.session_state.get('atmodeller_solver_atol', 1.0e-6)),
                'rtol': float(st.session_state.get('atmodeller_solver_rtol', 1.0e-6)),
                'max_steps': int(st.session_state.get('atmodeller_solver_max_steps', 256)),
                'jac': st.session_state.get('atmodeller_solver_jac', 'fwd'),
            },
        }

    # Sampler
    engine = st.session_state.get('sampling_engine', 'jaxns')
    config['sampling'] = {'engine': engine}

    if engine == 'jaxns':
        jaxns_config = {
            'max_samples': st.session_state.get('jaxns_max_samples', 100000),
            'num_live_points': st.session_state.get('jaxns_num_live_points', 1000),
            's': st.session_state.get('jaxns_s', 4),  # slices per dimension
            'k': st.session_state.get('jaxns_k', 0),  # phantom samples
            'c': st.session_state.get('jaxns_c') or None,  # parallel chains, None is automatic
            'allocation_target': st.session_state.get('jaxns_allocation_target', 'uniform'),
            'replacement_width': st.session_state.get('jaxns_replacement_width') or None,  # None is 10 per parameter
            'checkpoint_dir': st.session_state.get('jaxns_checkpoint_dir') or None,
            'checkpoint_cadence': st.session_state.get('jaxns_checkpoint_cadence', 3600),
            'verbose': st.session_state.get('jaxns_verbose', True),
            'posterior_samples': st.session_state.get('jaxns_posterior_samples', 10000),
            'seed': st.session_state.get('jaxns_seed', 42),
        }

        # Stopping conditions
        termination = {
            'ess': st.session_state.get('jaxns_ess', 10000),
            'dlogZ': st.session_state.get('jaxns_dlogz', 0.1),
            'max_samples': st.session_state.get('jaxns_term_max_samples', 100000),
        }
        # Optional
        if st.session_state.get('jaxns_evidence_uncert'):
            termination['evidence_uncert'] = st.session_state.get('jaxns_evidence_uncert')
        if st.session_state.get('jaxns_max_num_likelihood_evaluations'):
            termination['max_num_likelihood_evaluations'] = st.session_state.get('jaxns_max_num_likelihood_evaluations')
        if st.session_state.get('jaxns_rtol'):
            termination['rtol'] = st.session_state.get('jaxns_rtol')
        if st.session_state.get('jaxns_atol'):
            termination['atol'] = st.session_state.get('jaxns_atol')

        jaxns_config['termination'] = termination
        config['sampling']['jaxns'] = jaxns_config
    elif engine == 'dynesty':
        # Live points, bounds and stopping
        dynesty_config = {
            'nlive': st.session_state.get('dynesty_nlive', 1000),
            'bound': st.session_state.get('dynesty_bound', 'multi'),
            'sample': st.session_state.get('dynesty_sample', 'auto'),
            'dlogz': st.session_state.get('dynesty_dlogz', 0.1),
            'dynamic': st.session_state.get('dynesty_dynamic', False),
            'print_progress': st.session_state.get('dynesty_print_progress', True),
            'seed': st.session_state.get('dynesty_seed', 42),
        }
        # Optional
        if st.session_state.get('dynesty_maxiter'):
            dynesty_config['maxiter'] = st.session_state.get('dynesty_maxiter')
        if st.session_state.get('dynesty_maxcall'):
            dynesty_config['maxcall'] = st.session_state.get('dynesty_maxcall')
        if st.session_state.get('dynesty_bootstrap'):
            dynesty_config['bootstrap'] = st.session_state.get('dynesty_bootstrap')
        if st.session_state.get('dynesty_enlarge'):
            dynesty_config['enlarge'] = st.session_state.get('dynesty_enlarge')
        if st.session_state.get('dynesty_update_interval'):
            dynesty_config['update_interval'] = st.session_state.get('dynesty_update_interval')

        config['sampling']['dynesty'] = dynesty_config
    elif engine == 'blackjax_ns':
        # Live points, inner steps and batches
        config['sampling']['blackjax_ns'] = {
            'num_live_points': st.session_state.get('blackjax_num_live_points', 1000),
            'num_inner_steps': st.session_state.get('blackjax_num_inner_steps', 30),
            'num_delete': st.session_state.get('blackjax_num_delete', 500),
            'batch_size': st.session_state.get('blackjax_batch_size', 32),
            'dlogz_stop': st.session_state.get('blackjax_dlogz_stop', 0.1),
            'seed': st.session_state.get('blackjax_seed', 42),
            'posterior_samples': st.session_state.get('blackjax_posterior_samples', 10000),
            'jit': st.session_state.get('blackjax_jit', True),
        }
    elif engine == 'nessai':
        # Live points, stopping and checkpoints
        nessai_config = {
            'nlive': st.session_state.get('nessai_nlive', 2000),
            'stopping': st.session_state.get('nessai_stopping', 0.1),
            'seed': st.session_state.get('nessai_seed', 42),
            'output': st.session_state.get('nessai_output', 'nessai_run'),
            'resume': st.session_state.get('nessai_resume', False),
            'checkpointing': st.session_state.get('nessai_checkpointing', True),
            'checkpoint_interval': st.session_state.get('nessai_checkpoint_interval', 600),
            'pytorch_threads': st.session_state.get('nessai_pytorch_threads', 1),
            'plot': st.session_state.get('nessai_plot', False),
            'log_level': st.session_state.get('nessai_log_level', 'INFO'),
        }
        # Optional
        if st.session_state.get('nessai_max_iteration'):
            nessai_config['max_iteration'] = st.session_state.get('nessai_max_iteration')

        config['sampling']['nessai'] = nessai_config
    elif engine == 'blackjax_smc':
        # Particles, steps for each temperature and checkpoints
        config['sampling']['blackjax_smc'] = {
            'num_particles': st.session_state.get('blackjax_smc_num_particles', 1000),
            'num_mcmc_steps': st.session_state.get('blackjax_smc_num_mcmc_steps', 25),
            'target_ess': st.session_state.get('blackjax_smc_target_ess', 3.0),
            'max_iterations': st.session_state.get('blackjax_smc_max_iterations', 200),
            'batch_size': st.session_state.get('blackjax_smc_batch_size', 32),
            'posterior_samples': st.session_state.get('blackjax_smc_posterior_samples', 5000),
            'seed': st.session_state.get('blackjax_smc_seed', 42),
            'resume': st.session_state.get('blackjax_smc_resume', False),
            'checkpoint': st.session_state.get('blackjax_smc_checkpoint', 'blackjax_smc_checkpoint.npz'),
            'checkpoint_interval': st.session_state.get('blackjax_smc_checkpoint_interval', 600),
        }
    elif engine == 'pocomc':
        # Particles, sample sizes and state files
        config['sampling']['pocomc'] = {
            'n_effective': st.session_state.get('pocomc_n_effective', 512),
            'n_active': st.session_state.get('pocomc_n_active', 256),
            'n_total': st.session_state.get('pocomc_n_total', 4096),
            'n_evidence': st.session_state.get('pocomc_n_evidence', 4096),
            'batch_size': st.session_state.get('pocomc_batch_size', 32) or None,  # None is n_active
            'posterior_samples': st.session_state.get('pocomc_posterior_samples', 5000),
            'seed': st.session_state.get('pocomc_seed', 42),
            'output': st.session_state.get('pocomc_output', 'pocomc_run'),
            'resume': st.session_state.get('pocomc_resume', False),
            'save_every': st.session_state.get('pocomc_save_every', 5) or None,  # None is no state files
            'pytorch_threads': st.session_state.get('pocomc_pytorch_threads', 1),
            'progress': st.session_state.get('pocomc_progress', False),
        }
    elif engine == 'nuts':
        # Backend, warmup, draws and chains
        config['sampling']['nuts'] = {
            'backend': st.session_state.get('nuts_backend', 'numpyro'),
            'warmup': st.session_state.get('nuts_warmup', 1000),
            'draws': st.session_state.get('nuts_draws', 1000),
            'chains': st.session_state.get('nuts_chains', 1),
            'seed': st.session_state.get('nuts_seed', 42),
        }
    elif engine == 'ultranest':
        # Live points and stopping
        ultranest_config = {
            'num_live_points': st.session_state.get('ultranest_num_live_points', 1000),
            'min_num_live_points': st.session_state.get('ultranest_min_live_points', 1000),
            'dlogz': st.session_state.get('ultranest_dlogz', 0.1),
            'verbose': st.session_state.get('ultranest_verbose', True),
            'log_dir': st.session_state.get('ultranest_log_dir', 'ultranest_run'),
            'resume': st.session_state.get('ultranest_resume', False),
        }
        # Optional
        if st.session_state.get('ultranest_max_iters'):
            ultranest_config['max_iters'] = st.session_state.get('ultranest_max_iters')
        if st.session_state.get('ultranest_show_status') is not None:
            ultranest_config['show_status'] = st.session_state.get('ultranest_show_status')
        if st.session_state.get('ultranest_frac_remain'):
            ultranest_config['frac_remain'] = st.session_state.get('ultranest_frac_remain')
        if st.session_state.get('ultranest_use_stepsampler'):
            ultranest_config['use_stepsampler'] = True
            ultranest_config['stepsampler_nsteps'] = st.session_state.get('ultranest_stepsampler_nsteps', 30)
            ultranest_config['stepsampler_direction'] = st.session_state.get(
                'ultranest_stepsampler_direction', 'mixture'
            )

        config['sampling']['ultranest'] = ultranest_config
    elif engine == 'pymultinest':
        # Live points, tolerance and output
        pymultinest_config = {
            'n_live_points': st.session_state.get('pymultinest_n_live_points', 1000),
            'evidence_tolerance': st.session_state.get('pymultinest_evidence_tolerance', 0.1),
            'sampling_efficiency': st.session_state.get('pymultinest_sampling_efficiency', 0.3),
            'seed': st.session_state.get('pymultinest_seed', 42),
            'verbose': st.session_state.get('pymultinest_verbose', True),
            'outputfiles_basename': st.session_state.get('pymultinest_outputfiles_basename', 'pymultinest_'),
            'resume': st.session_state.get('pymultinest_resume', False),
        }
        # Optional
        if st.session_state.get('pymultinest_n_iter_before_update'):
            pymultinest_config['n_iter_before_update'] = st.session_state.get('pymultinest_n_iter_before_update')
        if st.session_state.get('pymultinest_null_log_evidence'):
            pymultinest_config['null_log_evidence'] = st.session_state.get('pymultinest_null_log_evidence')
        if st.session_state.get('pymultinest_max_modes'):
            pymultinest_config['max_modes'] = st.session_state.get('pymultinest_max_modes')
        if st.session_state.get('pymultinest_mode_tolerance'):
            pymultinest_config['mode_tolerance'] = st.session_state.get('pymultinest_mode_tolerance')
        if st.session_state.get('pymultinest_importance_nested_sampling') is not None:
            pymultinest_config['importance_nested_sampling'] = st.session_state.get(
                'pymultinest_importance_nested_sampling'
            )
        if st.session_state.get('pymultinest_multimodal') is not None:
            pymultinest_config['multimodal'] = st.session_state.get('pymultinest_multimodal')
        if st.session_state.get('pymultinest_const_efficiency_mode') is not None:
            pymultinest_config['const_efficiency_mode'] = st.session_state.get('pymultinest_const_efficiency_mode')

        config['sampling']['pymultinest'] = pymultinest_config

    elif engine == 'nautilus':
        # Live points, networks and checkpoint
        nautilus_config = {
            'n_live': st.session_state.get('nautilus_n_live', 2000),
            'split_threshold': st.session_state.get('nautilus_split_threshold', 100),
            'n_networks': st.session_state.get('nautilus_n_networks', 4),
            'seed': st.session_state.get('nautilus_seed', 42),
            'filepath': st.session_state.get('nautilus_filepath', 'nautilus_checkpoint.hdf5'),
            'resume': st.session_state.get('nautilus_resume', False),
            'f_live': st.session_state.get('nautilus_f_live', 0.01),
            'n_shell': st.session_state.get('nautilus_n_shell', 1),
            'discard_exploration': st.session_state.get('nautilus_discard_exploration', False),
            'equal_weight': st.session_state.get('nautilus_equal_weight', True),
            'verbose': st.session_state.get('nautilus_verbose', True),
        }
        # Optional
        if st.session_state.get('nautilus_n_update'):
            nautilus_config['n_update'] = int(st.session_state.get('nautilus_n_update'))
        if st.session_state.get('nautilus_n_batch'):
            nautilus_config['n_batch'] = int(st.session_state.get('nautilus_n_batch'))
        if st.session_state.get('nautilus_n_like_new_bound'):
            nautilus_config['n_like_new_bound'] = int(st.session_state.get('nautilus_n_like_new_bound'))
        if st.session_state.get('nautilus_n_eff'):
            nautilus_config['n_eff'] = float(st.session_state.get('nautilus_n_eff'))
        if st.session_state.get('nautilus_n_like_max'):
            nautilus_config['n_like_max'] = int(st.session_state.get('nautilus_n_like_max'))
        if st.session_state.get('nautilus_timeout'):
            nautilus_config['timeout'] = float(st.session_state.get('nautilus_timeout'))
        config['sampling']['nautilus'] = nautilus_config

    # Runtime
    config['runtime'] = {
        'platform': st.session_state.get('platform', 'cpu'),
    }
    if config['runtime']['platform'] in ('gpu', 'cuda') and st.session_state.get('cuda_devices'):
        config['runtime']['cuda_visible_devices'] = st.session_state.cuda_devices
    if config['runtime']['platform'] == 'rocm' and st.session_state.get('rocm_devices'):
        config['runtime']['rocm_visible_devices'] = st.session_state.rocm_devices
    if st.session_state.get('threads'):
        config['runtime']['threads'] = st.session_state.threads
    # GPU memory
    config['runtime']['preallocate'] = bool(st.session_state.get('preallocate', False))
    config['runtime']['mem_fraction'] = float(st.session_state.get('mem_fraction', 0.75))
    # On by default
    if not st.session_state.get('log_compiles', True):
        config['runtime']['log_compiles'] = False

    return config


def config_to_yaml(config: dict) -> str:
    """Config as YAML text."""
    return yaml.dump(
        config,
        Dumper=CustomDumper,
        default_flow_style=False,
        sort_keys=False,
        allow_unicode=True
    )


def render_data_section():
    """Data files."""
    st.header("Data Configuration")
    st.markdown("Specify paths to input data files.")

    # File paths
    col1, col2 = st.columns(2)
    with col1:
        # Observed spectra
        st.text_input("Observation file path", key="obs_path",
                      placeholder="e.g., ../data/spectrum.txt")
        st.text_input("East (evening) limb observation path", key="obs_east_path",
                      placeholder="Limb spectra: transit_1_5d")
        st.text_input("West (morning) limb observation path", key="obs_west_path",
                      placeholder="Limb spectra: transit_1_5d")
        st.text_input("Limb covariance (obs_cov, .npy)", key="obs_cov_path",
                      placeholder="Optional: joint east/west covariance, e.g. ../limb_cov.npy")
    with col2:
        # Stellar spectrum and chemistry data
        st.text_input("Stellar spectrum path", key="stellar_path",
                      placeholder="e.g., ../data/stellar.txt")
        st.text_input("NASA9 database path", key="nasa9_path",
                      placeholder="e.g., ../../NASA9")


def render_physics_section():
    """Physics schemes."""
    st.header("Physics Configuration")
    st.caption("Names are the same as in the YAML config.")

    col1, col2, col3 = st.columns(3)

    with col1:
        # Geometry and RT options
        st.subheader("Radiative Transfer")
        # Geometry, and the parameter tags it needs
        st.selectbox("RT Scheme", RT_SCHEMES, key="rt_scheme")
        rt = st.session_state.rt_scheme
        if rt in ANCHOR_TAGS:
            tags = ", ".join(f"`_{t}`" for t in ("joint",) + ANCHOR_TAGS[rt])
            st.info(f"{rt} YAML parameters must end in {tags}. Quick-add helpers use `_joint` by default. "
                    "All columns share `R_p` and `log_10_g` at `p_ref` (use `_joint`); one anchor can be an "
                    "offset of another with `delta_<name>_<tag>`.")

        if rt in TRANSIT_SCHEMES:
            # Precision and memory of the transmission geometries
            st.selectbox("RT precision", RT_PRECISION_OPTIONS, key="rt_precision",
                         help="float32 (default) is faster; float64 for full double precision.")
            if rt in MULTID_SCHEMES:
                st.selectbox("Sector loop", SECTOR_LOOP_OPTIONS, key="sector_loop",
                             help="vmap: all sectors at once (default); map: one at a time, less memory.")
            st.checkbox(
                "Iceberg clouds (iceberg_cloud)",
                key="iceberg_cloud",
                help="Cloud in an azimuthal wedge: f_cld, phi_0_cld, theta_0_cld (_joint when tagged). "
                "Needs vert_cloud/opac_cloud or the grey deck (log_10_k_cld, log_10_p_cld); not with f_cloud.",
            )

        # Emission options
        if st.session_state.rt_scheme == "emission_1d":
            st.selectbox("Emission Scheme", EM_SCHEMES, key="em_scheme")
            st.selectbox("Emission Mode", EMISSION_MODES, key="emission_mode")

        # Layers
        st.number_input("Number of layers", min_value=10, max_value=500, value=99, key="nlay")
        if rt not in MULTID_SCHEMES:
            st.checkbox("Calculate contribution function", key="contri_func")

    with col2:
        st.subheader("Vertical Structure")
        # T-p profile with its parameters
        st.selectbox("T-P Profile", VERT_TP_OPTIONS, key="vert_tp")
        tp_hint = VERT_TP_PARAMS.get(st.session_state.vert_tp)
        if tp_hint:
            st.caption(f"Parameters: {tp_hint}")
        # Altitude and chemistry
        st.selectbox("Altitude Reference", VERT_ALT_OPTIONS, key="vert_alt")
        st.selectbox("Chemistry", VERT_CHEM_OPTIONS, key="vert_chem")
        if st.session_state.get("vert_chem") in CO_BACKENDS:
            st.selectbox("C/O convention (co_convention)", CO_CONVENTIONS, key="co_convention",
                         help="o_fixed (default): O scales with [M/H], C = C/O x O. co_total: C + O fixed, "
                              "split by C/O. FastChem grids must match the convention they were built with.")
        # Mean molecular weight and clouds
        st.selectbox("Mean Molecular Weight", VERT_MU_OPTIONS, key="vert_mu")
        st.selectbox("Cloud Profile", VERT_CLOUD_OPTIONS, key="vert_cloud")

    with col3:
        st.subheader("Opacity Sources")
        # Method for each opacity source
        st.selectbox("Line Opacity", OPAC_LINE_OPTIONS, key="opac_line")
        st.selectbox("Rayleigh Scattering", OPAC_RAY_OPTIONS, key="opac_ray")
        st.selectbox("CIA Opacity", OPAC_CIA_OPTIONS, key="opac_cia")
        st.selectbox("Cloud Opacity", OPAC_CLOUD_OPTIONS, key="opac_cloud")
        st.selectbox("Special Opacity", OPAC_SPECIAL_OPTIONS, key="opac_special")
        # Cloud particle sizes and refraction
        if st.session_state.vert_cloud != "None":
            st.selectbox("Cloud Size Distribution", CLOUD_DIST_OPTIONS, key="cloud_dist")
        if st.session_state.get('rt_scheme') in TRANSIT_SCHEMES:
            st.selectbox("Refraction", REFRACTION_OPTIONS, key="refraction",
                         help="cutoff is temporarily unavailable while the transmission RT is unified.")


def render_opac_section():
    """Opacity tables and species."""
    st.header("Opacity Configuration")
    st.info("Use `.zarr.zip` opacity tables. The old `.npz` and `.h5` tables also work.")

    col1, col2 = st.columns(2)
    with col1:
        st.text_input("Wavelength master grid", key="wl_master",
                      placeholder="e.g., ../../opac_data/wl_R20000.txt")
        st.checkbox("Full wavelength grid", value=True, key="full_grid")
        st.selectbox("Opacity T interpolation (T_interp)", ["pchip", "linear"], key="T_interp",
                     help="pchip (default): monotone cubic in log T, smooth gradients. linear: linear in log T.")
    with col2:
        # Always on for opac_line: ck
        line_ck = st.session_state.get('opac_line', 'ck') == 'ck'
        if line_ck:
            st.session_state['use_ck'] = True
        st.checkbox("Use correlated-k tables", key="use_ck", disabled=line_ck,
                    help="Required (and set automatically) when Line Opacity is ck.")
        if st.session_state.get('use_ck'):
            ck_options = _ck_mix_options(st.session_state.get('rt_scheme'))
            # TRANS is not valid for emission
            if st.session_state.get('ck_mix') not in ck_options:
                st.session_state['ck_mix'] = 'RORR'
            st.selectbox("CK mixing rule", ck_options, key="ck_mix")
            if st.session_state.get('rt_scheme') == "emission_1d":
                st.caption("TRANS is transit-only and is not available for emission.")

    # Add a line species
    st.subheader("Line Opacity Species")

    col1, col2, col3 = st.columns([2, 3, 1])
    with col1:
        new_species = st.selectbox("Add species", [""] + COMMON_LINE_SPECIES, key="new_line_species")
    with col2:
        new_path = st.text_input("Path (optional)", key="new_line_path",
                                  placeholder="e.g., ../../opac_data/os/H2O_R20000.zarr.zip")
    with col3:
        # Space to align the button
        st.write("")
        st.write("")
        if st.button("Add", key="add_line_species") and new_species:
            st.session_state.line_species.append({'name': new_species, 'path': new_path})
            st.rerun()

    # Selected species
    if st.session_state.line_species:
        for i, species in enumerate(st.session_state.line_species):
            col1, col2, col3 = st.columns([2, 4, 1])
            with col1:
                st.text(species['name'])
            with col2:
                st.text(species.get('path', ''))
            with col3:
                if st.button("Remove", key=f"rm_line_{i}"):
                    st.session_state.line_species.pop(i)
                    st.rerun()

    # Rayleigh and CIA species
    st.subheader("Rayleigh Scattering Species")
    ray_species = st.multiselect("Select species", COMMON_RAY_SPECIES,
                                  default=st.session_state.ray_species, key="ray_select")
    st.session_state.ray_species = ray_species

    st.subheader("CIA Pairs")
    cia_species = st.multiselect("Select CIA pairs", COMMON_CIA_PAIRS,
                                  default=st.session_state.cia_species, key="cia_select")
    st.session_state.cia_species = cia_species
    st.caption("CIA custom paths should point to `.zarr.zip` tables when you override the defaults.")

    # H-
    st.subheader("Special Opacity Sources")
    special_on = st.checkbox("Enable H- continuum (bf/ff)", key="special_hminus_enabled")
    if special_on:
        col_bf, col_ff = st.columns(2)
        with col_bf:
            st.checkbox(
                "H- bound-free (bf)", value=st.session_state.get("special_hminus_bf", True), key="special_hminus_bf"
            )
        with col_ff:
            st.checkbox(
                "H- free-free (ff)", value=st.session_state.get("special_hminus_ff", True), key="special_hminus_ff"
            )

    # n,k file
    opac_cloud_sel = st.session_state.get('opac_cloud', 'None')
    if opac_cloud_sel and opac_cloud_sel not in _OPAC_CLOUD_NO_FILE:
        st.subheader("Cloud Opacity")
        st.text_input("Cloud opacity data path", key="cloud_opac_path",
                      placeholder="e.g., ../../opac_data/nk/silicate_nk.txt")


def render_chemistry_backend_section():
    """Options of the chemistry scheme."""
    st.header("Chemistry Backend")
    vert_chem = st.session_state.get("vert_chem", "constant_vmr")
    st.markdown(f"Chemistry scheme: `{vert_chem}`")

    if vert_chem == "easychem_jax":
        st.info("Needs `data.nasa9` and the parameters `M_to_H` and `C_to_O`.")
        st.subheader("easychem_jax")
        # Species and elements
        st.text_area(
            "Species list",
            key="easychem_species",
            height=220,
            placeholder="One species per line, e.g.\nH2O\nCO\nCO2\nCH4",
        )
        st.text_area(
            "Elements (optional)",
            key="easychem_elements",
            height=120,
            placeholder="One element per line, e.g.\nH\nHe\nC\nN\nO",
        )
        # Solver options
        col1, col2, col3 = st.columns(3)
        with col1:
            st.selectbox("Solver mode", ["scan", "vmap"], key="easychem_mode")
            st.number_input("Max steps", min_value=1, value=64, key="easychem_max_steps")
        with col2:
            st.number_input("Tolerance", value=1.0e-11, format="%.3e", key="easychem_tol")
        with col3:
            st.checkbox("Throw on solver failure", key="easychem_throw",
                        help="Off: a failed layer rejects that point. On: stop the run (useful for debugging).")
            st.number_input("P0 [bar]", min_value=0.0, value=1.0, key="easychem_p0_bar")
            st.text_input("Reference element", key="easychem_e_ref")

    elif vert_chem in FASTCHEM_GRID_BACKENDS:
        st.info("Needs a FastChem grid and the parameters `M_to_H` and `C_to_O`"
                + (", `log_10_Kzz` and `log_10_g`." if vert_chem == "quench_approx" else "."))
        st.subheader("FastChem grid")
        # Grid file
        st.text_input(
            "Grid path",
            key="fastchem_grid_path",
            placeholder="e.g. ../../FastChem/fastchem_grid_MH_CO_gas_AG26_log10.zarr.zip",
        )
        # Interpolation, and names of the species in the grid
        col1, col2 = st.columns(2)
        with col1:
            st.selectbox("Solver mode", ["vmap", "scan"], key="fastchem_grid_solver_mode")
            st.selectbox("Interpolation", ["pchip", "linear"], key="fastchem_grid_solver_interp",
                         help="pchip (default): monotone cubic, smooth gradients. linear: multilinear.")
        with col2:
            st.selectbox("Bounds mode", ["clip"], key="fastchem_grid_bounds_mode")
        st.text_area(
            "Species map overrides (optional)",
            key="fastchem_grid_species_map",
            height=120,
            placeholder="One mapping per line, e.g.\nCO: C1O1\nH2O: H2O1",
        )
        # Species to quench
        if vert_chem == "quench_approx":
            st.text_area(
                "Quenched species",
                key="quench_species",
                height=150,
                placeholder="One species per line, e.g.\nCO\nCO2\nCH4\nNH3",
            )

    elif vert_chem == "chemulator":
        st.info("Neural network emulator of FastChem with condensation. Needs the parameters `M_to_H` and `C_to_O`, "
                "`S_to_O` and `N_to_O` are optional.")
        st.subheader("chemulator")
        # Model file, and the ratios used without S_to_O and N_to_O parameters
        col1, col2 = st.columns(2)
        with col1:
            st.selectbox("Source", ["bundled", "installed"], key="chemulator_source",
                         help="bundled: the copy in Exo Skryer. installed: an installed chemulator package.")
            st.text_input("Model file (optional)", key="chemulator_model",
                          placeholder="default: the bundled model")
            st.checkbox("Clamp inputs to the training domain", value=True, key="chemulator_clamp")
        with col2:
            st.number_input("S/O (if no S_to_O parameter)", value=SOLAR_S_TO_O, format="%.4f", key="chemulator_s_to_o")
            st.number_input("N/O (if no N_to_O parameter)", value=SOLAR_N_TO_O, format="%.4f", key="chemulator_n_to_o")

    elif vert_chem == "rate_ce":
        st.info("Needs `data.nasa9` and the parameters `M_to_H` and `C_to_O`.")

    elif vert_chem == "atmodeller":
        st.info("Needs the `atmodeller` package and the parameters `M_to_H` and `C_to_O`.")
        st.subheader("atmodeller")
        # Gas species
        st.text_area(
            "Species network",
            key="atmodeller_species_network",
            height=220,
            placeholder="One species per line, e.g.\nH2O_g\nCO_g\nCH4_g\nH2_g\nHe_g",
        )
        # Solver options
        col1, col2 = st.columns(2)
        with col1:
            st.number_input("Max starts", min_value=1, value=10, key="atmodeller_solver_multistart")
            st.number_input("Absolute tolerance", value=1.0e-6, format="%.3e", key="atmodeller_solver_atol")
            st.number_input("Relative tolerance", value=1.0e-6, format="%.3e", key="atmodeller_solver_rtol")
        with col2:
            st.number_input("Max steps", min_value=1, value=256, key="atmodeller_solver_max_steps")
            st.selectbox("Jacobian mode", ["fwd", "bwd"], key="atmodeller_solver_jac")

    else:
        st.info("No options for this chemistry scheme.")


def render_params_section():
    """Fixed (delta) and sampled (uniform) parameters."""
    st.header("Retrieval Parameters")

    # Fixed parameters
    st.subheader("Fixed Parameters (constants)")
    st.markdown("Constant in the retrieval.")

    # Add one parameter
    col1, col2, col3 = st.columns([2, 2, 1])
    with col1:
        delta_name = st.text_input("Parameter name", key="new_delta_name",
                                    placeholder="e.g., R_s, p_bot, p_top")
    with col2:
        delta_value = st.number_input("Value", key="new_delta_value", value=0.0, format="%g")
    with col3:
        st.write("")
        if st.button("Add Fixed", key="add_delta_btn"):
            if delta_name:
                add_parameter(_param_name_for_rt(delta_name), "delta", value=delta_value, transform="identity")
                st.rerun()

    # List of fixed parameters
    delta_params = [p for p in st.session_state.params if p['dist'] == 'delta']
    if delta_params:
        # One row for each parameter, with a delete button
        for i, param in enumerate(st.session_state.params):
            if param['dist'] != 'delta':
                continue
            col1, col2, col3 = st.columns([2, 2, 1])
            with col1:
                st.text(param['name'])
            with col2:
                st.text(f"{param.get('value', 'N/A')}")
            with col3:
                if st.button("X", key=f"rm_delta_{i}"):
                    remove_parameter(i)
                    st.rerun()
    else:
        st.info("No fixed parameters added yet.")

    st.divider()

    # Sampled parameters
    st.subheader("Sampled Parameters (retrieved)")
    st.markdown("Uniform priors.")

    # Chemistry parameters
    chem_backend = st.session_state.get("vert_chem", "constant_vmr")
    if chem_backend in {
        "ce", "rate_ce", "fastchem_grid_jax", "chemulator", "easychem_jax", "atmodeller", "quench_approx",
    }:
        st.markdown("**Chemistry parameters**")
        # Priors on [M/H] and C/O
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("Add M_to_H and C_to_O", key="add_bulk_chem_params"):
                existing = {p.get("name") for p in st.session_state.params}
                mh_name = _param_name_for_rt("M_to_H")
                co_name = _param_name_for_rt("C_to_O")
                if mh_name not in existing:
                    add_parameter(mh_name, "uniform", low=-2.0, high=3.0, transform="logit", init=0.0)
                if co_name not in existing:
                    add_parameter(co_name, "uniform", low=0.1, high=2.0, transform="logit", init=0.55)
                st.rerun()
        with col_b:
            # Priors for quenching, with Kzz and gravity
            if chem_backend == "quench_approx" and st.button("Add quench params", key="add_quench_param_bundle"):
                existing = {p.get("name") for p in st.session_state.params}
                for name, kwargs in {
                    _param_name_for_rt("M_to_H"): dict(low=-2.0, high=3.0, init=0.0),
                    _param_name_for_rt("C_to_O"): dict(low=0.1, high=2.0, init=0.55),
                    _param_name_for_rt("log_10_Kzz"): dict(low=5.0, high=11.0, init=8.0),
                    _param_name_for_rt("log_10_g"): dict(low=2.0, high=5.5, init=3.5),
                }.items():
                    if name not in existing:
                        add_parameter(name, "uniform", transform="logit", **kwargs)
                st.rerun()

    # Cloud parameters
    opac_cloud_sel = st.session_state.get("opac_cloud", "None")
    if opac_cloud_sel in ("f18_skew", "f18"):
        st.markdown("**F18 cloud parameters**")
        if st.button("Add F18 continuum params", key="add_f18_params"):
            # Continuum: size, density and the F18 coefficients
            existing = {p.get("name") for p in st.session_state.params}
            def _add(name, dist, **kw):
                param_name = _param_name_for_rt(name)
                if param_name not in existing:
                    add_parameter(param_name, dist, **kw)
            _add_cloud_profile_params(_add)
            _add("log_10_cld_r",      "uniform", low=-3,  high=2,    transform="logit", init=0)
            _add("cld_rho",           "delta",   value=2.5, transform="identity")
            _add("cld_Q0",            "uniform", low=0.1,  high=65.0, transform="logit", init=1.0)
            _add("cld_Q1",            "delta",   value=4.21, transform="identity")
            _add("cld_a",             "uniform", low=3.0,  high=7.0,  transform="logit", init=4.0)
            st.rerun()

    # Skewed feature
    if opac_cloud_sel == "f18_skew":
        st.markdown("**Skew-normal feature parameters**")
        if st.button("Add skew-normal feature params", key="add_f18_skew_params"):
            # Feature: strength, centre, width and skewness
            existing = {p.get("name") for p in st.session_state.params}
            def _add(name, dist, **kw):
                param_name = _param_name_for_rt(name)
                if param_name not in existing:
                    add_parameter(param_name, dist, **kw)
            _add("cld_amp",   "uniform", low=0.0,  high=3.0,  transform="logit", init=0.5)
            _add("cld_lam0",  "uniform", low=8.0,  high=13.0, transform="logit", init=10.0)
            _add("cld_omega", "uniform", low=0.2,  high=3.0,  transform="logit", init=1.0)
            _add("cld_xi",    "uniform", low=0.0,  high=8.0,  transform="logit", init=0.0)
            _add("cld_x0",    "delta",   value=0.5, transform="identity")
            st.rerun()

    # n and k at the nodes
    if opac_cloud_sel in ("direct_nk", "nk_f18_blend"):
        st.markdown("**n,k node parameters**")
        col_nk1, col_nk2 = st.columns(2)
        with col_nk1:
            # 13 wavelength nodes with n and log10 k
            if st.button("Add direct_nk params (13 nodes)", key="add_direct_nk_params"):
                existing = {p.get("name") for p in st.session_state.params}
                def _add(name, dist, **kw):
                    param_name = _param_name_for_rt(name)
                    if param_name not in existing:
                        add_parameter(param_name, dist, **kw)
                _add_cloud_profile_params(_add)
                _add("log_10_cld_r",     "uniform", low=-3,  high=2,   transform="logit", init=0)
                _add("cld_rho",          "delta",   value=2.5, transform="identity")
                wl_nodes = [7.0, 7.5, 8.0, 8.25, 8.5, 8.75, 9.0, 9.25, 9.5, 10.0, 10.5, 11.0, 11.5]
                for i, wl in enumerate(wl_nodes):
                    _add(f"wl_node_{i}", "delta", value=wl, transform="identity")
                for i in range(13):
                    _add(f"n_{i}",         "uniform", low=0.3, high=4.0, transform="logit", init=1.0)
                    _add(f"log_10_k_{i}",  "uniform", low=-6,  high=1,   transform="logit", init=0)
                st.rerun()
        with col_nk2:
            # Second cloud, with the F18 fit
            if opac_cloud_sel == "nk_f18_blend" and st.button("Add F18 blend params", key="add_nk_f18_blend_params"):
                existing = {p.get("name") for p in st.session_state.params}
                def _add(name, dist, **kw):
                    param_name = _param_name_for_rt(name)
                    if param_name not in existing:
                        add_parameter(param_name, dist, **kw)
                _add("log_10_cld_r_f18", "uniform", low=-3,  high=2,    transform="logit", init=0)
                _add("cld_rho_f18",      "delta",   value=2.5, transform="identity")
                _add("cld_Q0",           "uniform", low=0.1,  high=50.0, transform="logit", init=1.0)
                _add("cld_Q1",           "delta",   value=4.21, transform="identity")
                _add("cld_a",            "uniform", low=3.0,  high=7.0,  transform="logit", init=4.0)
                st.rerun()

    # Grey opacity that follows the condensate
    if opac_cloud_sel == "grey_qc":
        st.markdown("**grey_qc parameters**: the opacity is 10^log_10_k_cld_grey x q_c, so `log_10_k_cld_grey` is "
                    "fixed and `log_10_q_c` sets the opacity.")
        if st.button("Add grey_qc params", key="add_grey_qc_params"):
            existing = {p.get("name") for p in st.session_state.params}
            def _add(name, dist, **kw):
                param_name = _param_name_for_rt(name)
                if param_name not in existing:
                    add_parameter(param_name, dist, **kw)
            _add_cloud_profile_params(_add)
            _add("log_10_k_cld_grey", "delta", value=0.0, transform="identity")
            st.rerun()

    # Deck with a power law
    if opac_cloud_sel == "prt_deck_powerlaw":
        # Deck pressure, and strength and slope of the power law
        st.markdown("**prt_deck_powerlaw parameters**: deck below `log_10_p_cloud` [bar] and an opacity of "
                    "`10**log_10_kappa_0 (lambda / 0.35 um)**gamma_scat` [cm2 g-1] in every layer.")
        if st.button("Add prt_deck_powerlaw params", key="add_prt_cloud_params"):
            existing = {p.get("name") for p in st.session_state.params}
            def _add(name, dist, **kw):
                param_name = _param_name_for_rt(name)
                if param_name not in existing:
                    add_parameter(param_name, dist, **kw)
            _add("log_10_p_cloud",  "uniform", low=-6, high=2, transform="logit", init=-1)
            _add("log_10_kappa_0",  "uniform", low=-6, high=4, transform="logit", init=-1)
            _add("gamma_scat",      "uniform", low=-6, high=1, transform="logit", init=-2)
            st.rerun()

    # Error inflation and instrument offsets
    st.markdown("**Error inflation and instrument offsets**")
    st.caption("Marginalised parameters are integrated out of the likelihood instead of sampled, and drawn for each "
               "posterior sample afterwards. Fix the offset of the reference instrument to 0.")
    col_j1, col_j2, col_j3, col_j4, col_j5 = st.columns([1.4, 1.4, 1, 1, 1])
    with col_j1:
        st.selectbox("Jitter c", ["marginalised", "sampled"], key="jitter_mode",
                     help="log10 of the error inflation.")
    with col_j2:
        jm_opts = (
            ["additive", "multiplicative"] if st.session_state.get("jitter_mode") == "marginalised" else ["additive"]
        )
        st.selectbox(
            "Noise model",
            jm_opts,
            key="jitter_model",
            help="additive: dy^2 + 10^(2c) (Line et al. 2015). multiplicative: (10^c dy)^2, marginalised only.",
        )
    # c is log10 of an uncertainty (additive) or of a factor (multiplicative)
    jmodel = st.session_state.get("jitter_model", "additive")
    c_lo0, c_hi0 = (-1.0, 1.5) if jmodel == "multiplicative" else (-10.0, -2.0)
    with col_j3:
        st.number_input("c low", value=c_lo0, format="%g", key=f"jitter_low_{jmodel}")
    with col_j4:
        st.number_input("c high", value=c_hi0, format="%g", key=f"jitter_high_{jmodel}")
    with col_j5:
        st.write("")
        if st.button("Add c", key="add_jitter_btn"):
            existing = {p.get("name") for p in st.session_state.params}
            name = _param_name_for_rt("c")
            if name not in existing:
                marg = st.session_state.get("jitter_mode") == "marginalised"
                model = st.session_state.get("jitter_model", "additive")
                lo = float(st.session_state.get(f"jitter_low_{model}", -10.0))
                hi = float(st.session_state.get(f"jitter_high_{model}", -2.0))
                add_parameter(name, "uniform", low=lo, high=hi, transform="logit", init=0.5 * (lo + hi),
                              marginalise=True if marg else None,
                              jitter_model=model if model != "additive" else None)
            st.rerun()
    # Prior on the offset of one instrument
    col_o1, col_o2, col_o3, col_o4, col_o5 = st.columns([1.4, 1.4, 1, 1, 1])
    with col_o1:
        st.text_input("Offset group", key="offset_group", placeholder="label in the obs file, e.g. NRS1")
    with col_o2:
        st.checkbox("Integrate out (analytic)", value=True, key="offset_marginalise",
                    help="Untick to sample the offset.")
    with col_o3:
        st.number_input("Offset low [ppm]", value=-500.0, format="%g", key="offset_low")
    with col_o4:
        st.number_input("Offset high [ppm]", value=500.0, format="%g", key="offset_high")
    with col_o5:
        st.write("")
        if st.button("Add offset", key="add_offset_btn"):
            group = st.session_state.get("offset_group", "").strip()
            if group:
                name = _param_name_for_rt(f"offset_{group}")
                if name not in {p.get("name") for p in st.session_state.params}:
                    lo, hi = float(st.session_state.offset_low), float(st.session_state.offset_high)
                    add_parameter(name, "uniform", low=lo, high=hi, transform="logit", init=0.5 * (lo + hi),
                                  marginalise=True if st.session_state.get("offset_marginalise") else None)
                st.rerun()

    # H- parameters
    if st.session_state.get("special_hminus_enabled", False):
        st.markdown("**H- parameters**: free-free uses `log_10_ne_over_ntot` and `log_10_H_over_H2`.")
        if st.button("Add H- params", key="add_hminus_param_bundle"):
            existing = {p.get("name") for p in st.session_state.params}

            def ensure_uniform(name, low, high, init):
                param_name = _param_name_for_rt(name)
                if param_name in existing:
                    return
                add_parameter(param_name, "uniform", low=low, high=high, transform="logit", init=init)
                existing.add(param_name)

            # H- abundance, and H and electrons for free-free
            ensure_uniform("log_10_f_H-", low=-12, high=-2, init=-6)
            if st.session_state.get("special_hminus_ff", True):
                ensure_uniform("log_10_H_over_H2", low=-12, high=2, init=-6)
                ensure_uniform("log_10_ne_over_ntot", low=-12, high=-2, init=-7)
            st.rerun()

    # Other parameters
    col1, col2, col3, col4, col5 = st.columns([2, 1.5, 1.5, 1.5, 1])
    with col1:
        uniform_name = st.text_input("Parameter name", key="new_uniform_name",
                                      placeholder="e.g., log_10_f_H2O or log_10_f_H2O_east")
    with col2:
        uniform_low = st.number_input("Lower", key="new_uniform_low", value=0.0, format="%g")
    with col3:
        uniform_high = st.number_input("Upper", key="new_uniform_high", value=0.0, format="%g")
    with col4:
        uniform_init = st.number_input("Init", key="new_uniform_init", value=None, format="%g",
                                        help="Initial value, leave empty for the centre of the prior")
    with col5:
        st.write("")
        if st.button("Add Sampled", key="add_uniform_btn"):
            if uniform_name:
                add_parameter(_param_name_for_rt(uniform_name), "uniform", low=uniform_low, high=uniform_high,
                            transform="logit", init=uniform_init)
                st.rerun()

    # List of sampled parameters
    uniform_params = [p for p in st.session_state.params if p['dist'] == 'uniform']
    if uniform_params:
        # Table header
        col1, col2, col3, col4, col5 = st.columns([2, 1.5, 1.5, 1.5, 1])
        with col1:
            st.markdown("**Name**")
        with col2:
            st.markdown("**Lower**")
        with col3:
            st.markdown("**Upper**")
        with col4:
            st.markdown("**Init**")

        # One row for each parameter, with a delete button
        for i, param in enumerate(st.session_state.params):
            if param['dist'] != 'uniform':
                continue
            col1, col2, col3, col4, col5 = st.columns([2, 1.5, 1.5, 1.5, 1])
            with col1:
                tags = [t for t in ("marginalised" if param.get("marginalise") else None,
                                    param.get("jitter_model")) if t]
                st.text(param['name'] + (f"  ({', '.join(tags)})" if tags else ""))
            with col2:
                st.text(f"{param.get('low', 'N/A')}")
            with col3:
                st.text(f"{param.get('high', 'N/A')}")
            with col4:
                st.text(f"{param.get('init', '-')}")
            with col5:
                if st.button("X", key=f"rm_uniform_{i}"):
                    remove_parameter(i)
                    st.rerun()
    else:
        st.info("No sampled parameters added yet.")

    st.divider()

    # Remove all parameters
    if st.session_state.params and st.button("Clear All Parameters"):
        st.session_state.params = []
        st.rerun()


def render_sampling_section():
    """Sampler and its options."""
    st.header("Sampling Configuration")

    engine = st.selectbox("Sampling Engine", SAMPLING_ENGINES, key="sampling_engine")

    st.divider()

    # Options of the chosen sampler
    if engine == "jaxns":
        # JAXNS
        st.subheader("JAXNS Configuration")

        with st.expander("Basic Settings", expanded=True):
            col1, col2, col3 = st.columns(3)
            with col1:
                st.number_input("Max samples", min_value=1000, value=100000, key="jaxns_max_samples")
                st.number_input("Num live points", min_value=50, value=1000, key="jaxns_num_live_points")
                st.number_input("Slices per dimension (s)", min_value=1, value=4, key="jaxns_s")
            with col2:
                st.number_input("Phantom samples (k)", min_value=0, value=0, key="jaxns_k")
                st.number_input("Parallel chains (c)", min_value=0, value=0, key="jaxns_c",
                               help="0 = auto")
                st.number_input("Posterior samples", min_value=100, value=10000, key="jaxns_posterior_samples")
            with col3:
                st.checkbox("Verbose", value=True, key="jaxns_verbose")

        # Stopping conditions
        with st.expander("Termination Criteria", expanded=True):
            col1, col2, col3 = st.columns(3)
            with col1:
                st.number_input("ESS target", min_value=10, value=10000, key="jaxns_ess")
                st.number_input("dlogZ", min_value=0.001, value=0.1, format="%.4f", key="jaxns_dlogz")
            with col2:
                st.number_input("Term max samples", min_value=1000, value=100000, key="jaxns_term_max_samples")
                st.number_input(
                    "Evidence uncert (optional)", min_value=0.0, value=0.0, format="%.4f", key="jaxns_evidence_uncert"
                )
            with col3:
                st.number_input(
                    "Max likelihood evals (optional)", min_value=0, value=0, key="jaxns_max_num_likelihood_evaluations"
                )
                st.number_input("rtol (optional)", min_value=0.0, value=0.0, format="%.6f", key="jaxns_rtol")

        with st.expander("Advanced Settings"):
            col1, col2 = st.columns(2)
            with col1:
                st.number_input("atol (optional)", min_value=0.0, value=0.0, format="%.6f", key="jaxns_atol")
                st.selectbox("Allocation target", ["uniform", "evidence_improving", "posterior_improving"],
                             key="jaxns_allocation_target")
                st.number_input("Replacement width (optional)", min_value=0, value=0, key="jaxns_replacement_width",
                                help="Parallel chains; 0 = 10 x free parameters")
            with col2:
                st.number_input("Random seed", min_value=0, value=42, key="jaxns_seed")
                st.text_input(
                    "Checkpoint directory (optional)",
                    value="",
                    key="jaxns_checkpoint_dir",
                    help="Relative to the experiment directory. A checkpoint found here is resumed automatically.",
                )
                st.number_input("Checkpoint cadence (s)", min_value=1, value=3600, key="jaxns_checkpoint_cadence",
                                help="Minimum seconds between saves")

    elif engine == "dynesty":
        # dynesty
        st.subheader("Dynesty Configuration")

        with st.expander("Basic Settings", expanded=True):
            col1, col2 = st.columns(2)
            with col1:
                st.number_input("N live points", min_value=50, value=1000, key="dynesty_nlive")
                st.selectbox("Bounding method", ["multi", "single", "balls", "cubes"], key="dynesty_bound")
                st.selectbox("Sampling method", ["auto", "unif", "rwalk", "slice", "rslice"], key="dynesty_sample")
            with col2:
                st.number_input("dlogz", min_value=0.001, value=0.1, format="%.4f", key="dynesty_dlogz")
                st.checkbox("Dynamic nested sampling", key="dynesty_dynamic")
                st.checkbox("Print progress", value=True, key="dynesty_print_progress")

        with st.expander("Advanced Settings"):
            col1, col2 = st.columns(2)
            with col1:
                st.number_input(
                    "Max iterations (optional)", min_value=0, value=0, key="dynesty_maxiter", help="0 = unlimited"
                )
                st.number_input(
                    "Max function calls (optional)", min_value=0, value=0, key="dynesty_maxcall", help="0 = unlimited"
                )
                st.number_input("Bootstrap (optional)", min_value=0, value=0, key="dynesty_bootstrap")
            with col2:
                st.number_input(
                    "Enlarge factor (optional)", min_value=0.0, value=0.0, format="%.2f", key="dynesty_enlarge"
                )
                st.number_input("Update interval (optional)", min_value=0, value=0, key="dynesty_update_interval")
                st.number_input("Random seed", min_value=0, value=42, key="dynesty_seed")

    elif engine == "blackjax_ns":
        # BlackJAX nested sampling
        st.subheader("BlackJAX NS Configuration")
        col1, col2 = st.columns(2)
        with col1:
            st.number_input("Num live points", min_value=50, value=1000, key="blackjax_num_live_points")
            st.number_input("Num inner steps", min_value=10, value=30, key="blackjax_num_inner_steps")
            st.number_input("Num delete", min_value=1, value=500, key="blackjax_num_delete")
            st.number_input("Batch size", min_value=0, value=32, key="blackjax_batch_size",
                            help="Particles evaluated together; 0 = all at once. Lower this if memory runs out.")
        with col2:
            st.number_input("dlogz stop", min_value=0.001, value=0.1, format="%.4f", key="blackjax_dlogz_stop")
            st.number_input("Posterior samples", min_value=100, value=10000, key="blackjax_posterior_samples")
            st.number_input("Random seed", min_value=0, value=42, key="blackjax_seed")
            st.checkbox("JIT compile", value=True, key="blackjax_jit")

    elif engine == "nessai":
        # nessai
        st.subheader("nessai Configuration")
        col1, col2 = st.columns(2)
        with col1:
            st.number_input("Live points", min_value=50, value=2000, key="nessai_nlive")
            st.number_input("Stopping (dlogZ)", min_value=0.001, value=0.1, format="%.4f", key="nessai_stopping")
            st.number_input("PyTorch threads", min_value=1, value=1, key="nessai_pytorch_threads")
        with col2:
            st.number_input("Random seed", min_value=0, value=42, key="nessai_seed")
            st.checkbox("Resume from checkpoint", value=False, key="nessai_resume")

        # Output and checkpoints
        with st.expander("Output & Advanced Settings"):
            col1, col2 = st.columns(2)
            with col1:
                st.text_input("Output directory", value="nessai_run", key="nessai_output",
                              help="Relative paths are resolved from the experiment directory")
                st.checkbox("Write checkpoints", value=True, key="nessai_checkpointing")
                st.number_input("Checkpoint interval (s)", min_value=1, value=600, key="nessai_checkpoint_interval")
            with col2:
                st.number_input(
                    "Max iterations (optional)", min_value=0, value=0, key="nessai_max_iteration", help="0 = unlimited"
                )
                st.selectbox("Log level", ["INFO", "DEBUG", "WARNING", "ERROR"], key="nessai_log_level")
                st.checkbox("Write diagnostic plots", value=False, key="nessai_plot")

    elif engine == "blackjax_smc":
        # BlackJAX SMC
        st.subheader("BlackJAX SMC Configuration")
        col1, col2 = st.columns(2)
        with col1:
            st.number_input("Particles", min_value=50, value=1000, key="blackjax_smc_num_particles")
            st.number_input("MCMC steps per temperature", min_value=1, value=25, key="blackjax_smc_num_mcmc_steps")
            st.number_input(
                "Target ESS (multiple of particles)", min_value=0.1, value=3.0, key="blackjax_smc_target_ess"
            )
        with col2:
            st.number_input("Posterior samples", min_value=100, value=5000, key="blackjax_smc_posterior_samples")
            st.number_input("Random seed", min_value=0, value=42, key="blackjax_smc_seed")
            st.checkbox("Resume from checkpoint", value=False, key="blackjax_smc_resume")

        # Memory and checkpoints
        with st.expander("Memory & Checkpoint Settings"):
            col1, col2 = st.columns(2)
            with col1:
                st.number_input("Max temperature steps", min_value=1, value=200, key="blackjax_smc_max_iterations",
                                help="Upper limit on temperature steps; sets the stored array size")
                st.number_input("Batch size", min_value=0, value=32, key="blackjax_smc_batch_size",
                                help="Particles evaluated together; 0 = all at once. Lower this if memory runs out.")
            with col2:
                st.text_input("Checkpoint file", value="blackjax_smc_checkpoint.npz", key="blackjax_smc_checkpoint",
                              help="Relative to the experiment directory")
                st.number_input(
                    "Checkpoint interval (s)", min_value=1, value=600, key="blackjax_smc_checkpoint_interval"
                )

    elif engine == "pocomc":
        # pocoMC
        st.subheader("pocoMC Configuration")
        col1, col2 = st.columns(2)
        with col1:
            st.number_input("Effective sample size", min_value=64, value=512, key="pocomc_n_effective")
            st.number_input("Active particles", min_value=32, value=256, key="pocomc_n_active")
            st.number_input("Total effective samples", min_value=256, value=4096, key="pocomc_n_total")
        with col2:
            st.number_input("Evidence samples", min_value=0, value=4096, key="pocomc_n_evidence")
            st.number_input("Posterior samples", min_value=100, value=5000, key="pocomc_posterior_samples")
            st.number_input("Random seed", min_value=0, value=42, key="pocomc_seed")
            st.checkbox("Resume from state", value=False, key="pocomc_resume")

        # Output and memory
        with st.expander("Output & Advanced Settings"):
            col1, col2 = st.columns(2)
            with col1:
                st.text_input("Output directory", value="pocomc_run", key="pocomc_output",
                              help="Relative paths are resolved from the experiment directory")
                st.number_input("Save state every N iterations", min_value=0, value=5, key="pocomc_save_every",
                                help="0 = no state files")
            with col2:
                st.number_input("Batch size", min_value=0, value=32, key="pocomc_batch_size",
                                help="Particles per likelihood batch; 0 = Active particles")
                st.number_input("PyTorch threads", min_value=1, value=1, key="pocomc_pytorch_threads")
                st.checkbox("Show progress bar", value=False, key="pocomc_progress")

    elif engine == "nuts":
        # NUTS
        st.subheader("NUTS (HMC) Configuration")
        col1, col2 = st.columns(2)
        with col1:
            st.selectbox("Backend", ["numpyro", "blackjax"], key="nuts_backend")
            st.number_input("Warmup steps", min_value=100, value=1000, key="nuts_warmup")
            st.number_input("Draws", min_value=100, value=1000, key="nuts_draws")
        with col2:
            st.number_input("Chains", min_value=1, value=1, key="nuts_chains")
            st.number_input("Random seed", min_value=0, value=42, key="nuts_seed")

    elif engine == "ultranest":
        # UltraNest
        st.subheader("UltraNest Configuration")

        with st.expander("Basic Settings", expanded=True):
            col1, col2 = st.columns(2)
            with col1:
                st.number_input("Num live points", min_value=50, value=1000, key="ultranest_num_live_points")
                st.number_input("Min live points", min_value=10, value=1000, key="ultranest_min_live_points")
            with col2:
                st.number_input("dlogz", min_value=0.001, value=0.1, format="%.4f", key="ultranest_dlogz")
                st.checkbox("Verbose", value=True, key="ultranest_verbose")
                st.checkbox("Resume", key="ultranest_resume")

        with st.expander("Advanced Settings"):
            col1, col2 = st.columns(2)
            with col1:
                st.number_input(
                    "Max iterations (optional)", min_value=0, value=0, key="ultranest_max_iters", help="0 = unlimited"
                )
                st.text_input("Run directory", value="ultranest_run", key="ultranest_log_dir",
                              help="Relative paths are resolved from the experiment directory")
            with col2:
                st.checkbox("Show status", value=True, key="ultranest_show_status")
                st.number_input("frac_remain (optional)", min_value=0.0, max_value=1.0, value=0.0, format="%.3f",
                                key="ultranest_frac_remain", help="0 = UltraNest default")
                st.checkbox("Use step sampler", key="ultranest_use_stepsampler")
                if st.session_state.get("ultranest_use_stepsampler"):
                    st.number_input("Step sampler steps", min_value=1, value=30, key="ultranest_stepsampler_nsteps")
                    st.selectbox("Step sampler direction", ["mixture", "random"], key="ultranest_stepsampler_direction")

    elif engine == "pymultinest":
        # PyMultiNest
        st.subheader("PyMultiNest Configuration")

        with st.expander("Basic Settings", expanded=True):
            col1, col2 = st.columns(2)
            with col1:
                st.number_input("N live points", min_value=50, value=1000, key="pymultinest_n_live_points")
                st.number_input(
                    "Evidence tolerance", min_value=0.01, value=0.1, format="%.2f", key="pymultinest_evidence_tolerance"
                )
                st.number_input(
                    "Sampling efficiency",
                    min_value=0.01,
                    max_value=1.0,
                    value=0.3,
                    format="%.2f",
                    key="pymultinest_sampling_efficiency",
                )
            with col2:
                st.checkbox("Verbose", value=True, key="pymultinest_verbose")
                st.checkbox("Resume", key="pymultinest_resume")
                st.number_input("Random seed", min_value=-1, value=-1, key="pymultinest_seed",
                               help="-1 = random seed")

        with st.expander("Advanced Settings"):
            col1, col2 = st.columns(2)
            with col1:
                st.text_input("Output file prefix", value="pymultinest_", key="pymultinest_outputfiles_basename",
                              help="Relative paths are resolved from the experiment directory")
                st.number_input(
                    "N iter before update (optional)", min_value=0, value=0, key="pymultinest_n_iter_before_update"
                )
                st.number_input(
                    "Null log evidence (optional)", value=0.0, format="%.2e", key="pymultinest_null_log_evidence"
                )
                st.number_input("Max modes (optional)", min_value=0, value=0, key="pymultinest_max_modes")
                st.number_input("Mode tolerance (optional)", value=0.0, format="%.2e", key="pymultinest_mode_tolerance")
            with col2:
                st.checkbox("Importance nested sampling", key="pymultinest_importance_nested_sampling")
                st.checkbox("Multimodal", value=True, key="pymultinest_multimodal")
                st.checkbox("Constant efficiency mode", key="pymultinest_const_efficiency_mode")

    elif engine == "nautilus":
        # Nautilus
        st.subheader("Nautilus Configuration")

        with st.expander("Basic Settings", expanded=True):
            col1, col2 = st.columns(2)
            with col1:
                st.number_input("N live points", min_value=50, value=2000, key="nautilus_n_live")
                st.number_input("Split threshold", min_value=10, value=100, key="nautilus_split_threshold")
                st.number_input("N networks", min_value=1, value=4, key="nautilus_n_networks")
                st.number_input(
                    "f_live", min_value=0.001, max_value=1.0, value=0.01, format="%.4f", key="nautilus_f_live"
                )
            with col2:
                st.number_input("N shell", min_value=1, value=1, key="nautilus_n_shell")
                st.checkbox("Discard exploration", key="nautilus_discard_exploration")
                st.checkbox("Equal weight", value=True, key="nautilus_equal_weight")
                st.checkbox("Verbose", value=True, key="nautilus_verbose")
                st.checkbox("Resume", key="nautilus_resume")

        # Checkpoint and limits
        with st.expander("Checkpoint & Advanced Settings"):
            col1, col2 = st.columns(2)
            with col1:
                st.text_input("Checkpoint filepath", value="nautilus_checkpoint.hdf5", key="nautilus_filepath")
                st.number_input("Random seed", min_value=0, value=42, key="nautilus_seed")
                st.number_input(
                    "N update (optional)", min_value=0, value=0, key="nautilus_n_update", help="0 = default"
                )
                st.number_input("N batch (optional)", min_value=0, value=0, key="nautilus_n_batch", help="0 = default")
            with col2:
                st.number_input(
                    "N like new bound (optional)",
                    min_value=0,
                    value=0,
                    key="nautilus_n_like_new_bound",
                    help="0 = default",
                )
                st.number_input(
                    "N eff (optional)",
                    min_value=0.0,
                    value=0.0,
                    format="%.1f",
                    key="nautilus_n_eff",
                    help="0 = default",
                )
                st.number_input(
                    "N like max (optional)", min_value=0, value=0, key="nautilus_n_like_max", help="0 = default"
                )
                st.number_input(
                    "Timeout seconds (optional)",
                    min_value=0.0,
                    value=0.0,
                    format="%.1f",
                    key="nautilus_timeout",
                    help="0 = no timeout",
                )


def render_runtime_section():
    """Platform, devices and memory."""
    st.header("Runtime Configuration")

    col1, col2, col3 = st.columns(3)
    with col1:
        # Platform and devices
        st.selectbox("Platform", RUNTIME_PLATFORMS, key="platform")
    with col2:
        # Devices of the chosen platform
        if st.session_state.get("platform") == "rocm":
            st.text_input("ROCm visible devices", key="rocm_devices", placeholder="e.g., 0,1")
        else:
            st.text_input("CUDA visible devices", key="cuda_devices", placeholder="e.g., 0,1")
    with col3:
        # CPU threads and GPU memory
        st.number_input("CPU threads", min_value=1, value=1, key="threads")
        st.checkbox("Preallocate GPU memory (preallocate)", value=False, key="preallocate",
                    help="Off: GPU memory is allocated when needed.")
        st.number_input("GPU memory fraction (mem_fraction)", min_value=0.05, max_value=1.0, value=0.75,
                        step=0.05, key="mem_fraction", help="XLA_PYTHON_CLIENT_MEM_FRACTION when preallocating.")
    # Print the compile times
    st.checkbox("Log JIT compilations (log_compiles)", value=True, key="log_compiles",
                help="Print the time of each compilation.")


def render_yaml_preview():
    """Show the YAML and the download button."""
    st.header("Generated YAML Configuration")

    # Make the YAML
    config = build_config()
    yaml_str = config_to_yaml(config)

    # Show the YAML, with download and copy buttons
    col1, col2 = st.columns([3, 1])
    with col1:
        st.code(yaml_str, language="yaml")
    with col2:
        st.download_button(
            label="Download YAML",
            data=yaml_str,
            file_name="retrieval_config.yaml",
            mime="text/yaml"
        )

        if st.button("Copy to Clipboard"):
            st.code(yaml_str)
            st.info("Copy the YAML above manually (Ctrl+C / Cmd+C)")


def persist_widget_state():
    """Keep the values of widgets that are not shown, Streamlit removes them otherwise. Buttons cannot be set."""
    for key in list(st.session_state.keys()):
        if not str(key).startswith(("add_", "rm_")):
            st.session_state[key] = st.session_state[key]


def main():
    """Title, sidebar and the selected section."""
    # Session
    init_session_state()
    persist_widget_state()

    # Title and menu
    st.title("Exo Skryer Configuration Generator")
    st.markdown("Make the YAML config of a retrieval.")

    st.sidebar.title("Sections")
    section = st.sidebar.radio(
        "Navigate to:",
        ["Data", "Physics", "Chemistry Backend", "Opacity", "Parameters", "Sampling", "Runtime", "Preview & Export"]
    )

    # Summary of the setup
    st.sidebar.divider()
    st.sidebar.markdown("### Summary")
    st.sidebar.markdown(f"**RT Scheme:** {st.session_state.get('rt_scheme', 'N/A')}")
    st.sidebar.markdown(f"**Sampler:** {st.session_state.get('sampling_engine', 'N/A')}")
    st.sidebar.markdown(f"**Parameters:** {len(st.session_state.params)}")
    st.sidebar.markdown(f"**Line Species:** {len(st.session_state.line_species)}")

    # Show the chosen section
    if section == "Data":
        render_data_section()
    elif section == "Physics":
        render_physics_section()
    elif section == "Chemistry Backend":
        render_chemistry_backend_section()
    elif section == "Opacity":
        render_opac_section()
    elif section == "Parameters":
        render_params_section()
    elif section == "Sampling":
        render_sampling_section()
    elif section == "Runtime":
        render_runtime_section()
    elif section == "Preview & Export":
        render_yaml_preview()


if __name__ == "__main__":
    main()
