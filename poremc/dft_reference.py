"""Select the electronic-structure reference for each adsorption state point."""

from __future__ import annotations

import numpy as np


_VASP_LEVELS = {
    'r2scan-d4': {'METAGGA': 'R2SCAN', 'IVDW': 13},
    'pbe-d3bj': {'GGA': 'PE', 'IVDW': 12},
    'rpbe-d3bj': {'GGA': 'RP', 'IVDW': 12},
}


def _level(name):
    if not isinstance(name, str) or name not in _VASP_LEVELS:
        available = ', '.join(_VASP_LEVELS)
        raise ValueError(f'dft_reference levels must be one of {available}')
    return name


def _mixture_levels(entries):
    if not isinstance(entries, list):
        raise ValueError('dft_reference.by_mixture must be a list of species/level objects')
    levels = {}
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {'species', 'level'}:
            raise ValueError('each reference mixture requires species and level')
        names = entry['species']
        if (not isinstance(names, list) or len(names) < 2
                or not all(isinstance(name, str) and name for name in names)
                or len(set(names)) != len(names)):
            raise ValueError('reference mixtures require two or more distinct species names')
        key = tuple(sorted(names))
        if key in levels:
            raise ValueError(f'duplicate reference mixture {key}')
        levels[key] = _level(entry['level'])
    return levels


def _reservoir_species(names, reservoir):
    # At the zero-pressure endpoint of a fixed-composition isotherm,
    # retain the recipe of its declared composition.
    for key in ('activities_A3_inverse', 'fugacities_Pa', 'mole_fractions'):
        if key in reservoir:
            break
    else:
        raise ValueError('dft_reference requires a species vector in each reservoir')
    values = np.asarray(reservoir[key], dtype=float)
    if values.shape != (len(names),) or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError(f'{key} requires one finite nonnegative value per species')
    return tuple(sorted(name for name, value in zip(names, values) if value > 0))


def plan_dft_references(policy, species, reservoirs):
    """Return one frozen DFT level per state point for downstream reference jobs."""
    if not isinstance(policy, dict) or set(policy) - {'default', 'by_species', 'by_mixture'}:
        raise ValueError('dft_reference accepts default, by_species and by_mixture')
    default = _level(policy.get('default', 'r2scan-d4'))
    pure = policy.get('by_species', {})
    if not isinstance(pure, dict) or not all(isinstance(name, str) and name for name in pure):
        raise ValueError('dft_reference.by_species maps species names to reference levels')
    pure = {name: _level(level) for name, level in pure.items()}
    mixed = _mixture_levels(policy.get('by_mixture', []))
    names = [spec['name'] for spec in species]
    references = []
    for point, reservoir in enumerate(reservoirs):
        active = _reservoir_species(names, reservoir)
        level, rule = default, 'default'
        if len(active) == 1 and active[0] in pure:
            level, rule = pure[active[0]], 'by_species'
        elif active in mixed:
            level, rule = mixed[active], 'by_mixture'
        references.append({
            'point': point, 'species': list(active), 'selected_by': rule,
            'level': level, 'vasp_incar': dict(_VASP_LEVELS[level]),
        })
    return references
