"""Shared defaults for new fixed-framework CPU runs with a known total pressure."""
from .topology import Molecule


def is_low_pressure(reservoir):
    return 0 < float(reservoir.get('pressure_Pa', 0)) <= 100_000


def defaults(deck, species=None):
    """Return only missing settings. Call after resolving the pressure of each point."""
    s = deck.get('sampling', {})
    p = deck.get('potential', {})
    host = deck.get('host') or {}
    if (not ('cif' in host or len(host.get('positions_A', ())))
            or deck.get('surrogate') or deck.get('root_bias')
            or p.get('kind', 'classical') != 'classical' or p.get('backend', 'native') != 'native'
            or p.get('coulomb', 'none') not in ('none', 'ewald') or p.get('shifted') == 'force'
            or s.get('driver', 'cpp') != 'cpp' or s.get('sampling_mode', 'delayed') != 'delayed'
            or s.get('reciprocal_method', 'direct') != 'direct'
            or s.get('reciprocal_backend', 'cpu') != 'cpu' or s.get('short_range_backend', 'cpu') != 'cpu'
            or s.get('adapt') or s.get('partial_regrowth') or s.get('count_bias') is not None
            or s.get('host_residual_mlp') is not None or s.get('host_grid_adaptive') is not None
            or s.get('dense_kernel') is not None or s.get('cuda_library') is not None):
        return {}
    # A configured delayed grid or guide is an existing, possibly tuned protocol.
    pinned = s.get('sampling_mode') == 'delayed' and any(
        key in s for key in ('host_grid_mesh', 'host_grid_steep', 'rigid_proposal'))
    if any(m.get('internal_partition') is not None for m in deck['species']):
        return {}
    if species is None:
        species = [Molecule.from_dict({k: v for k, v in m.items()
                                      if k not in ('atomic_numbers', 'internal_partition')})
                   for m in deck['species']]
    if not species or any(not m.is_rigid or abs(sum(m.charge)) > 1e-10 for m in species):
        return {}
    options = dict(driver='cpp', sampling_mode='delayed', trials=10, grid_root_bias=.6)
    if p.get('algorithm') == 'direct':
        options['guest_update'] = 'incremental'
    if any(any(m.charge) for m in species):
        if p.get('coulomb') != 'ewald':
            return {}
        options.update(host_grid_mesh=64, host_grid_steep='linear', rigid_proposal='host-pose')
    if pinned:
        return {} if 'driver' in s else {'driver': 'cpp'}
    # Uncharged guests already use the native 32³ whole-molecule Boltzmann grid.
    return {key: value for key, value in options.items() if key not in s}
