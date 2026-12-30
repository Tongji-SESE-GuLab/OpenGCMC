"""Command-line entry points. JSON quantities carry units in their field names."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import json
import math
import os
import multiprocessing
from pathlib import Path
import platform
import sys
import time
import numpy as np
from . import __version__
from .topology import Molecule,activity_from_fugacity_pa,independent_torsion_log_partition,independent_bond_angle_log_partition
from .engine import GCMC, ZeroPotential
from . import low_pressure
from .potentials import ClassicalPotential
from .io import read_cif, Framework, write_xyz
from .statistics import split_rhat
from .units import uptake_mmol_g


def clean_json(x):
    if isinstance(x,dict): return {str(k):clean_json(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [clean_json(v) for v in x]
    if isinstance(x,np.ndarray): return clean_json(x.tolist())
    if isinstance(x,(np.integer,)): return int(x)
    if isinstance(x,(float,np.floating)): return float(x) if math.isfinite(x) else None
    return x


def write_json(path,data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(clean_json(data),indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    temp.replace(path)


def construct_case(config,base_directory='.',*,checkpoint=None,mlp_target=None,mlp_directory=None,auto_sampling=True):
    config=copy.deepcopy(config); base=Path(base_directory)
    permitted={'schema','description','temperature_K','cell_A','species','host','potential','reservoir',
               'sampling','surrogate','root_bias','initial_particles','metadata'}
    unknown=set(config)-permitted
    if unknown: raise ValueError(f'unknown input fields: {sorted(unknown)}')
    if config.get('schema','poremc-v1')!='poremc-v1': raise ValueError('unsupported input schema')
    if isinstance(config.get('metadata'),dict) and config['metadata'].get('mlp') not in (None,False):
        raise ValueError('metadata.mlp requires the OpenGCMC scheduler')
    temperature=float(config['temperature_K']); species=[]; guest_numbers=[]
    for definition in config['species']:
        definition=copy.deepcopy(definition)
        if 'file' in definition:
            if len(definition)!=1: raise ValueError('species file cannot have inline overrides')
            definition=json.loads((base/definition['file']).read_text())
        normalization=definition.pop('internal_partition',None)
        numbers=definition.pop('atomic_numbers',None)
        m=Molecule.from_dict(definition)
        if normalization is not None:
            if normalization!='independent_bond_angle_torsions': raise ValueError('unknown internal partition method')
            # Analytic factorization is only valid if every internal nonbonded
            # pair is excluded and torsion degrees of freedom are independent.
            ex={tuple(sorted(x)) for x in m.exclusions}
            allpairs={(i,j) for i in range(m.n_atoms) for j in range(i+1,m.n_atoms)}
            if not m.is_rigid and ex!=allpairs:
                raise ValueError('factorized internal partition requires all intramolecular nonbonded pairs explicitly excluded')
            terminal=[max(t['indices']) for t in m.torsions]
            if len(terminal)!=len(set(terminal)):
                raise ValueError('multiple terms on one torsional coordinate need a combined partition integral')
            # Restrict automatic torsion factorization to the exact Z-matrix
            # coordinate being sampled; arbitrary quadruples can be coupled.
            for t in m.torsions:
                i=max(t['indices'])
                expected=[int(m.dihedral_refs[i]),int(m.angle_refs[i]),int(m.parents[i]),i]
                if t['indices']!=expected and t['indices']!=expected[::-1]:
                    raise ValueError('automatic torsion partition requires an independent Z-matrix dihedral')
            m.log_q_internal=independent_bond_angle_log_partition(m,temperature)+sum(independent_torsion_log_partition(t['k'],temperature) for t in m.torsions)
            m.q_internal_temperature=temperature
        species.append(m)
        if mlp_target is not None:
            from .atomistic_mlp import rigid_guest_numbers
            guest_numbers.append(rigid_guest_numbers(m,numbers))
    if len({m.name for m in species})!=len(species): raise ValueError('species names must be unique')
    pconfig=dict(config.get('potential',{'kind':'classical','cutoff_A':9.0}))
    kind=pconfig.pop('kind','classical'); cutoff=pconfig.pop('cutoff_A',9.0)
    allowed_potential={'backend','algorithm','coulomb','alpha','kmax','shifted','threads','allow_charge_background','scale14_lj','scale14_coulomb'}
    if set(pconfig)-allowed_potential: raise ValueError(f'unknown potential options: {sorted(set(pconfig)-allowed_potential)}')
    cell=np.asarray(config.get('cell_A',np.eye(3)*30),float)
    if cell.shape==(3,): cell=np.diag(cell)
    host=Framework(cell,np.empty((0,3)),np.empty(0),np.empty(0),np.empty(0),[])
    hconfig=config.get('host')
    host_numbers=None
    if hconfig:
        hconfig=dict(hconfig)
        host_numbers=hconfig.pop('atomic_numbers',None)
        if 'cif' in hconfig:
            ff=hconfig.get('force_field')
            if isinstance(ff,str): ff=json.loads((base/ff).read_text())
            if not isinstance(ff,dict): raise ValueError('CIF host needs an explicit force_field map')
            host=read_cif(base/hconfig['cif'],ff,hconfig.get('replicas',[1,1,1]),cutoff,
                          hconfig.get('charge_source','cif'))
            if 'cell_A' in config and not np.allclose(cell,host.cell): raise ValueError('explicit cell disagrees with CIF supercell')
            cell=host.cell
        else:
            allowed={'positions_A','sigma_A','epsilon_K','charge_e','mass_amu'}
            if set(hconfig)-allowed: raise ValueError('unknown inline host fields')
            positions=np.asarray(hconfig['positions_A'],float).reshape(-1,3); n=len(positions)
            def vector(key,default=0.): return np.broadcast_to(np.asarray(hconfig.get(key,default),float),(n,)).copy()
            mass = hconfig.get('mass_amu')
            if isinstance(mass, (list, tuple, np.ndarray)):
                masses = np.asarray(mass, dtype=float)
                if masses.shape != (n,) or not np.isfinite(masses).all() or np.any(masses <= 0):
                    raise ValueError('inline host mass_amu requires one positive mass per framework site')
                mass = float(masses.sum())
                if not math.isfinite(mass):
                    raise ValueError('inline framework total mass must be finite')
            host=Framework(cell,positions,vector('sigma_A'),vector('epsilon_K'),vector('charge_e'),['X']*n,mass)
    if kind=='zero':
        if len(host.positions): raise ValueError('zero potential cannot silently ignore a host')
        if any(m.torsions or np.any(m.bond_force_constants) or np.any(m.angle_force_constants) for m in species):
            raise ValueError('zero potential would ignore specified internal interactions; use classical epsilon=0 instead')
        exact=ZeroPotential()
    elif kind=='classical':
        exact=ClassicalPotential(species,cell,cutoff,host.positions,host.sigma,host.epsilon,host.charge,**pconfig)
    else: raise ValueError('CLI supports zero/classical; ML total energy callbacks are supplied through the Python API')
    reservoir=config['reservoir']
    keys=set(reservoir)
    if 'activities_A3_inverse' in reservoir:
        if keys!={'activities_A3_inverse'}: raise ValueError('activities cannot be mixed with pressure/fugacity input')
        activities=reservoir['activities_A3_inverse']
    else:
        if 'fugacities_Pa' in reservoir:
            if keys!={'fugacities_Pa'}: raise ValueError('fugacities cannot be mixed with pressure input')
            fugacity=np.asarray(reservoir['fugacities_Pa'],float)
        else:
            if keys-{'pressure_Pa','mole_fractions','fugacity_coefficients'}: raise ValueError('unknown reservoir fields')
            fractions=np.asarray(reservoir['mole_fractions'],float)
            if np.any(fractions<0) or fractions.sum()>1+1e-12: raise ValueError('mole fractions must be nonnegative and sum <=1')
            coefficients=np.asarray(reservoir.get('fugacity_coefficients',np.ones(len(species))),float)
            if np.any(coefficients<=0): raise ValueError('fugacity coefficients must be positive')
            fugacity=float(reservoir['pressure_Pa'])*fractions*coefficients
        if np.shape(fugacity)!=(len(species),): raise ValueError('one fugacity per species is required')
        activities=[activity_from_fugacity_pa(f,temperature,m) for f,m in zip(fugacity,species)]
    proposal=exact; surrogate_info=None
    if config.get('surrogate'):
        from .accelerators import GridHostSurrogate,LearnedHostSurrogate
        options=dict(config['surrogate']); skind=options.pop('kind')
        if skind=='grid': proposal=GridHostSurrogate(exact,**options)
        elif skind=='learned_fourier': proposal=LearnedHostSurrogate(exact,**options)
        else: raise ValueError('surrogate kind must be grid or learned_fourier')
        surrogate_info=proposal.metadata
    root_proposal=None
    if config.get('root_bias'):
        from .proposals import build_host_proposal
        options=dict(config['root_bias'])
        if options.pop('kind','host_alias')!='host_alias':raise ValueError('unknown root bias')
        if not isinstance(exact,ClassicalPotential):raise ValueError('host alias requires a classical target')
        if options.get('cache_dir') is not None:options['cache_dir']=str(base/options['cache_dir'])
        root_proposal=build_host_proposal(exact,species[0],temperature,**options)
    sample=dict(config.get('sampling',{}))
    if checkpoint is not None:
        if checkpoint.get('schema', '').startswith('poremc-fast-'):
            sample.setdefault('driver', 'cpp')
    elif auto_sampling and mlp_target is None and low_pressure.is_low_pressure(reservoir):
        sample.update(low_pressure.defaults(config, species))
    driver=sample.pop('driver','python')
    if driver not in ('python','cpp'): raise ValueError('sampling.driver must be python or cpp')
    target=exact if proposal is not exact else None
    if mlp_target is not None:
        if driver != 'python' or mlp_directory is None:
            raise ValueError('the atomistic MLP target requires a scheduled Python driver')
        from .atomistic_mlp import RigidMLPotential, atomic_numbers, load_evaluator
        if host_numbers is None:
            if len(host.positions):
                from ase.data import atomic_numbers as element_numbers
                if any(symbol not in element_numbers for symbol in host.element_symbols) or not host.element_symbols:
                    raise ValueError('MLP framework needs CIF type symbols or explicit host.atomic_numbers')
                host_numbers=[element_numbers[symbol] for symbol in host.element_symbols]
            else:
                host_numbers=[]
        host_numbers=atomic_numbers(host_numbers,len(host.positions),'host')
        predictor, supported=load_evaluator(mlp_target,mlp_directory)
        target=RigidMLPotential(species,guest_numbers,host,host_numbers,predictor,supported)
    run_args={k:sample.pop(k) for k in ('steps','burnin','sample_every','adapt','record_energy') if k in sample}
    run_args={'steps':10000,'burnin':1000,'sample_every':10,**run_args}
    allowed_sampling={'seed','trials','move_weights','species_probabilities','max_translation','max_rotation','max_particles'}
    bias_spec=sample.pop('count_bias',None)
    bias=None
    if bias_spec is not None:
        if driver!='python':
            raise ValueError('count_bias requires the Python GCMC driver')
        from .free_energy import HarmonicCountBias
        bias=HarmonicCountBias(**bias_spec)
        if len(bias.coefficients)!=len(species):
            raise ValueError('count bias requires one coefficient per species')
    if driver=='cpp':
        allowed_sampling|={'reciprocal_method','pme_mesh','reciprocal_backend','cuda_library',
                           'sampling_mode','host_grid_mesh','host_grid_cap','host_grid_cache',
                           'grid_root_bias','ewald_half_spectrum','ewald_k_cutoff','host_grid_steep',
                           'guest_update','pme_refresh','partial_regrowth','host_field_cache',
                           'short_range_backend','short_range_min_batch','rigid_proposal','host_residual_mlp','dense_kernel',
                           'host_grid_adaptive'}
        if sample.get('cuda_library') is not None:sample['cuda_library']=str((base/sample['cuda_library']).resolve())
        if sample.get('host_grid_cache') is not None:sample['host_grid_cache']=str((base/sample['host_grid_cache']).resolve())
        if sample.get('host_field_cache') is not None:sample['host_field_cache']=str((base/sample['host_field_cache']).resolve())
        model = sample.get('host_residual_mlp')
        if isinstance(model, dict) and 'file' in model:
            if set(model) != {'file'} or not isinstance(model['file'], str):
                raise ValueError('host_residual_mlp file requires only a path string')
            sample['host_residual_mlp'] = json.loads((base / model['file']).read_text())
    if set(sample)-allowed_sampling: raise ValueError(f'unknown sampling options: {sorted(set(sample)-allowed_sampling)}')
    if checkpoint is not None and driver=='cpp':
        from .fast import FastGCMC, _normalize_host_grid_adaptive
        frozen = checkpoint.get('acceleration_options', {})
        if any(d.get('sampling_mode') in ('dense', 'dense-ewald') for d in (sample, frozen)):
            for key in ('sampling_mode', 'dense_kernel', 'grid_root_bias'):
                if key in sample and sample[key] != frozen.get(key):
                    raise ValueError(f'restart {key} differs from the dense checkpoint')
        if ('host_grid_adaptive' in sample and _normalize_host_grid_adaptive(sample['host_grid_adaptive'])
                != checkpoint.get('acceleration_options', {}).get('host_grid_adaptive')):
            raise ValueError('restart host_grid_adaptive differs from the frozen checkpoint grid')
        if 'host_residual_mlp' in sample:
            from .host_mlp import normalize_host_mlp
            requested = sample['host_residual_mlp']
            if requested is not None:
                requested = normalize_host_mlp(requested, species)
            if requested != checkpoint.get('acceleration_options', {}).get('host_residual_mlp'):
                raise ValueError('restart host_residual_mlp differs from the frozen checkpoint model')
        simulation=FastGCMC.from_checkpoint(checkpoint,proposal)
    elif checkpoint is not None:
        simulation=GCMC.from_checkpoint(checkpoint,proposal,target)
    elif driver=='cpp':
        from .fast import FastGCMC
        simulation=FastGCMC(species,proposal,cell,temperature,activities,target_potential=exact if proposal is not exact else None,root_proposal=root_proposal,**sample)
    else:
        simulation=GCMC(species,proposal,cell,temperature,activities,
                        target_potential=target,
                        root_proposal=root_proposal,count_bias=bias,**sample)
    if checkpoint is None:
        for particle in config.get('initial_particles',[]): simulation.add_particle(particle['species'],particle['positions_A'])
    physics={'cell':cell.tolist(),'species':[m.to_dict() for m in species],
             'host':{k:v for k,v in host.to_dict().items() if k not in ('source','labels')},
             'potential':config.get('potential'),'temperature_K':temperature,'activities':list(activities),
             'surrogate':config.get('surrogate'),'root_bias':config.get('root_bias'),
             'count_bias':bias_spec,'execution_driver':driver}
    if mlp_target is not None:
        physics['mlp_target']={'model':mlp_target,'host_atomic_numbers':host_numbers.tolist(),
                               'guest_atomic_numbers':[z.tolist() for z in guest_numbers]}
    if driver=='cpp':
        method=sample.get('reciprocal_method','direct')
        mesh=tuple(map(int,np.broadcast_to(sample.get('pme_mesh',32),(3,)))) if method=='pme' else None
        physics['long_range']={'method':method,'mesh':mesh,'k_cutoff':float(sample.get('ewald_k_cutoff',0.))}
    from .cache import content_key
    fingerprint=content_key(physics,{})
    if checkpoint is not None and checkpoint.get('physics_id')!=fingerprint:
        if hasattr(simulation,'close'):simulation.close()
        raise ValueError('restart physics fingerprint differs from the input model and reservoir')
    return simulation,run_args,host,fingerprint,surrogate_info


def _resolved_sampling(sim, profile=None):
    """Report the sampler constructed from the deck or restored from a checkpoint."""
    if isinstance(sim, GCMC):
        return {'driver': 'python'}
    settings = dict(driver='cpp', sampling_mode=sim.sampling_mode, trials=sim.trials,
                    grid_root_bias=sim.grid_root_bias, rigid_proposal=sim.rigid_proposal)
    if sim.sampling_mode in ('delayed', 'reference-mh', 'dense-ewald'):
        settings.update(host_grid_mesh=sim.host_grid_mesh, host_grid_steep=sim.host_grid_steep)
    if sim.rigid_proposal == 'host-pose':
        if profile is None:
            profile = sim.acceleration_profile
        guided = profile.get('host_pose_guide', {}).get('guided_species', [])
        settings['guided_species'] = [sim.species[i].name for i in guided]
    return clean_json(settings)


def run_configuration(config,output_directory,base_directory='.',restart=None):
    started=time.perf_counter()
    checkpoint=json.loads(Path(restart).read_text()) if restart else None
    sim,run_args,host,fingerprint,surrogate=construct_case(config,base_directory,checkpoint=checkpoint)
    if restart:
        run_args['burnin']=0; run_args['adapt']=False
    result=sim.run(**run_args)
    sampling = _resolved_sampling(sim, result.get('acceleration'))
    result['metadata']={'poremc_version':__version__,'python':sys.version.split()[0],'platform':platform.platform(),
                        'driver':sampling['driver'],'sampling':sampling,
                        'temperature_K':sim.temperature,'volume_A3':float(np.linalg.det(sim.cell)),'activities_A3_inverse':sim.activities.tolist(),
                        'physics_id':fingerprint,'input_description':config.get('description'),
                        'surrogate':surrogate,'total_wall_seconds':time.perf_counter()-started,
                        'energy_unit':'U/kB in Kelvin','length_unit':'Angstrom','step_definition':'one attempted move'}
    if host.mass_amu:
        result['uptake_mmol_g']={m.name:uptake_mmol_g(result['species_statistics'][m.name]['mean'],host.mass_amu)
                                for m in sim.species if m.name in result['species_statistics']}
    out=Path(output_directory); out.mkdir(parents=True,exist_ok=True)
    write_json(out/'result.json',result); write_json(out/'input.json',config)
    checkpoint=sim.checkpoint(); checkpoint['physics_id']=fingerprint
    write_json(out/'checkpoint.json',checkpoint)
    write_xyz(out/'final.xyz',sim.entries(),sim.species)
    return result


def _batch_item(item):
    return run_configuration(item['config'],item['output'],item['base'])


def _rebase_tuned_deck(config, source_directory, output_directory):
    """Keep relative input and cache references valid for the saved deck."""
    frozen = copy.deepcopy(config)
    if source_directory == output_directory:
        return frozen

    def rebase(fields, key):
        value = fields.get(key)
        if isinstance(value, str) and not Path(value).is_absolute():
            source = (source_directory / value).resolve()
            try:
                fields[key] = os.path.relpath(source, output_directory)
            except ValueError:  # Different drives on Windows.
                fields[key] = str(source)

    for species in frozen['species']:
        rebase(species, 'file')
    for field in ('cif', 'force_field'):
        rebase(frozen.get('host') or {}, field)
    rebase(frozen.get('root_bias') or {}, 'cache_dir')
    sampling = frozen['sampling']
    for field in ('host_grid_cache', 'host_field_cache', 'cuda_library'):
        rebase(sampling, field)
    if isinstance(sampling.get('host_residual_mlp'), dict):
        rebase(sampling['host_residual_mlp'], 'file')
    return frozen


def main(argv=None):
    parser=argparse.ArgumentParser(description='OpenGCMC: locality-resolved GCMC for adsorption in porous materials')
    sub=parser.add_subparsers(dest='command',required=True)
    run=sub.add_parser('run'); run.add_argument('input'); run.add_argument('-o','--output',default='poremc-output'); run.add_argument('--restart')
    validate=sub.add_parser('validate'); validate.add_argument('input')
    batch=sub.add_parser('replicas'); batch.add_argument('input'); batch.add_argument('-o','--output',default='poremc-replicas'); batch.add_argument('-n','--replicas',type=int,default=4); batch.add_argument('--workers',type=int,default=2)
    inspect=sub.add_parser('capabilities')
    convert=sub.add_parser('import-raspa3'); convert.add_argument('input'); convert.add_argument('-o','--output',required=True); convert.add_argument('--steps',type=int,required=True); convert.add_argument('--burnin',type=int,default=1000)
    fit=sub.add_parser('fit-host-mlp', help='Fit a periodic MLP to the native host-grid residual')
    fit.add_argument('input')
    fit.add_argument('-o','--output',required=True,help='Output model JSON')
    fit.add_argument('--report',help='Optional training and holdout report JSON')
    fit.add_argument('--samples',type=int,default=2048,help='Training locations per molecular site')
    fit.add_argument('--validation',type=int,default=512,help='Holdout locations per molecular site')
    fit.add_argument('--width',type=int,default=24,help='Hidden units per molecular site')
    fit.add_argument('--seed',type=int,default=12345)
    fit.add_argument('--cap-k',type=float,default=1000.,help='Prediction cap per site in kelvin')
    fit.add_argument('--max-iter',type=int,default=80)
    tune = sub.add_parser('tune-host-grid', help='Choose and freeze a CPU reference grid from independent pilots')
    tune.add_argument('input')
    tune.add_argument('-o', '--output', required=True, help='Output deck with the selected grid')
    tune.add_argument('--report', help='Pilot report JSON (default: OUTPUT.tuning.json)')
    tune.add_argument('--candidates', help='JSON file containing candidate mesh and adaptive definitions')
    tune.add_argument('--seed', type=int, default=20261209, help='Pilot seed')
    tune.add_argument('--pilot-steps', type=int, default=20000)
    tune.add_argument('--pilot-burnin', type=int, default=2000)
    tune.add_argument('--pilot-stride', type=int, default=20)
    tune.add_argument('--replicas', type=int, default=4)
    tune.add_argument('--count-mcse', type=float, nargs='+', default=[.2])
    tune.add_argument('--field-ratio', type=float, default=1.05)
    tune.add_argument('--probe-points', type=int, default=1024)
    tune.add_argument('--run-output', help='After tuning, start the frozen production deck and write to this directory')
    warmup = sub.add_parser('calibrate-warmup', help='Freeze a burn-in length using independent CPU pilots')
    warmup.add_argument('input')
    warmup.add_argument('-o', '--output', required=True, help='Output deck with the selected burn-in')
    warmup.add_argument('--report', help='Pilot report JSON (default: OUTPUT.warmup.json)')
    warmup.add_argument('--preloads', help='JSON list of preloaded particle configurations')
    warmup.add_argument('--pilot-seed', type=int, default=20261209)
    warmup.add_argument('--block-steps', type=int, default=10000)
    warmup.add_argument('--max-blocks', type=int, default=8)
    warmup.add_argument('--pilot-stride', type=int, default=50)
    warmup.add_argument('--count-mcse', type=float, nargs='+', default=[.2],
                        help='One count MCSE target or one per species')
    warmup.add_argument('--joint-min-counts', type=int, nargs='+',
                        help='Minimum occupancy for each species in the joint event')
    warmup.add_argument('--joint-mcse', type=float, default=.025)
    warmup.add_argument('--workers', type=int, default=1)
    args=parser.parse_args(argv)
    try:
        if args.command=='capabilities':
            print(json.dumps({'version':__version__,'core':['rigid and tree flexible GCMC','bounded harmonic bond/angle plus torsion',
                'multicomponent CBMC','two-stage target correction','native cell-list LJ/DSF/Ewald',
                'native host-grid CBMC with exact residual correction',
                'dense single-site LJ exchange with dynamic cavities, Rust SIMD or CUDA',
                'dense-ewald molecular cavities with delayed direct CPU or CUDA Ewald',
                'optional adaptive and hybrid octree host reference grids on CPU',
                'Cartesian host-grid gradient and Laplacian',
                'independent CPU reference-grid tuning pilots',
                'independent CPU burn-in calibration for fixed production',
                'optional periodic host-residual MLP for CPU delayed acceptance',
                'CPU harmonic reciprocal contraction','direct Ewald and PME',
                'CIF explicit symmetry','exact checkpoint','CPU replica parallelism','native multicomponent sampler','incremental guest cells and deferred PME refresh'],
                'python_api':['NPT bulk','Gibbs bulk','replica exchange','TMMC controller','TorchScript total-energy adapter'],
                'thermodynamics':['chemical-potential response matrices','occupancy and charge free-energy landscapes',
                    'stoichiometric electrolyte GCMC','Gaussian constant-potential electrodes'],
                'entry_points':{'molecular':'opengcmc','mcp':'opengcmc-mcp'},
                'native_reciprocal_backends':['cpu','auto','cuda','cuda-tensor','cuda-resident','cuda-pme'],
                'gpu_status':'Dense CUDA device loops and independent replica batches for LJ and direct Ewald. General CUDA candidate batches support resident direct Ewald and optional FP64 tensor contraction.',
                'not_implemented':['ring-closure CBMC','flexible framework','CFCMC','molecular dynamics',
                    'arbitrary reactive topology changes','general bulk polarization/QEq',
                    'general RASPA/gRASPA input compatibility']} ,indent=2)); return 0
        if args.command=='import-raspa3':
            from .raspa_adapter import import_raspa3
            converted=import_raspa3(args.input,args.steps,args.burnin)
            write_json(args.output,converted); print(f'Converted supported rigid subset to {args.output}'); return 0
        path=Path(args.input).resolve(); config=json.loads(path.read_text())
        if args.command == 'calibrate-warmup':
            from .warmup import calibrate_warmup

            deck_path = Path(args.output).resolve()
            report_path = Path(args.report).resolve() if args.report else deck_path.with_suffix('.warmup.json')
            preload_path = Path(args.preloads).resolve() if args.preloads else None
            host = config.get('host') or {}
            model = (config.get('sampling') or {}).get('host_residual_mlp')
            references = [entry.get('file') for entry in config['species']]
            references.extend([host.get('cif'), host.get('force_field')])
            if isinstance(model, dict):
                references.append(model.get('file'))
            source_paths = {path, preload_path}
            source_paths.update((path.parent / value).resolve() for value in references if isinstance(value, str))
            writes = {deck_path, report_path,
                      deck_path.with_name(deck_path.name + '.tmp').resolve(),
                      report_path.with_name(report_path.name + '.tmp').resolve()}
            if len(writes) != 4 or source_paths.intersection(writes):
                raise ValueError('the inputs, output deck and warm-up report must use distinct paths')

            preloads = json.loads(preload_path.read_text()) if preload_path is not None else None
            frozen, report = calibrate_warmup(
                config, path.parent, preloads=preloads, pilot_seed=args.pilot_seed,
                block_steps=args.block_steps, max_blocks=args.max_blocks, sample_every=args.pilot_stride,
                count_mcse=args.count_mcse[0] if len(args.count_mcse) == 1 else args.count_mcse,
                joint_min_counts=args.joint_min_counts, joint_mcse=args.joint_mcse, workers=args.workers,
            )
            write_json(deck_path, _rebase_tuned_deck(frozen, path.parent, deck_path.parent))
            write_json(report_path, report)
            print(json.dumps(clean_json({'output': str(deck_path), 'report': str(report_path),
                                         'status': report['status'], 'selected_burnin': report['selected_burnin']}), indent=2))
            return 0
        if args.command == 'tune-host-grid':
            from .grid_tuning import tune_host_grid

            deck_path = Path(args.output).resolve()
            report_path = Path(args.report).resolve() if args.report else deck_path.with_suffix('.tuning.json')
            candidate_path = Path(args.candidates).resolve() if args.candidates else None
            if (path in (deck_path, report_path) or deck_path == report_path
                    or candidate_path in (deck_path, report_path)):
                raise ValueError('input, candidates, output deck and report must have distinct paths')
            run_directory = Path(args.run_output).resolve() if args.run_output else None
            if run_directory is not None:
                run_files = {run_directory / name for name in
                             ('input.json', 'result.json', 'checkpoint.json', 'final.xyz')}
                if run_files & {path, deck_path, report_path, candidate_path}:
                    raise ValueError('production output files must be distinct from the input, deck and report')
            candidates = json.loads(candidate_path.read_text()) if candidate_path else None
            frozen, report = tune_host_grid(
                config, path.parent, candidates=candidates, seed=args.seed,
                pilot_steps=args.pilot_steps, burnin=args.pilot_burnin,
                sample_every=args.pilot_stride, replicas=args.replicas,
                count_mcse=args.count_mcse[0] if len(args.count_mcse) == 1 else args.count_mcse,
                field_ratio=args.field_ratio, probe_points=args.probe_points,
            )
            saved = _rebase_tuned_deck(frozen, path.parent, deck_path.parent)
            write_json(deck_path, saved)
            write_json(report_path, report)
            if run_directory is not None:
                run_configuration(frozen, run_directory, path.parent)
                # The production archive should resolve its paths from its own directory.
                write_json(run_directory/'input.json', _rebase_tuned_deck(frozen,path.parent,run_directory))
            print(json.dumps(clean_json({'output': str(deck_path), 'report': str(report_path),
                                         'status': report['status'], 'selected': report['selected'],
                                         'production': args.run_output}), indent=2))
            return 0
        if args.command=='fit-host-mlp':
            from .host_mlp import fit_host_mlp
            model_path = Path(args.output).resolve()
            report_path = Path(args.report).resolve() if args.report else None
            if path in (model_path, report_path) or model_path == report_path:
                raise ValueError('input, model, and report must have distinct paths')
            sampling = config.get('sampling', {})
            if (sampling.get('driver') != 'cpp' or sampling.get('sampling_mode') != 'delayed'
                    or sampling.get('reciprocal_method', 'direct') != 'direct'
                    or sampling.get('reciprocal_backend', 'cpu') != 'cpu'
                    or sampling.get('short_range_backend', 'cpu') != 'cpu'):
                raise ValueError('fit-host-mlp requires a CPU C++ delayed sampling input')
            sampling.pop('host_residual_mlp', None)
            config.pop('initial_particles', None)
            with construct_case(config,path.parent)[0] as sim:
                model, report = fit_host_mlp(
                    sim, samples=args.samples, validation=args.validation, width=args.width,
                    seed=args.seed, cap_K=args.cap_k, max_iter=args.max_iter,
                )
            write_json(model_path,model)
            if report_path is not None:
                write_json(report_path,report)
            print(json.dumps(clean_json({'model': str(model_path), 'fit': report}), indent=2))
            return 0
        if args.command=='validate':
            sim,runargs,host,fp,sm=construct_case(config,path.parent)
            try:
                print(json.dumps({'valid':True,'species':[m.name for m in sim.species],
                                  'activities_A3_inverse':sim.activities.tolist(),
                                  'host_atoms':len(host.positions),'run':runargs,'physics_id':fp,
                                  'sampling':_resolved_sampling(sim)},indent=2))
            finally:
                if hasattr(sim, 'close'):
                    sim.close()
            return 0
        if args.command=='run':
            result=run_configuration(config,args.output,path.parent,args.restart)
            print(json.dumps(clean_json({'output':str(Path(args.output).resolve()),'statistics':result['species_statistics'],
                             'moves_per_second':result['attempted_moves_per_second'],'final_counts':result['final_counts']}),indent=2)); return 0
        if args.replicas<2 or args.workers<1: raise ValueError('need at least two replicas and one worker')
        seed=config.get('sampling',{}).get('seed',2026)
        seeds=np.random.SeedSequence(seed).spawn(args.replicas)
        jobs=[]
        for i,s in enumerate(seeds):
            c=copy.deepcopy(config); c.setdefault('sampling',{})['seed']=int(s.generate_state(1)[0])
            jobs.append({'config':c,'output':str(Path(args.output)/f'replica_{i:03d}'),'base':str(path.parent)})
        start=time.perf_counter()
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
            results=list(pool.map(_batch_item,jobs))
        names=list(results[0]['species_statistics'])
        rhats={name:split_rhat([np.array(r['counts'])[:,i] for r in results]) for i,name in enumerate(names)}
        summary={'replicas':args.replicas,'workers':args.workers,'wall_seconds':time.perf_counter()-start,
                 'classical_split_rhat':rhats,'replica_means':[{s:v['mean'] for s,v in r['species_statistics'].items()} for r in results]}
        write_json(Path(args.output)/'replica_summary.json',summary); print(json.dumps(clean_json(summary),indent=2)); return 0
    except (ValueError,KeyError,RuntimeError,FileNotFoundError,FloatingPointError) as exc:
        print(f'OpenGCMC: {exc}',file=sys.stderr); return 2

if __name__=='__main__': raise SystemExit(main())
