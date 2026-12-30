"""Real-device acceptance, periodic masks, independent energies and restart."""
import os
import json
from pathlib import Path

import numpy as np
import pytest

from poremc.fast import FastGCMC
from poremc.cli import construct_case
from poremc.potentials import ClassicalPotential
from poremc.statistics import chain_mean_interval
from poremc.topology import Molecule
from test_dense_ewald import model, full_energy
from test_dense_sampling import model as methane

pytestmark = pytest.mark.skipif(os.environ.get('POREMC_TEST_CUDA') != '1',
                                reason='set POREMC_TEST_CUDA=1 on a CUDA worker')


def charged(mol, base):
    return ClassicalPotential([mol], base.cell, base.cutoff, base.host_positions, base.host_sigma,
                              base.host_epsilon, base.host_charge, coulomb='ewald', alpha=.31,
                              kmax=3, algorithm='cached')


@pytest.mark.parametrize('kind', ['lj', 'co2', 'acetylene', 'multi', 'k3', 'large'])
def test_cuda_dense_energy_and_replay(kind):
    p = model()
    if kind == 'lj':
        _, p = methane(shifted=False)
    elif kind != 'multi':
        m = p.species[0]
        if kind == 'acetylene':
            m = Molecule('A',[3.8,3.8,0.,0.],[57.5,57.5,0.,0.],charge=[-.278,-.278,.278,.278],
                         rigid_positions=[[x,0.,0.] for x in [.6055,-.6055,1.6767,-1.6767]])
        if kind == 'large':
            m = Molecule('C',[3.]*6,[20.]*6,charge=[-.1,.1]*3,
                         rigid_positions=[[x,0.,0.] for x in np.linspace(-2,2,6)])
        p = charged(m,p)
    fused = kind not in ('multi','k3')
    opt = dict(dense_kernel='cuda', seed=1833, host_grid_mesh=16, trials=3 if kind=='k3' else 1,
               sampling_mode='dense' if kind=='lj' else 'dense-ewald',
               ewald_half_spectrum=kind!='acetylene')
    if kind!='lj':
        opt['move_weights']=dict(insert=.31,delete=.32,translate=.14,rotate=.12,regrow=.11)
    with FastGCMC(p.species,p,p.cell,300.,[.0012]*len(p.species),**opt) as sim:
        if kind=='lj':
            sim.add_particle(0,[[26.1,1.,1.]])
        else:
            sim.add_particle(0,p.species[0].rigid_positions+[17.98,4.1,6.])
        for count in (1, 113, 1201, 15072 if fused else 1200):
            a=sim.run(count,sample_every=1)
            if kind=='lj':
                with FastGCMC(p.species,p,p.cell,300.,[.0012]) as audit:
                    for i,x in sim.entries(): audit.add_particle(i,x)
                    energy=audit.total_energy()
            else:
                energy=full_energy(p,sim.entries())
            assert a['energies_kelvin'][-1]==pytest.approx(energy,abs=1e-7)
            assert sim.total_energy()==pytest.approx(energy,abs=1e-7)
        if fused:
            stats=a['short_range']['dense_run']
            assert stats['stream_syncs']==2 and stats['attempts']==count
            assert stats['cached_pair_reads']>0 and stats['rebases']==1
            assert a['rng']=='Philox4x32-10'
            if kind!='lj':
                assert stats['reciprocal_trials']>0 and a['long_range']['backend']=='cuda-dense'
        else:
            assert a['short_range']['guest_batches']>0 and a['long_range']['resident_trials']>0
            assert a['acceleration']['cavity']['kernel']=='cuda-cbmc'
        snap=sim.checkpoint()
        with FastGCMC.from_checkpoint(snap,p) as other:
            a,b=[x.run(885,burnin=41,sample_every=3) for x in (sim,other)]
            for key in ('counts','energies_kelvin','acceptance'):
                assert a[key]==b[key]
            ca,cb=sim.checkpoint(),other.checkpoint()
            for key in ('particles','rng_state','acceleration_counters','long_range_state'):
                assert ca[key]==cb[key]
        if fused:
            snap['step_count']+=1
            with pytest.raises(RuntimeError,match='Philox'):
                FastGCMC.from_checkpoint(snap,p)


def test_cuda_replay_across_arbitrary_chunks_and_activity_change():
    p=model()
    p=charged(p.species[0],p)
    def sim():
        return FastGCMC(p.species,p,p.cell,302.,[.002],sampling_mode='dense-ewald',dense_kernel='cuda',
                        ewald_k_cutoff=1.4,seed=1011,host_grid_mesh=16)
    with sim() as a,sim() as b:
        whole=a.run(17391,sample_every=1)
        out=[b.run(n,sample_every=1) for n in (305,4096,12990)]
        for key in ('counts','energies_kelvin'):
            assert whole[key]==sum([x[key] for x in out],[])
        for x in (a,b):x.set_activities([.0005])
        assert a.run(304,sample_every=1,record_energy=False)['counts']==b.run(304,sample_every=1)['counts']
        assert a.checkpoint()['particles']==b.checkpoint()['particles']


def test_cuda_reverse_density_and_number_fluctuations():
    m=Molecule('ideal',[3.,3.],[0.,0.],rigid_positions=[[0.,0.,0.],[1.,0.,0.]])
    p=ClassicalPotential([m],np.eye(3)*16.,7.,coulomb='ewald',kmax=1)
    mean=12.
    x=[]
    for seed in (117,182,313,490):
        with FastGCMC(m,p,p.cell,300.,[mean/4096],sampling_mode='dense-ewald',dense_kernel='cuda',
                      seed=seed,host_grid_mesh=8,grid_root_bias=.83,
                      move_weights=dict(insert=.4,delete=.35,regrow=.25)) as sim:
            a=sim.run(80000,burnin=4000,sample_every=10,record_energy=False)
            assert a['short_range']['dense_run']['stream_syncs']==3
            x.append(np.ravel(a['counts']))
    x=np.asarray(x,float)
    for v in (x,(x-mean)**2):
        st=chain_mean_interval(v)
        assert st['rank_split_rhat']<1.01
        assert abs(st['mean']-mean)<4*st['mcse']


def test_cuda_capacity_exception_leaves_host_at_last_checkpoint():
    m=Molecule('ideal',[3.],[0.])
    p=ClassicalPotential([m],np.eye(3)*16.,7.)
    with FastGCMC(m,p,p.cell,301.,[1.],max_particles=1,sampling_mode='dense',dense_kernel='cuda') as sim:
        sim.add_particle(0,[[1.,2.,3.]])
        before=sim.checkpoint()
        with pytest.raises(RuntimeError,match='max_particles'):
            sim.run(40)
        assert sim.checkpoint()==before


def test_actual_high_loading_against_all_fourier_modes():
    path=Path(__file__).resolve().parents[1]/'examples/dense/IRMOF-1_CO2_Ewald.json'
    d=json.loads(path.read_text())
    d['sampling'].update(dense_kernel='cuda',seed=73103)
    with construct_case(d)[0] as sim:
        for n in (100000, 997, 17171):
            data=sim.run(n,sample_every=1)
            assert sim.counts[0]>110
            energy=full_energy(sim.potential,sim.entries())
            assert data['energies_kelvin'][-1]==pytest.approx(energy,abs=2.e-7)
            assert sim.total_energy()==pytest.approx(energy,abs=2.e-7)
            assert data['long_range']['modes']==1687


def test_cuda_cache_boundary_large_population():
    # A deletion from the cached prefix can move a previously uncached
    # particle into it. Use nonzero pair forces on both sides of slot 512.
    cell=np.diag([40.]*3)
    m=Molecule('dipole',[1.1,1.1],[9.,9.],charge=[-.02,.02],
               rigid_positions=[[0.,0.,0.],[.7,0.,0.]])
    p=ClassicalPotential([m],cell,6.,coulomb='ewald',kmax=1,algorithm='cached')
    with FastGCMC(m,p,cell,300.,[.009],sampling_mode='dense-ewald',dense_kernel='cuda',
                  seed=312,host_grid_mesh=8) as sim:
        for pos in np.indices((9,8,8)).reshape(3,-1).T:
            sim.add_particle(0,4.*pos+m.rigid_positions)
        for length in (1021,4000):
            a=sim.run(length,sample_every=1)
            assert sim.counts[0]>512
            with FastGCMC(m,p,cell,300.,[.009],guest_update='incremental') as audit:
                for sid,xyz in sim.entries():audit.add_particle(sid,xyz)
                assert a['energies_kelvin'][-1]==pytest.approx(audit.total_energy(),abs=2.e-7)


@pytest.mark.parametrize("lj",[False,True])
def test_replica_batch_matches_individual_chains_and_disk_restart(lj):
    from contextlib import ExitStack
    base=model()
    p=methane(shifted=False)[1] if lj else charged(base.species[0],base)
    with ExitStack() as stack:
        def make(seed):
            return stack.enter_context(FastGCMC(p.species,p,p.cell,302.,[.001+seed*.0001],
                dense_kernel='cuda',seed=seed,host_grid_mesh=16,max_particles=512,
                sampling_mode='dense' if lj else 'dense-ewald'))
        sims=[make(i) for i in range(1,5)]
        with pytest.raises(ValueError,match='distinct'):
            FastGCMC.run_replicas([sims[0]]*2,10)
        for i,sim in enumerate(sims):
            if i:sim.run(i*13)
        for k,n in enumerate((5011,7133,1871)):
            # Alternate the owner of the descriptor table and force a state
            # invalidation for just one chain between the last two batches.
            sims.reverse()
            if k==2:
                old=sims[0]
                pose=np.zeros((1,3)) if lj else p.species[0].rigid_positions
                old.add_particle(0,pose+[13.1,8.7,4.])
            snaps=[json.loads(json.dumps(x.checkpoint())) for x in sims]
            options=dict(steps=n,burnin=37 if k==0 else 0,sample_every=3,record_energy=k!=1)
            rows=FastGCMC.run_replicas(sims,**options)
            for i,(a,sim,snap) in enumerate(zip(rows,sims,snaps)):
                stats=a['short_range']['dense_run']
                assert stats['replicas_per_launch']==4
                assert stats['reused_state']==(k>0 and not (k==2 and i==0))
                with FastGCMC.from_checkpoint(snap,p) as independent:
                    b=independent.run(**options)
                    for key in ('counts','energies_kelvin','acceptance','sample_steps'):
                        assert a[key]==b[key]
                    assert sim.checkpoint()==independent.checkpoint()


def test_replica_error_rolls_back_all_chains():
    m=Molecule('ideal',[3.],[0.])
    p=ClassicalPotential([m],np.eye(3)*16.,7.)
    def sim(seed,capacity):
        return FastGCMC(m,p,p.cell,301.,[.004],seed=seed,max_particles=capacity,
                        sampling_mode='dense',dense_kernel='cuda')
    with sim(31,100) as a,sim(37,1) as b:
        b.add_particle(0,[[1.,2.,3.]])
        before=[s.checkpoint() for s in (a,b)]
        with pytest.raises(RuntimeError,match='max_particles'):
            FastGCMC.run_replicas([a,b],400)
        assert before==[s.checkpoint() for s in (a,b)]
        with sim(31,100) as replay:
            assert a.run(300)['counts']==replay.run(300)['counts']
