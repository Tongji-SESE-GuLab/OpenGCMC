"""Direct-LJ delayed acceptance. No interpolated fields or disk cache involved."""
import math
import numpy as np
import pytest
from poremc.fast import FastGCMC
from poremc.potentials import ClassicalPotential
from poremc.topology import Molecule
from test_native_longrange_physics import electrostatic_fixture, independent_guest_energy


def box_fixture():
    cell=np.diag([20.,21.,22.])
    mols=[Molecule('dipole',[2.3,2.5],[38.,42.],charge=[-.12,.12],
                   rigid_positions=[[0.,0.,0.],[0.,0.,1.2]]),
          Molecule('neutral',[2.8],[61.],charge=[0.],rigid_positions=[[0.,0.,0.]])]
    p=ClassicalPotential(mols,cell,8.5,host_positions=[[3.,4.,5.],[12.,11.,10.]],host_sigma=[3.4,2.9],
             host_epsilon=[61,74],host_charge=[.4,-.4],coulomb='ewald',alpha=.26,kmax=2,algorithm='cached')
    return mols,p


def independent_lj(m,sid,x,p):
    d=x-p.host_positions;d-=np.rint(d@np.linalg.inv(p.cell))@p.cell
    r=np.linalg.norm(d,axis=1)
    sigma=(m.sigma[sid]+p.host_sigma)/2; eps=np.sqrt(m.epsilon[sid]*p.host_epsilon)
    inside=r<6; v=(sigma[inside]/r[inside])**6
    local=np.sum(4*eps[inside]*(v*v-v))
    tail=16*np.pi/np.linalg.det(p.cell)*np.sum(eps*(sigma**12*(6**-9-p.cutoff**-9)/9-
                                                        sigma**6*(6**-3-p.cutoff**-3)/3))
    return local+tail


def test_binary_analytic_reference_and_all_moves(tmp_path):
    mols,p=box_fixture()
    with FastGCMC(mols,p,p.cell,600,[.0003,.00035],trials=3,seed=3119,sampling_mode='delayed-direct') as s:
        ref=s.acceleration_profile
        assert ref['sampling_mode']=='delayed-direct' and ref['reference_cutoff_A']==6 and 'host_grid' not in ref
        assert s.long_range_profile['host_grid_builds']==0
        analytic_errors=[];energy_errors=[]
        poses=[np.asarray([[6.7,4.4,5.],[6.7,4.4,6.2]]),np.asarray([[12.3,15.1,10.]])]
        for j,(m,x) in enumerate(zip(mols,poses)):
            expected=sum(independent_lj(m,i,pos,p) for i,pos in enumerate(x))
            analytic_errors.append(abs(s.trial_surrogate_molecule_energies(x,species=j)[0]-expected))
            assert analytic_errors[-1]<1e-10
            assert sum(s.trial_surrogate_site_energies(x[:i],x[i],species=j)[0] for i in range(len(x)))==pytest.approx(expected,abs=1e-10)
        for i,x in enumerate(poses):s.add_particle(i,x)
        # A neutral monoatomic probe has exactly full shifted guest-guest LJ
        # plus the independent short host potential. The excluded molecule is
        # correctly removed before evaluating reference and exact proposals.
        x=np.array([[6.7,9.,5.]])
        r=np.linalg.norm(poses[0]-x,axis=1);sg=(mols[1].sigma[0]+mols[0].sigma)/2;ep=np.sqrt(mols[1].epsilon[0]*mols[0].epsilon)
        v=(sg/r)**6;c=(sg/p.cutoff)**6
        pair=4*ep*(v*v-v-(c*c-c)) if p.shifted else 4*ep*(v*v-v)
        expected=independent_lj(mols[1],0,x[0],p)+sum(pair)
        assert s.trial_surrogate_molecule_energies(x,exclude=1,species=1)[0]==pytest.approx(expected,abs=1e-9)
        for _ in range(3):
            s.run(120,sample_every=120,record_energy=False)
            energy_errors.append(abs(s.total_energy()-p.total_energy(s.entries())))
            assert energy_errors[-1]<3e-8
        for name,record in s.counters.items():assert record['accepted']>0,name
        print('rigid_binary: max_analytic_reference_error_K=',max(analytic_errors),'max_target_energy_error_K=',max(energy_errors),
              'accepted_moves=',{k:v['accepted'] for k,v in s.counters.items()})
        ck=tmp_path/'state.json';s.save_checkpoint(ck)
        continued=s.run(100,sample_every=10,record_energy=True)
        with FastGCMC.from_checkpoint(ck,p) as resumed:
            repeat=resumed.run(100,sample_every=10,record_energy=True)
            assert repeat['counts']==continued['counts']
            np.testing.assert_allclose(repeat['energies_kelvin'],continued['energies_kelvin'],atol=1e-10,rtol=1e-13)


def test_flexible_regrowth_and_excluded_environment():
    m,p,x=electrostatic_fixture('flexible',skew=True,charge_scale=.4)
    with FastGCMC(m,p,p.cell,900,[.0002],trials=4,seed=461,sampling_mode='delayed-direct',
                  partial_regrowth=True,move_weights={'regrow':1}) as s:
        for t in ([7.,8.,9.],[16.,15.,14.]):s.add_particle(0,x+t)
        for ex in [None,0]:
            trial=x+[12.,13.,12.];bath=[v for j,v in enumerate(s.entries()) if j!=ex]
            ref=s.trial_surrogate_molecule_energies(trial,exclude=ex)[0]
            parts=[s.trial_surrogate_site_energies(trial[:i],trial[i],exclude=ex)[0] for i in range(len(x))]
            assert sum(parts)==pytest.approx(ref,abs=2e-9)
            expected=independent_guest_energy(p,bath+[(0,trial)])-independent_guest_energy(p,bath)
            assert s.trial_molecule_energies(trial,exclude=ex)[0]==pytest.approx(expected,abs=3e-8)
        s.run(300,sample_every=100,record_energy=False)
        assert s.counters['regrow']['accepted']>0 and s.long_range_profile['host_grid_builds']==0
        err=abs(s.total_energy()-independent_guest_energy(p,s.entries()));assert err<3e-8
        print('flexible_skew: accepted_regrowth=',s.counters['regrow']['accepted'],'independent_total_error_K=',err)


def test_host_coulomb_distribution():
    # The reference host omits all charges. The exact equilibrium coordinate
    # probability is nonuniform and can be integrated without MC or native probes.
    from scipy.special import erfc
    cell=np.diag([16.,16.,16.]);vol=np.linalg.det(cell)
    mol=Molecule('ion',[1.9],[70.],charge=[.2],rigid_positions=[[0,0,0]])
    h=np.asarray([[4.,8.,8.],[12.,8.,8.]])
    p=ClassicalPotential([mol],cell,7.5,host_positions=h,host_sigma=[2.4,2.4],host_epsilon=[76,76],
         host_charge=[.4,-.4],coulomb='dsf',alpha=.25,algorithm='cached')
    temp=650.
    def expected(n):
        coords=(np.indices((n,n,n)).reshape(3,-1).T+.5)*16./n
        u=np.zeros(len(coords));rc=p.cutoff;al=p.alpha;sc=(2.15/rc)**6
        for a,charge in zip(h,p.host_charge):
            delta=coords-a;delta-=np.rint(delta/16)*16;r=np.linalg.norm(delta,axis=1);i=r<rc;rr=r[i]
            s6=(2.15/rr)**6
            u[i]+=4*math.sqrt(70*76)*(s6*s6-s6-(sc*sc-sc) if p.shifted else s6*s6-s6)
            slope=erfc(al*rc)/rc**2+2*al/np.sqrt(np.pi)*np.exp(-(al*rc)**2)/rc
            u[i]+=167100.94689828736*.2*charge*(erfc(al*rr)/rr-erfc(al*rc)/rc+(rr-rc)*slope)
        w=np.exp(-(u-min(u))/temp)
        return sum(w[coords[:,0]>8])/sum(w)
    fine=expected(56);coarse=expected(40);assert abs(fine-coarse)<.003 and fine>.57
    with FastGCMC(mol,p,cell,temp,[1/vol],trials=3,seed=91839,sampling_mode='delayed-direct',
                  move_weights={'regrow':1}) as s:
        s.add_particle(0,[[8,8,8]]);s.run(400,sample_every=400,record_energy=False)
        blocks=[]
        for _ in range(32):
            vals=[]
            for k in range(100):
                s.run(5,sample_every=5,record_energy=False)
                vals.append(float(s.entries()[0][1][0,0]%16>8))
            blocks.append(np.mean(vals))
        se=np.std(blocks,ddof=1)/math.sqrt(len(blocks))
        assert abs(np.mean(blocks)-fine)<max(.028,5.5*se)+abs(fine-coarse)
        assert abs(np.mean(blocks)-.5)>4*se
        print('canonical: independent_high_x_fraction=',fine,'uncorrected_fraction=0.5',
              'observed=',float(np.mean(blocks)),'block_SE=',se,'quadrature_refinement_delta=',abs(fine-coarse))


@pytest.mark.parametrize('options',[dict(grid_root_bias=.3),dict(host_grid_cache='unopened'),dict(host_field_cache='unopened'),
                                          dict(reciprocal_method='pme'),dict(short_range_backend='cuda')])
def test_reject_grid_or_unsupported_backends(options):
    ms,p=box_fixture()
    with pytest.raises(ValueError,match='delayed-direct'):
        FastGCMC(ms,p,p.cell,300,[.001,.002],sampling_mode='delayed-direct',**options)


def test_grand_canonical_population_and_two_region_occupancy():
    # For sigma_guest=0 the guest-guest LJ is exactly zero but Lorentz
    # mixing makes host-guest sigma nonzero. The atomic gas in this external
    # field is an exactly soluble inhomogeneous Poisson point process.
    L,T,rc=25.,230.,10.;cell=np.eye(3)*L
    sites=np.array([[5.,6.,6.],[6.,17.,17.],[8.,7.,17.],[7.,17.,5.]])
    m=Molecule('soluble_gas',[0.],[400.],charge=[0.],rigid_positions=[[0,0,0]])
    p=ClassicalPotential([m],cell,rc,host_positions=sites,host_sigma=[11.]*4,host_epsilon=[400.]*4,
                         host_charge=[0.]*4,coulomb='none',shifted=True,algorithm='cached')
    def quad(n):
        x=(np.indices((n,n,n)).reshape(3,-1).T+.5)*L/n
        full=np.zeros(len(x));near=np.zeros(len(x));sc=(5.5/rc)**6
        for site in sites:
            d=x-site;d-=np.rint(d/L)*L;r=np.linalg.norm(d,axis=1);u=(5.5/r)**6
            full+=np.where(r<rc,1600*(u*u-u-(sc*sc-sc)),0)
            near+=np.where(r<6,1600*(u*u-u),0)
        weights=np.exp(-full/T);ref=np.exp(-near/T);A=x[:,0]<L/2
        return weights.mean()*L**3,weights[A].sum()/weights.sum(),ref[A].sum()/ref.sum()
    coarse=quad(40);Z,frac,unchecked=quad(64)
    assert abs(coarse[1]-frac)<.003 and abs(unchecked-frac)>.15
    lam=2.6; z=lam/Z; exact=np.array([math.exp(-lam)*lam**i/math.factorial(i) for i in range(4)])
    exact=np.r_[exact,1-exact.sum(),lam*frac,lam*(1-frac)]
    with FastGCMC(m,p,cell,T,[z],seed=70192,trials=4,sampling_mode='delayed-direct',
                  move_weights={'insert':.45,'delete':.45,'translate':.1}) as s:
        s.run(1000,sample_every=1000,record_energy=False)
        blocks=[]
        for _ in range(40):
            vals=[]
            for k in range(100):
                s.run(7,sample_every=7,record_energy=False)
                xyz=[x[0,0]%L for _,x in s.entries()]
                A=sum(v<L/2 for v in xyz);N=len(xyz)
                vals.append([*[float(min(N,4)==j) for j in range(5)],A,N-A])
            blocks.append(np.mean(vals,axis=0))
        mean=np.mean(blocks,axis=0);se=np.std(blocks,axis=0,ddof=1)/math.sqrt(len(blocks))
        assert np.all(np.abs(mean-exact)<.006+5.5*se)
        assert abs(mean[-2]/sum(mean[-2:])-frac)<.045
        print('Poisson P(N=0,1,2,3,4+), E[N_A], E[N_B]: expected=',exact.tolist(),'observed=',mean.tolist(),
              'block_SE=',se.tolist(),'target_A_fraction=',frac,'uncorrected_reference_A_fraction=',unchecked)
