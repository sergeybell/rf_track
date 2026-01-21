import RF_Track as rft
import numpy as np
import h5py 
import pytest
import matplotlib.pyplot as plt

ref_file="test_ibs.h5"
ref_data = {}

def test_ibs(make_ref = False):

    rft.rng_set("mt19937")
    rft.rng_set_seed(42)

    rft.cvar.number_of_threads = 8

    # GENERAL PARAMETERS
    # Bunch parameters
    mass = rft.electronmass
    Q_ind = -1 # Individual charge
    nParticles = int(1e4)
    charge = 200 * rft.pC
    En = 100 # Total energy [MeV]
    Pref = np.sqrt(En**2 - mass**2)

    # Twiss parameters
    Twiss = rft.Bunch6dT_twiss()
    Twiss.sigma_pz =  1 / Pref # Approx. 1 keV / Pref * 1e3 (permil, in MeV)
    Twiss.sigma_z = 8 * rft.ps # [mm]
    Twiss.beta_x = 20 # [m]
    Twiss.beta_y = 20 # [m]
    Twiss.alpha_x = 1 # Converging beam
    Twiss.alpha_y = 1
    Twiss.emitt_x = 0.2 # [mm.mrad], normalized emittances
    Twiss.emitt_y = 0.2 # [mm.mrad]

    B0 = rft.Bunch6dT(mass, charge, Q_ind, Pref, Twiss, nParticles)

    I0 = B0.get_info()
    E0 = I0.sigma_E

    # Algorithm parameters
    dt = 10 # Integration step, mm/c
    NT = 16 # Transversal mesh points
    NZ = 16 # Longitudinal mesh points
    Ncol = 200 # Maximum number of iter.
    IBS = rft.IntraBeamScattering(NT, NT, NZ, Ncol)

    V = rft.Volume()
    V.add_collective_effect (IBS)
    V.cfx_dt_mm = dt # IBS kicks
    V.odeint_algorithm = 'leapfrog' # pick your favorite algorithm, 'rk2', 'rkf45', 'leapfrog', 'analytic'
    V.set_s0(0.0) # m, initial point of the simulation
    V.set_s1(20.0) # m, final point of simulation

    B1 = V.track(B0)

    I = B1.get_info()
    E_after_ibs = I.sigma_E
    F_ibs = IBS.compute_force(B0, dt)[0]
    
    if make_ref:
        ref_data['E0'] = E0
        ref_data['E_after_ibs'] = E_after_ibs
        ref_data['F_ibs'] = F_ibs
        save_h5(ref_file, ref_data)

    else:
        ref=load_h5(ref_file)
        E0_ref=ref['E0']
        E_after_ibs_ref=ref['E_after_ibs']
        F_ibs_ref=ref['F_ibs']
        assert np.allclose(E0, E0_ref,rtol=0.0,atol=1e-6)
        assert np.allclose(E_after_ibs, E_after_ibs_ref,rtol=0.0,atol=1e-6)
        assert np.allclose(F_ibs, F_ibs_ref,rtol=0.0,atol=1e-6)
        
if __name__=='__main__':
    test_ibs(make_ref=True)
