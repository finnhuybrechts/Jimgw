"""
Transforms that need jester (EOS + TOV). Importing this module requires jesterTOV and hicosmo.

TODO: make the 2 MM (+CSE) and spectral decomposition transform classes 1 class.
"""

import jax.numpy as jnp
from beartype import beartype as typechecker
from jaxtyping import jaxtyped
from jesterTOV.eos.spectral.spectral_decomposition import SpectralDecomposition_EOS_model
from jesterTOV.eos.metamodel.metamodel_CSE import MetaModel_with_CSE_EOS_model
from jesterTOV.tov.gr import GRTOVSolver

from jimgw.core.single_event.cosmology import z_at_dL
from jimgw.core.single_event.transform_utils import Mc_q_to_m1_m2
from jimgw.core.transforms import NtoMTransform

import hicosmo
from hicosmo.models import LCDM


@jaxtyped(typechecker=typechecker)
class HubbleConstantEOSParametersToTidalDeformabilitiesTransform(NtoMTransform):
    """
    Transform the Hubble Constant H0 and the EOS parameters to the NS tidal deformabilities.
    
    First the Hubble Constant H0 and luminosity distance d_L are used to obtain redshift z.
    The redshift z is used to compute the source frame masses m_source_1, m_source_2 from
    the Chirp mass M_c and mass ratio q.
    Given the EOS (parameters) and source frame masses of the 2 NSs, the corresponding tidal
    deformabilities lambda_1 & lambda_2 can be computed.
    """

    def __repr__(self):
        return f"HubbleConstantEOSParametersToTidalDeformabilitiesTransform(name_mapping={self.name_mapping})"

    def __init__(self, Omega_m: float = 0.30966, Omega_b: float = 0.04897, Omega_k: float = 0.0, sigma8: float = 0.8102, n_s: float = 0.9665, ndat: int = 500, min_nsat: float = 0.75):
                
        # cosmology values from 	https://doi.org/10.1051/0004-6361/201833910 and https://docs.astropy.org/en/latest/api/astropy.cosmology.realizations.Planck18.html
        gamma_names = ["gamma_0", "gamma_1", "gamma_2", "gamma_3"]
        super().__init__((["H0"] + gamma_names, ["lambda_1", "lambda_2"]))

        # ENG reference values (Lindblom 2010); class attributes, so set once here
        # standard jester class attributes (p0, e0, xmax) are overwritten to satisfy the 
        # spectral decomposition parametrisation of ENG
        # might want to change this!!!! so that the attributes are not overwritten

        ##TODO: expand this class such that also MM EOS parametrisation etc can be used
        
        #G_cgs, c_cgs = 6.67430e-8, 2.99792458e10                                                         # commented out
        #SpectralDecomposition_EOS_model.p0_geom = 1.33e33 * G_cgs / c_cgs**4 * 1e4                       # commented out
        #SpectralDecomposition_EOS_model.e0_geom = 2.04e14 * G_cgs / c_cgs**2 * 1e4                       # commented out
        #SpectralDecomposition_EOS_model.xmax = 6.35                                                      # commented out
        eos = SpectralDecomposition_EOS_model(crust_name='DH')
        tov_solver = GRTOVSolver()

        def named_transform(x):
            #z = z_at_dL(x["H0"], x["d_L"], Om0)                                                          # commented out
            #c = 299792.458                                                                               # added 10/11 to test linear Hubble law
            #z = x["H0"] * x["d_L"] / c # linear Hubble law                                               # added 10/11 to test linear Hubble law
            cosmo = LCDM(H0=x["H0"], Omega_m=Omega_m, Omega_b=Omega_b, Omega_k=Omega_k, sigma8=sigma8, n_s=n_s)
            z = cosmo.dl_to_z(d_L=x["d_L"])
            m1, m2 = Mc_q_to_m1_m2(x["M_c"], x["q"])  # detector frame masses
            eos_data = eos.construct_eos({k: x[k] for k in gamma_names})
            
            # construct_family: Construct M-R-Λ curves by solving for multiple central pressures.
            # The central pressure grid spans from a minimum based on min_nsat to
            # the maximum pressure where the EOS remains causal (:math:`c_s^2 < 1`).
            # ndat: Number of points in central pressure grid (TOV eqs are solved for multiple central pressures)
            # min_nsat: Minimum central density (n_c) in units of saturation density (n_sat =0.16)
            # construct_family returns interpolated masses, radii and lambdas on a mass grid
            
            family = tov_solver.construct_family(eos_data, ndat=ndat, min_nsat=min_nsat)
            mtov = jnp.max(family.masses)
            
            mass_1_source = m1 / (1 + z)
            mass_2_source = m2 / (1 + z)
            
            # set lambda = jnp.nan when m_source > mtov
            # ALSO ADD left=jnp.nan (FOR m_source < m_min, WHICH IS DETERMINED BY min_nsat)?????????
            # BECAUSE NSs WITH SUCH A LOW MASS MIGHT BE UNPHYSICAL AS WELL? (BUT THIS IS DEPENDEND ON min_nsat!!!!)
            
            lambda_1 = jnp.interp(m1 / (1 + z), family.masses, family.lambdas, left=jnp.nan, right=jnp.nan)
            lambda_2 = jnp.interp(m2 / (1 + z), family.masses, family.lambdas, left=jnp.nan, right=jnp.nan)
            
            # Only positive Lambda values are physical
            lambda_1 = jnp.where(lambda_1 > 0, lambda_1, jnp.nan)
            lambda_2 = jnp.where(lambda_2 > 0, lambda_2, jnp.nan) 
            
            
            # other option (commented out below): set lambda = 0 when m > mtov for unbroken EOSs, to include black holes 
            # (more consistent with jester? see eg here: https://github.com/finnhuybrechts/jester/blob/main/jesterTOV/inference/likelihoods/gw.py#L130)
            
            #lambda_1 = jnp.interp(mass_1_source, family.masses, family.lambdas)
            #lambda_1 = jnp.where(lambda_1 > 0, jnp.where(mass_1_source > mtov, 0.0, lambda_1), jnp.nan)
            
            #lambda_2 = jnp.interp(mass_2_source, family.masses, family.lambdas)
            #lambda_2 = jnp.where(lambda_2 > 0, jnp.where(mass_2_source > mtov, 0.0, lambda_2), jnp.nan)
            
            return {"lambda_1": lambda_1, "lambda_2": lambda_2, "m1_source": mass_1_source, "m2_source": mass_2_source, "z": z, "m1":m1, "m2":m2, "m_min": jnp.min(family.masses), "mtov": mtov}

        self.transform_func = named_transform
        
        
@jaxtyped(typechecker=typechecker)
class HubbleConstantMMCSEEOSParametersToTidalDeformabilitiesTransform(NtoMTransform):
    """
    Transform the Hubble Constant H0 and the EOS parameters to the NS tidal deformabilities.
    
    First the Hubble Constant H0 and luminosity distance d_L are used to obtain redshift z.
    The redshift z is used to compute the source frame masses m_source_1, m_source_2 from
    the Chirp mass M_c and mass ratio q.
    Given the EOS (parameters) and source frame masses of the 2 NSs, the corresponding tidal
    deformabilities lambda_1 & lambda_2 can be computed.

    TODO: Add if statements for when there are some params fixed and don't make this hard-coded for 
    a certain amount of CSE grid points!
    Here: https://github.com/finnhuybrechts/Jimgw/blob/main/src/jimgw/core/single_event/transforms.py#L37 
    is an example of a transform that depends on whether a param is fixed.
    """

    def __repr__(self):
        return f"HubbleConstantMMCSEEOSParametersToTidalDeformabilitiesTransform(name_mapping={self.name_mapping})"

    def __init__(self, Omega_m: float = 0.30966, Omega_b: float = 0.04897, Omega_k: float = 0.0, sigma8: float = 0.8102, n_s: float = 0.9665, 
                    nsat: float = 0.16, nmax_nsat: float = 10.0, nb_CSE: int=4, ndat_metamodel: int = 120, ndat_CSE: int = 80,
                    ndat_TOV: int=100, min_nsat_TOV: float=0.75,
                    fixed_parameters: dict[str, float] | None = None):
        # values from 	https://doi.org/10.1051/0004-6361/201833910 and https://docs.astropy.org/en/latest/api/astropy.cosmology.realizations.Planck18.html
        fixed_parameters = {} if fixed_parameters is None else fixed_parameters
        MM_names = ["E_sat","K_sat","Q_sat", "Z_sat", "E_sym", "L_sym", "K_sym","Q_sym", "Z_sym", "nbreak"] 
        CSE_names = [f"n_CSE_{i}_u" for i in range(nb_CSE)] + [f"cs2_CSE_{i}" for i in range(nb_CSE+1)]
        all_EOS_names = MM_names + CSE_names

        # super().__init__() should only contain the params that are sampled over (the params that are çonsumed by the likelihood)
        # so not the fixed params
        sampled_EOS_names = [name for name in all_EOS_names if name not in fixed_parameters]
        super().__init__((["H0"] + sampled_EOS_names, ["lambda_1", "lambda_2"]))

        eos = MetaModel_with_CSE_EOS_model(crust_name='DH', nb_CSE=nb_CSE)
        tov_solver = GRTOVSolver()

        def named_transform(x):
            all_params_dict = {k: x[k] for k in sampled_EOS_names} | fixed_parameters  #fixed_params can include fixed params that are not EOS params
            #z = z_at_dL(x["H0"], x["d_L"], Om0)                                                          # commented out
            #c = 299792.458                                                                               # added 10/11 to test linear Hubble law
            #z = x["H0"] * x["d_L"] / c # linear Hubble law                                               # added 10/11 to test linear Hubble law
            cosmo = LCDM(H0=x["H0"], Omega_m=Omega_m, Omega_b=Omega_b, Omega_k=Omega_k, sigma8=sigma8, n_s=n_s)
            z = cosmo.dl_to_z(d_L=x["d_L"])
            m1, m2 = Mc_q_to_m1_m2(x["M_c"], x["q"])  # detector frame masses
            eos_data = eos.construct_eos({k: all_params_dict[k] for k in all_EOS_names})
            
            # construct_family: Construct M-R-Λ curves by solving for multiple central pressures.
            # The central pressure grid spans from a minimum based on min_nsat to
            # the maximum pressure where the EOS remains causal (:math:`c_s^2 < 1`).
            # ndat: Number of points in central pressure grid (TOV eqs are solved for multiple central pressures)
            # min_nsat: Minimum central density (n_c) in units of saturation density (n_sat =0.16)
            # construct_family returns interpolated masses, radii and lambdas on a mass grid
            
            family = tov_solver.construct_family(eos_data, ndat=ndat_TOV, min_nsat=min_nsat_TOV)
            mtov = jnp.max(family.masses)
            
            mass_1_source = m1 / (1 + z)
            mass_2_source = m2 / (1 + z)
            
            # set lambda = jnp.nan when m_source > mtov
            
            lambda_1 = jnp.interp(m1 / (1 + z), family.masses, family.lambdas, left=jnp.nan, right=jnp.nan)
            lambda_2 = jnp.interp(m2 / (1 + z), family.masses, family.lambdas, left=jnp.nan, right=jnp.nan)
            
            # Only positive Lambda values are physical
            lambda_1 = jnp.where(lambda_1 > 0, lambda_1, jnp.nan)
            lambda_2 = jnp.where(lambda_2 > 0, lambda_2, jnp.nan) 
            return {"lambda_1": lambda_1, "lambda_2": lambda_2}

        self.transform_func = named_transform
        
@jaxtyped(typechecker=typechecker)
class HubbleConstantSpectralRepamEOSParametersToTidalDeformabilitiesTransform(NtoMTransform):
    """
    Transform the Hubble Constant H0 and the EOS parameters to the NS tidal deformabilities.
    
    First the Hubble Constant H0 and luminosity distance d_L are used to obtain redshift z.
    The redshift z is used to compute the source frame masses m_source_1, m_source_2 from
    the Chirp mass M_c and mass ratio q.
    Given the EOS (parameters) and source frame masses of the 2 NSs, the corresponding tidal
    deformabilities lambda_1 & lambda_2 can be computed.

    This is an extra class again for the specral decomposition EOS parametrisation, WITH reparametrisation (so 
    sampler needs to sample in gamma_tilde params).
    TODO: Unify all these different EOS-->Lambda's classes for each different EOS with each other such that 
    they can all be put together in 1 class
    """

    def __repr__(self):
        return f"HubbleConstantSpectralReparamEOSParametersToTidalDeformabilitiesTransform(name_mapping={self.name_mapping})"

    def __init__(self, Omega_m: float = 0.30966, Omega_b: float = 0.04897, Omega_k: float = 0.0, sigma8: float = 0.8102, n_s: float = 0.9665, ndat: int = 100, min_nsat: float = 0.75):
        
        # cosmology values from 	https://doi.org/10.1051/0004-6361/201833910 and https://docs.astropy.org/en/latest/api/astropy.cosmology.realizations.Planck18.html
        gamma_tilde_names = ["gamma_0_tilde", "gamma_1_tilde", "gamma_2_tilde", "gamma_3_tilde"]
        super().__init__((["H0"] + gamma_tilde_names, ["lambda_1", "lambda_2"]))

        eos = SpectralDecomposition_EOS_model(crust_name='DH', reparametrized = True)
        tov_solver = GRTOVSolver()

        def named_transform(x):
            #z = z_at_dL(x["H0"], x["d_L"], Om0)                                                          # commented out
            #c = 299792.458                                                                               # added 10/11 to test linear Hubble law
            #z = x["H0"] * x["d_L"] / c # linear Hubble law                                               # added 10/11 to test linear Hubble law
            cosmo = LCDM(H0=x["H0"], Omega_m=Omega_m, Omega_b=Omega_b, Omega_k=Omega_k, sigma8=sigma8, n_s=n_s)
            z = cosmo.dl_to_z(d_L=x["d_L"])
            m1, m2 = Mc_q_to_m1_m2(x["M_c"], x["q"])  # detector frame masses
            eos_data = eos.construct_eos({k: x[k] for k in gamma_tilde_names})
            
            # construct_family: Construct M-R-Λ curves by solving for multiple central pressures.
            # The central pressure grid spans from a minimum based on min_nsat to
            # the maximum pressure where the EOS remains causal (:math:`c_s^2 < 1`).
            # ndat: Number of points in central pressure grid (TOV eqs are solved for multiple central pressures)
            # min_nsat: Minimum central density (n_c) in units of saturation density (n_sat =0.16)
            # construct_family returns interpolated masses, radii and lambdas on a mass grid
            
            family = tov_solver.construct_family(eos_data, ndat=ndat, min_nsat=min_nsat)
            mtov = jnp.max(family.masses)
            
            mass_1_source = m1 / (1 + z)
            mass_2_source = m2 / (1 + z)
            
            # set lambda = jnp.nan when m_source > mtov
            # ALSO ADD left=jnp.nan (FOR m_source < m_min, WHICH IS DETERMINED BY min_nsat)?????????
            # BECAUSE NSs WITH SUCH A LOW MASS MIGHT BE UNPHYSICAL AS WELL? (BUT THIS IS DEPENDEND ON min_nsat!!!!)
            
            lambda_1 = jnp.interp(m1 / (1 + z), family.masses, family.lambdas, left=jnp.nan, right=jnp.nan)
            lambda_2 = jnp.interp(m2 / (1 + z), family.masses, family.lambdas, left=jnp.nan, right=jnp.nan)
            
            # Only positive Lambda values are physical
            lambda_1 = jnp.where(lambda_1 > 0, lambda_1, jnp.nan)
            lambda_2 = jnp.where(lambda_2 > 0, lambda_2, jnp.nan) 
            
            return {"lambda_1": lambda_1, "lambda_2": lambda_2, "m1_source": mass_1_source, "m2_source": mass_2_source, "z": z, "m1":m1, "m2":m2}                                          #Maybe I should also add the gamma_i's as output so I can plot them???? --> Can be done with get_required_parameters in jesterTOV/eos/spectral/spectral_decomposition.py I think

        self.transform_func = named_transform