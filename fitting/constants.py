import numpy as np
from astropy.cosmology import (
    LambdaCDM,
    FlatLambdaCDM,
    w0waCDM,
    Flatw0waCDM,
    wCDM,
    FlatwCDM,
)
from colossus.cosmology import cosmology as colossus_cosmology

# The profiles are in physical Mpc/h and h*Msun/pc^2. Colossus works in h units
# (Msun/h, kpc/h), so every density of the models comes from it and no factor
# of h is needed.
KPC3_PER_MPC3: float = 1e9
SIGMA_UNIT: float = 1e-12  # (Msun/h)/(Mpc/h)^2 -> h*Msun/pc^2

SQPI: float = np.sqrt(np.pi)


def get_cosmo(
    model="lcdm",
    h=1.0,
    Om0=0.25,
    Ode0=0.75,
    is_flat=True,
    w0=-1.0,
    wa=1.0,
    Ob0=0.0,
    Tcmb0=0.0,
    m_nu=0.0,
):
    """
    h (float) :: reduced hubble constant at z=0
    Om0 (float) :: matter density parameter at z=0
    Ode0 (float) :: dark energy density parameter at z=0
    m_nu (float | array(3)[float]) :: neutrino mass in eV. If scalar, all species have the same mass, otherwise the mass of each species.
    Ob0 (float) :: barion density parameter at z=0
    Tcmb0 (float) :: temperature of the CMB at z=0 in K
    is_flat (bool) :: flat cosmology
    w0 (float) :: dark energy parameter in the EOS (wCDM/w0waCDM)
    wa (float) :: dark energy parameter in the EOS (w0waCDM)
    """

    model = model.lower()  # to avoid problems if capitalized
    H0 = 100.0 * h

    if model == "lcdm":
        if is_flat:
            return FlatLambdaCDM(H0=H0, Om0=Om0, Tcmb0=Tcmb0, Ob0=Ob0, m_nu=m_nu)
        return LambdaCDM(H0=H0, Om0=Om0, Ode0=Ode0, Tcmb0=Tcmb0, Ob0=Ob0, m_nu=m_nu)

    if model == "wcdm":
        if is_flat:
            return FlatwCDM(H0=H0, Om0=Om0, w0=w0, Tcmb0=Tcmb0, Ob0=Ob0, m_nu=m_nu)
        return wCDM(H0=H0, Om0=Om0, Ode0=Ode0, w0=w0, Tcmb0=Tcmb0, Ob0=Ob0, m_nu=m_nu)

    if model == "w0wacdm":
        if is_flat:
            return Flatw0waCDM(
                H0=H0, Om0=Om0, w0=w0, wa=wa, Tcmb0=Tcmb0, Ob0=Ob0, m_nu=m_nu
            )
        return w0waCDM(
            H0=H0, Om0=Om0, Ode0=Ode0, w0=w0, wa=wa, Tcmb0=Tcmb0, Ob0=Ob0, m_nu=m_nu
        )

    raise ValueError(
        f'model must be one of ["lcdm", "wcmd", "w0wacdm"]. got {model!r}.'
    )


def set_colossus_cosmo(cosmo, sigma8, ns, name="fitting"):
    """Colossus cosmology equivalent to the astropy `cosmo`, set as the current one.
    The power spectrum needs `sigma8` and `ns`, and Ob0 > 0 (Eisenstein & Hu 98)."""
    if not cosmo.Ob0:
        raise ValueError(
            "[cosmology] Ob0 must be > 0: colossus can't compute the power spectrum "
            "(2-halo term, bias) without baryons."
        )
    return colossus_cosmology.fromAstropy(cosmo, sigma8=sigma8, ns=ns, cosmo_name=name)


def rho_crit(cosmo, z):
    """critical density at z in (Msun/h)/(Mpc/h)^3. `cosmo` is a colossus cosmology"""
    return cosmo.rho_c(z) * KPC3_PER_MPC3


def rho_matter(cosmo, z):
    """mean matter density at z in (Msun/h)/(Mpc/h)^3 (physical)"""
    return cosmo.rho_m(z) * KPC3_PER_MPC3
