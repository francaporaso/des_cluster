import warnings
import numpy as np
from scipy.integrate import cumulative_simpson
from scipy.interpolate import CubicSpline
from scipy.special import ive
from colossus.cosmology import cosmology as colossus_cosmology
from colossus.halo import concentration, profile_nfw, profile_outer
from colossus.lss import bias as colossus_bias

from fitting.constants import SIGMA_UNIT, rho_crit, rho_matter

concentration_models = concentration.models

# ====================
# Auxiliary functions
# ====================

# Mass range of the tabulated c(M) and b(M). The limits of lgM200 must be inside.
LGM_TABLE = (9.0, 16.5)
# Radial range [Mpc/h] of the tabulated linear 2-halo term (colossus can't integrate it
# for R > max_r_integrate/10 = 10 Mpc/h)
R_LIN = (0.01, 9.0)


# Offsets between the assumed and the true centre. For each pdf, `kernel(r, R, s)` is the
# density of r, the distance from the true centre to a point at distance R from the
# assumed one, so that Sigma_miss(R) = int dr kernel(r; R) Sigma_1h(r). `span` is the
# multiple of `s_off` around R where r is integrated.


def rayleigh_kernel(r, R, s):
    """Rayleigh offsets (2D gaussian centre): r follows a Rice distribution of
    parameters (R, s). ive(0, x) = I0(x) exp(-x), for stability; it fails above x ~ 1e9,
    where the asymptotic series is exact to double precision."""
    x = r * R / s**2
    i0e = np.where(
        x < 1e6,
        ive(0, np.minimum(x, 1e6)),
        (1.0 + 1.0 / (8.0 * x) + 9.0 / (128.0 * x**2)) / np.sqrt(2.0 * np.pi * x),
    )
    return (r / s**2) * np.exp(-0.5 * ((r - R) / s) ** 2) * i0e


def gamma_kernel(r, R, s, nangle=48):
    """Offsets with pdf P(R_s) = R_s/s^2 exp(-R_s/s) (Johnston+07): the 2D density
    exp(-rho/s)/(2 pi s^2) is averaged over the angle between R and the offset."""
    phi = (np.arange(nangle) + 0.5) * np.pi / nangle
    rho = np.sqrt(R[..., None] ** 2 + r[..., None] ** 2 - 2.0 * R[..., None] * r[..., None] * np.cos(phi))
    return (r / s**2) * np.exp(-rho / s).mean(axis=-1)


MISS_PDFS = {
    "rayleigh": (rayleigh_kernel, 6.0),
    "gamma": (gamma_kernel, 15.0),
}


def _nfw_FG(x):
    """
    F(x) and G(x) = (1 - F)/(x^2 - 1) of the projected NFW profile, with
    F = arccosh(1/x)/sqrt(1-x^2) for x<1, arccos(1/x)/sqrt(x^2-1) for x>1 and 1 at x=1.
    """
    x = np.asarray(x, dtype=float)
    lo = x < 1.0
    xl = np.where(lo, x, 0.5)
    xh = np.where(lo, 2.0, x)
    near = np.abs(x - 1.0) < 1e-5

    with np.errstate(invalid="ignore", divide="ignore"):
        F = np.where(
            lo,
            np.arccosh(1.0 / xl) / np.sqrt(1.0 - xl**2),
            np.arccos(1.0 / xh) / np.sqrt(xh**2 - 1.0),
        )
        F = np.where(near, 1.0, F)
        G = np.where(near, 1.0 / 3.0, (1.0 - F) / (x**2 - 1.0))
    return F, G


# =============================
#  DENSITY MODELS FOR CLUSTERS
# =============================


class NFW:
    """
    Projected density contrast of a halo with NFW density profile.

    delta_sigma = pcc * ds_1h + (1 - pcc) * ds_miss + ds_2h

        ds_1h:   well centred halo. Analytic.
        ds_miss: miscentred halo, with the offsets R_s following `miss_pdf` of scale
                 `s_off` (Mpc/h). Computed in a single pass on a radial grid.
        ds_2h:   b * ds_lin(R), the linear bias times the contrast of the matter
                 correlation function. ds_lin doesn't depend on the halo, so it is
                 computed once (colossus) and the rest is a multiplication. The bias is
                 the Tinker+10 one of the mass, or the free parameter `b`.

    Radii in physical Mpc/h, masses in Msun/h, densities in h*Msun/pc^2, as in the
    lensing profiles.

    Parameters of `delta_sigma` (the order of `params['delta_sigma']`):
        lgM200 (log10 M200 [Msun/h]), c200 (only if `concentration` is 'free'), pcc,
        s_off [Mpc/h], b (only if `secondhalo` and `bias` is 'free').

    Args:
        cosmo: colossus cosmology (see `constants.set_colossus_cosmo`).
        redshift (float): mean redshift of the stack.
        mdef (str): '200c' or '200m'.
        concentration (str): 'free' or a colossus c(M, z) model: 'diemer19', 'duffy08'...
        miss_pdf (str): 'rayleigh' or 'gamma' (key of MISS_PDFS).
        secondhalo (bool): add the 2-halo term.
        bias (str): 'tinker10' (any colossus bias model) or 'free'.
    """

    # grids of the miscentering integrals
    N_GRID = 64  # radii where Sigma_miss is computed, apart from the ones asked for
    N_NODES = 32  # Gauss-Legendre nodes of each of the two panels of the integral over r
    R_GRID_MIN = 1e-3  # Mpc/h

    def __init__(
        self,
        cosmo,
        redshift,
        mdef="200c",
        concentration="diemer19",
        miss_pdf="rayleigh",
        secondhalo=True,
        bias="tinker10",
    ):
        if mdef not in ("200c", "200m"):
            raise ValueError(f"mdef must be '200c' or '200m', got {mdef!r}")
        if miss_pdf not in MISS_PDFS:
            raise ValueError(f"miss_pdf must be in {list(MISS_PDFS)}, got {miss_pdf!r}")
        if concentration != "free" and concentration not in concentration_models:
            raise ValueError(
                f"concentration must be 'free' or one of {sorted(concentration_models)}, "
                f"got {concentration!r}"
            )
        if bias != "free" and bias not in colossus_bias.models:
            raise ValueError(
                f"bias must be 'free' or one of {sorted(colossus_bias.models)}, got {bias!r}"
            )

        self.cosmo = cosmo
        self.redshift = float(redshift)
        self.mdef = mdef
        self.concentration = concentration
        self.miss_pdf = miss_pdf
        self.secondhalo = secondhalo
        self.bias = bias

        # `rho_ref` of the overdensity: critical (c) or mean matter (m)
        colossus_cosmology.setCurrent(cosmo)
        if mdef.endswith("c"):
            self.rho_ref = rho_crit(cosmo, self.redshift)
        else:
            self.rho_ref = rho_matter(cosmo, self.redshift)
        self.overdensity = float(mdef[:-1])

        names = ["lgM200"]
        if concentration == "free":
            names.append("c200")
        names += ["pcc", "s_off"]
        if secondhalo and bias == "free":
            names.append("b")
        self.params = {"delta_sigma": names}

        self._lgM = np.linspace(*LGM_TABLE, 120)
        self._c_table = None
        self._b_table = None
        self._lin = None
        nodes, weights = np.polynomial.legendre.leggauss(self.N_NODES)
        self._nodes, self._weights = 0.5 * (nodes + 1.0), 0.5 * weights

    # ---------------------------
    # tables: everything that doesn't depend on the parameters is done once
    # ---------------------------

    def prepare(self):
        """Builds the tables of c(M), b(M) and the linear 2-halo term. Called by the
        likelihood, so they exist before the workers of the pool are forked."""
        colossus_cosmology.setCurrent(self.cosmo)
        M = 10.0**self._lgM

        if self.concentration != "free" and self._c_table is None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                c = concentration.concentration(
                    M, self.mdef, z=self.redshift, model=self.concentration
                )
            self._c_table = self._check_table(c, f"c(M) of {self.concentration}")

        if self.secondhalo:
            if self.bias != "free" and self._b_table is None:
                b = colossus_bias.haloBias(
                    M, model=self.bias, z=self.redshift, mdef=self.mdef
                )
                self._b_table = self._check_table(b, f"b(M) of {self.bias}")
            if self._lin is None:
                self._build_lin()

    def _check_table(self, table, what):
        table = np.asarray(table, dtype=float)
        if not np.all(np.isfinite(table)) or np.any(table <= 0.0):
            raise ValueError(f"{what} is not finite and positive in lgM = {LGM_TABLE}")
        return table

    def _build_lin(self):
        """ds_lin(R): contrast of the 2-halo term for bias = 1. Doesn't depend on the mass
        nor the concentration: the outer term of colossus is rho_m * b * xi_mm."""
        R = np.geomspace(*R_LIN, 40)
        outer = profile_outer.OuterTermCorrelationFunction(z=self.redshift, bias=1.0)
        halo = profile_nfw.NFWProfile(
            M=1e13, mdef=self.mdef, z=self.redshift, c=5.0, outer_terms=[outer]
        )
        # Outer term integrated up to 100 Mpc/h (Luo et al. 2017, Niemic et al 2017)
        ds = halo.deltaSigmaOuter(
            R * 1e3,
            interpolate=False,
            interpolate_surface_density=False,
            accuracy=0.01,
            max_r_integrate=100e3,
        )
        ds = ds / 1e6  # Msun h/kpc^2 -> h Msun/pc^2
        if not np.all(ds > 0.0):
            raise ValueError("the linear 2-halo term is not positive")
        self._lin = CubicSpline(np.log(R), np.log(ds))

    def dsigma_lin(self, R):
        """2-halo contrast for bias = 1, h*Msun/pc^2"""
        if self._lin is None:
            self.prepare()
        R = np.asarray(R, dtype=float)
        if R.min() < R_LIN[0] or R.max() > R_LIN[1]:
            raise ValueError(
                f"R in [{R.min():.4g}, {R.max():.4g}] Mpc/h is outside the range "
                f"{R_LIN} of the 2-halo term"
            )
        return np.exp(self._lin(np.log(R)))

    def c_200(self, lgM200):
        """concentration of the relation, interpolated on the table"""
        if self._c_table is None:
            self.prepare()
        return np.interp(lgM200, self._lgM, self._c_table)

    def bias_200(self, lgM200):
        """Tinker+10 (or `bias` model) halo bias, interpolated on the table"""
        if self._b_table is None:
            self.prepare()
        return np.interp(lgM200, self._lgM, self._b_table)

    # ---------------------------
    # 1 halo
    # ---------------------------

    def R_200(self, lgM200):
        """R200 in Mpc/h"""
        M200 = 10.0**lgM200
        return (3.0 * M200 / (4.0 * np.pi * self.overdensity * self.rho_ref)) ** (1 / 3)

    def _scales(self, lgM200, c200):
        """scale radius [Mpc/h] and density rho_s [(Msun/h)/(Mpc/h)^3]"""
        deltac = (self.overdensity / 3.0) * c200**3 / (np.log1p(c200) - c200 / (1.0 + c200))
        return self.R_200(lgM200) / c200, deltac * self.rho_ref

    def _sigma_1h(self, R, rs, rhos):
        """projected density of the NFW, h*Msun/pc^2"""
        _, G = _nfw_FG(R / rs)
        return 2.0 * rs * rhos * G * SIGMA_UNIT

    def dsigma_1h(self, R, lgM200, c200):
        """projected density contrast of the well centred NFW, h*Msun/pc^2"""
        R = np.atleast_1d(np.asarray(R, dtype=float))
        rs, rhos = self._scales(lgM200, c200)
        x = R / rs
        F, G = _nfw_FG(x)
        return 2.0 * rs * rhos * SIGMA_UNIT * (2.0 * (F + np.log(x / 2.0)) / x**2 - G)

    # ---------------------------
    # miscentering
    # ---------------------------

    def _sigma_miss(self, R, rs, rhos, s_off):
        """
        Projected density of the NFW with the centre offset, averaged over the offsets:

            Sigma_miss(R) = int dr K(r; R) Sigma_1h(r)

        K is the density of the distance r to the true centre of a point at R from the
        assumed one (see MISS_PDFS), normalised on the quadrature nodes. The integral is
        done in r, where the integrand is smooth, not over the offsets, where it has a
        logarithmic singularity: two Gauss-Legendre panels, [R - span, R] and
        [R, R + span]. If the first one reaches the centre r = R u^2 softens r ln(r).
        """
        kernel, span = MISS_PDFS[self.miss_pdf]
        u, wu = self._nodes[None, :], self._weights[None, :]
        R = R[:, None]

        r_lo = np.maximum(R - span * s_off, 0.0)
        power = np.where(r_lo == 0.0, 2.0, 1.0)
        r_a = r_lo + (R - r_lo) * u**power
        w_a = (R - r_lo) * power * u ** (power - 1.0) * wu
        r_b = R + span * s_off * u
        w_b = span * s_off * wu

        r = np.concatenate([r_a, r_b], axis=1)
        w = np.concatenate([w_a, np.broadcast_to(w_b, r_b.shape)], axis=1)

        w = w * kernel(r, R, s_off)
        w /= w.sum(axis=1, keepdims=True)
        return (w * self._sigma_1h(r, rs, rhos)).sum(axis=1)

    def dsigma_miss(self, R, lgM200, c200, s_off):
        """
        Projected density contrast of the NFW with the centre offset by R_s, following
        the pdf `miss_pdf` of scale `s_off` [Mpc/h]:

            ds_miss(R) = 2/R^2 int_0^R R' Sigma_miss(R') dR' - Sigma_miss(R)

        Sigma_miss is computed on a grid that includes `R`; the mean enclosed is the
        cumulative integral of that grid.
        """
        R = np.atleast_1d(np.asarray(R, dtype=float))
        rs, rhos = self._scales(lgM200, c200)

        base = np.geomspace(self.R_GRID_MIN, R.max(), self.N_GRID)
        grid = np.unique(np.concatenate([base, R]))
        idx = np.searchsorted(grid, R)

        sigma_miss = self._sigma_miss(grid, rs, rhos, s_off)

        integrand = grid * sigma_miss
        # [0, grid[0]]: Sigma_miss is flat towards the centre
        cumulative = cumulative_simpson(integrand, x=grid, initial=0.0)
        cumulative += 0.5 * grid[0] * integrand[0]
        sigma_bar = 2.0 * cumulative / grid**2

        return (sigma_bar - sigma_miss)[idx]

    # ---------------------------
    # 2 halo
    # ---------------------------

    def dsigma_2h(self, R, lgM200, b=None):
        """projected density contrast of the 2-halo term, h*Msun/pc^2"""
        if b is None:
            b = self.bias_200(lgM200)
        return b * self.dsigma_lin(R)

    # ---------------------------
    # total
    # ---------------------------

    def _params(self, theta):
        """theta -> dict of the physical parameters, with c200 and b of the relations"""
        p = dict(zip(self.params["delta_sigma"], theta))
        if "c200" not in p:
            p["c200"] = float(self.c_200(p["lgM200"]))
        if self.secondhalo and "b" not in p:
            p["b"] = float(self.bias_200(p["lgM200"]))
        return p

    def components(self, R, *theta):
        """Terms of the profile (not weighted by pcc), as a dict"""
        R = np.atleast_1d(np.asarray(R, dtype=float))
        p = self._params(theta)

        out = {"1h": self.dsigma_1h(R, p["lgM200"], p["c200"])}
        if p["pcc"] < 1.0:
            out["miss"] = self.dsigma_miss(R, p["lgM200"], p["c200"], p["s_off"])
        if self.secondhalo:
            out["2h"] = self.dsigma_2h(R, p["lgM200"], p["b"])
        return out

    def delta_sigma(self, R, *theta):
        """
        Args:
            R (ndarray): projected radii, physical Mpc/h.
            *theta: parameters in the order of `params['delta_sigma']`.
        """
        p = self._params(theta)
        c = self.components(R, *theta)

        total = p["pcc"] * c["1h"]
        if "miss" in c:
            total = total + (1.0 - p["pcc"]) * c["miss"]
        if "2h" in c:
            total = total + c["2h"]
        return total


models_dict = {
    "NFW": NFW,
}

default_limits = {
    "NFW": {
        "lgM200": (10.0, 16.0),
        "c200": (1.0, 20.0),
        "pcc": (0.01, 1.0),
        "s_off": (0.001, 1.0),  # Mpc/h
        "b": (0.1, 20.0),
    },
}

default_guess = {
    "NFW": {
        "lgM200": 13.0,
        "c200": 5.0,
        "pcc": 0.8,
        "s_off": 0.1,
        "b": 1.5,
    },
}
