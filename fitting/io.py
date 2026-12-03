import numpy as np
from dataclasses import dataclass, field
from astropy.io import fits

# HDUs the fit needs, as written by lensing/cg_monopole.py and lensing/dsigma.py.
# HDU names are case-insensitive in astropy.
PROFILES_HDU = "profiles"
DSIGMA_T_COV_HDU = "cov_DSigma_t"
DSIGMA_X_COV_HDU = "cov_DSigma_x"


@dataclass
class DataProfile:
    redshift: float
    Njk: int
    R: np.ndarray
    DSigma_t: np.ndarray
    covDSt: np.ndarray
    DSigma_x: np.ndarray | None = None
    covDSx: np.ndarray | None = None
    header: dict = field(default_factory=dict)

    def get(self, observable):
        if observable == "delta_sigma":
            return self.DSigma_t, np.sqrt(np.diag(self.covDSt))
        raise KeyError(f"observable not recognized. got {observable!r}")


def read_dataprofile_fits(filename):
    """
    Reads the shear profile of a lensing stack: R, DSigma_t and its jackknife
    covariance, and the mean redshift and number of jackknife regions of the
    header. The HDUs are found by name, so the files of the compact groups and of
    the DES clusters are read the same way; anything else in the file (Sigma,
    quadrupole...) is ignored.
    """

    with fits.open(name=filename) as f:
        for name in (PROFILES_HDU, DSIGMA_T_COV_HDU):
            if name not in f:
                raise ValueError(f"{filename} has no HDU named {name!r}")

        hd = f[0].header
        dt = f[PROFILES_HDU].data
        for key in ("Z_MEAN", "NJK"):
            if key not in hd:
                raise ValueError(f"{filename} has no {key} in its header")
        for col in ("R", "DSigma_t"):
            if col not in f[PROFILES_HDU].columns.names:
                raise ValueError(f"{filename}: the profiles table has no column {col!r}")

        has_x = "DSigma_x" in f[PROFILES_HDU].columns.names and DSIGMA_X_COV_HDU in f

        data = DataProfile(
            R=np.array(dt["R"], dtype=float),
            redshift=float(hd["Z_MEAN"]),
            Njk=int(hd["NJK"]),
            DSigma_t=np.array(dt["DSigma_t"], dtype=float),
            covDSt=np.array(f[DSIGMA_T_COV_HDU].data, dtype=float),
            DSigma_x=np.array(dt["DSigma_x"], dtype=float) if has_x else None,
            covDSx=np.array(f[DSIGMA_X_COV_HDU].data, dtype=float) if has_x else None,
            header={k: hd[k] for k in hd if k not in ("COMMENT", "HISTORY", "")},
        )

    nbins = len(data.R)
    if data.covDSt.shape != (nbins, nbins):
        raise ValueError(
            f"{filename}: cov_DSigma_t has shape {data.covDSt.shape}, expected {(nbins, nbins)}"
        )
    return data
