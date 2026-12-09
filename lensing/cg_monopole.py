from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from astropy.cosmology import FlatLambdaCDM
from astropy.constants import G, c, M_sun, pc
from astropy.table import Table
from astropy.io import fits
import healpy as hp
import matplotlib.pyplot as plt
from multiprocessing import get_context
from time import time, asctime
from tqdm import tqdm

from lensing.funcs import eq2p2, cov_matrix, get_jackknife_kmeans, bin_centres
from lensing.cg_config import CGConfig
from lensing.io import read_lens_table

# Monopole lensing profiles of compact groups using a simulated source catalog
# (true shear, positions and redshift per source).
# Distances are handled in Mpc/h and densities in h*Msun/pc^2, so the code is
# valid for any value of h in the cosmology.

# === Fixed globals
cfg: None | CGConfig = None
COSMO = None
SC_CONSTANT: float = (
    (c.value**2.0 / (4.0 * np.pi * G.value)) * (pc.value / M_sun.value) * 1e-6
)  # Msun/pc^2 * Mpc
SOURCE = None
# pixel (at cfg.NSIDE) -> (start, end) of its rows: rows of SOURCE if the file is sorted
# by pixel, else positions in ORDER (the rows of SOURCE sorted by pixel)
PIX_TO_IDX: dict = {}
ORDER = None
binspace = None


def sigma_crit(z_l, z_s):
    """
    Sigma_crit in h*Msun/pc^2.
    Astropy distances are physical Mpc, so the physical Sigma_crit is divided by h.
    """
    d_l = COSMO.angular_diameter_distance(z_l).value
    d_s = COSMO.angular_diameter_distance(z_s).value
    d_ls = COSMO.angular_diameter_distance(z_l, z_s).value
    return SC_CONSTANT * (d_s / (d_ls * d_l)) / COSMO.h


def deg_per_mpch(z0):
    """angular size (deg) of 1 Mpc/h proper at redshift z0"""
    return COSMO.arcsec_per_kpc_proper(z0).to("deg/Mpc").value / COSMO.h


def footprint_mask(ra, dec, z, padding=1.0):
    """
    Returns a boolean mask (True = keep) for an array of lens positions.
    A lens is rejected if any healpix pixel within its search disc
    (ROUT * padding in angular size) is missing from the source footprint.
    """
    keep = np.ones(len(ra), dtype=bool)
    occupied = set(PIX_TO_IDX.keys())

    for i, (ra0, dec0, z0) in enumerate(zip(ra, dec, z)):
        search_rad = np.deg2rad(deg_per_mpch(z0) * cfg.ROUT * padding)
        pix_in_disc = hp.query_disc(
            cfg.NSIDE,
            vec=hp.ang2vec(ra0, dec0, lonlat=True),
            radius=search_rad,
            nest=cfg.NEST,
        )
        if not occupied.issuperset(pix_in_disc):
            keep[i] = False

    n_cut = (~keep).sum()
    if n_cut:
        print(
            f">> Footprint cut: removed {n_cut}/{len(ra)} edge lenses "
            f"(ROUT={cfg.ROUT} Mpc/h, padding={padding}x)",
            flush=True,
        )
    return keep


def read_lenses(zmin, zmax):
    l = read_lens_table(cfg.lensname, cfg.lens_format)
    ra, dec, z = (cfg.lcols[k] for k in ("ra", "dec", "z"))

    missing = [col for col in (ra, dec, z, *cfg.CUTS) if col not in l.colnames]
    if missing:
        raise ValueError(
            f"[lenses.columns] / [lenses.cuts] names not in the lens file: {missing}"
        )

    mask = (l[z] > zmin) & (l[z] <= zmax)
    for col, (lo, hi) in cfg.CUTS.items():
        mask &= (l[col] >= lo) & (l[col] < hi)
    l = l[mask]

    footprint = footprint_mask(l[ra], l[dec], l[z], padding=cfg.PADDING)
    return l[footprint]


def read_source(filename):
    return Table.read(filename, format="fits", memmap=True)


def build_pix_index():
    """
    Fills PIX_TO_IDX (and ORDER if the file is not sorted by pixel) from the pixel
    column of the sources, at cfg.NSIDE. A NESTED column of higher nside is degraded
    to its parent pixels (pix >> 2*dorder), which keeps the sorting of the file.
    The index is read from / saved to cfg.pix2idx.
    """
    global PIX_TO_IDX, ORDER

    meta = np.array([cfg.NSIDE, cfg.NSIDE_COL, int(cfg.NEST), len(SOURCE)])

    if cfg.pix2idx and Path(cfg.pix2idx).exists():
        data = np.load(cfg.pix2idx)
        if not np.array_equal(data["meta"], meta):
            raise ValueError(
                f"The pixel index {cfg.pix2idx} was built for (nside, nside_col, nest, nrows) = "
                f"{tuple(data['meta'].tolist())}, but the config and source file give {tuple(meta.tolist())}. "
                "Delete it or set another [sources] pix2idx."
            )
        upix, starts, ends = data["upix"], data["starts"], data["ends"]
        ORDER = data["order"] if "order" in data else None
        print(f">> Pixel index read from {cfg.pix2idx}", flush=True)
    else:
        print(">> Building the pixel index...", flush=True)
        pix = np.asarray(SOURCE[cfg.scols["pix"]], dtype=np.int64)
        if cfg.NSIDE < cfg.NSIDE_COL:
            dorder = hp.nside2order(cfg.NSIDE_COL) - hp.nside2order(cfg.NSIDE)
            pix = pix >> (2 * dorder)

        if np.all(pix[1:] >= pix[:-1]):
            ORDER = None
        else:
            print(
                " WARNING: the source file is not sorted by pixel: reading the sources "
                "will be slower. Sort it by the pixel column to avoid this.",
                flush=True,
            )
            ORDER = np.argsort(pix, kind="stable")
            pix = pix[ORDER]

        starts = np.concatenate([[0], np.flatnonzero(pix[1:] != pix[:-1]) + 1])
        ends = np.append(starts[1:], len(pix))
        upix = pix[starts]

        if cfg.pix2idx:
            extra = {} if ORDER is None else {"order": ORDER}
            np.savez(
                cfg.pix2idx, meta=meta, upix=upix, starts=starts, ends=ends, **extra
            )
            print(f">> Pixel index saved in {cfg.pix2idx}", flush=True)

    PIX_TO_IDX = dict(zip(upix.tolist(), zip(starts.tolist(), ends.tolist())))
    print(
        f">> {len(PIX_TO_IDX)} pixels with sources at nside {cfg.NSIDE} "
        f"({'sorted' if ORDER is None else 'unsorted'} file)",
        flush=True,
    )


def init_globals():
    global COSMO, binspace
    global SOURCE

    COSMO = FlatLambdaCDM(H0=100.0 * cfg.h, Om0=cfg.Om0)
    binspace = np.geomspace if cfg.BINNING == "log" else np.linspace

    SOURCE = read_source(cfg.sourcename)
    needed = [
        cfg.scols[k] for k in ("ra", "dec", "redshift", "pix", "gamma1", "gamma2")
    ]
    if cfg.ADDNOISE:
        needed += [cfg.scols["eps1"], cfg.scols["eps2"]]
    missing = [col for col in needed if col not in SOURCE.colnames]
    if missing:
        raise ValueError(f"[sources.columns] names not in the source file: {missing}")

    build_pix_index()


def get_masked_idx_fast(psi, ra0, dec0, z0):
    """
    objects are selected by pixel on a disc of rad=1.5*psi
    uses prebuilt PIX_TO_IDX dict
    returns the indices of SOURCE behind the lens (z_s > z0 + DZMIN)
    """

    pix_idx = hp.query_disc(
        cfg.NSIDE,
        vec=hp.ang2vec(ra0, dec0, lonlat=True),
        radius=np.deg2rad(psi * 1.5),
        inclusive=True,
        nest=cfg.NEST,
    )

    ranges = [PIX_TO_IDX[p] for p in pix_idx if p in PIX_TO_IDX]
    if not ranges:
        return np.array([], dtype=int)
    if ORDER is None:
        idx_arrays = np.concatenate([np.arange(s, e) for s, e in ranges])
    else:
        idx_arrays = np.sort(np.concatenate([ORDER[s:e] for s, e in ranges]))

    mask_z = SOURCE[cfg.scols["redshift"]][idx_arrays] > (z0 + cfg.DZMIN)
    return idx_arrays[mask_z]


def partial_profile(inp):
    """
    Sums over the sources of one lens, per radial bin:
    Sigma_c*kappa, Sigma_c*gamma_t, Sigma_c*gamma_x and number of sources.
    """

    ra0, dec0, z0 = inp

    DEGxMPC = deg_per_mpch(z0)
    psi = DEGxMPC * cfg.ROUT

    idx = get_masked_idx_fast(psi, ra0, dec0, z0)
    if len(idx) == 0:
        zeros = np.zeros(cfg.NBINS)
        return zeros, zeros, zeros, zeros

    catdata = SOURCE[idx]

    sigma_c = sigma_crit(z0, catdata[cfg.scols["redshift"]])

    rads, theta = eq2p2(
        np.deg2rad(catdata[cfg.scols["ra"]]),
        np.deg2rad(catdata[cfg.scols["dec"]]),
        np.deg2rad(ra0),
        np.deg2rad(dec0),
    )

    g1 = np.array(catdata[cfg.scols["gamma1"]], dtype=float)
    g2 = np.array(catdata[cfg.scols["gamma2"]], dtype=float)
    if cfg.ADDNOISE:
        g1 += catdata[cfg.scols["eps1"]]
        g2 += catdata[cfg.scols["eps2"]]
    e1 = cfg.gamma_sign[0] * g1
    e2 = cfg.gamma_sign[1] * g2

    # theta is measured east of north; phi is measured from the RA axis (east)
    # towards north, the standard convention for (gamma1, gamma2)
    phi = np.pi / 2.0 - theta
    cos2p = np.cos(2.0 * phi)
    sin2p = np.sin(2.0 * phi)
    et = -(e1 * cos2p + e2 * sin2p) * sigma_c
    ex = (e1 * sin2p - e2 * cos2p) * sigma_c
    # k  = catdata[cfg.scols['kappa']] * sigma_c

    ndots = binspace(cfg.RIN, cfg.ROUT, cfg.NBINS + 1)
    dig = np.digitize(np.rad2deg(rads) / DEGxMPC, ndots)

    # bins 1..NBINS are inside [RIN, ROUT); 0 and NBINS+1 are dropped
    def binsum(w=None):
        return np.bincount(dig, weights=w, minlength=cfg.NBINS + 2)[1 : cfg.NBINS + 1]

    return binsum(et), binsum(ex), binsum()


def stacking(zmin, zmax):

    l = read_lenses(zmin, zmax)

    nlenses = len(l)
    print(f">> Z = ({zmin}, {zmax}]")
    for col, (lo, hi) in cfg.CUTS.items():
        print(f">> {col} = [{lo}, {hi})")
    print(f">> NLENSES = {nlenses}")
    if nlenses == 0:
        print(">> No lenses in this bin, skipping.", flush=True)
        return 0

    localNJK = cfg.NJK
    if localNJK < int(cfg.NBINS ** (3 / 2)):
        localNJK = int(cfg.NBINS ** (3 / 2))
    print(f">> Using NJK = {localNJK}")

    # sigma_num    = np.zeros((localNJK+1, cfg.NBINS))
    dsigma_t_num = np.zeros((localNJK + 1, cfg.NBINS))
    dsigma_x_num = np.zeros((localNJK + 1, cfg.NBINS))
    n_bin = np.zeros((localNJK + 1, cfg.NBINS))

    ra_l = np.asarray(l[cfg.lcols["ra"]], dtype=float)
    dec_l = np.asarray(l[cfg.lcols["dec"]], dtype=float)
    z_l = np.asarray(l[cfg.lcols["z"]], dtype=float)

    # 'fork' so the workers inherit the globals (default is 'forkserver' since python 3.14)
    with get_context("fork").Pool(processes=cfg.NCORES) as pool:
        results_map = list(
            tqdm(
                pool.imap(partial_profile, np.column_stack([ra_l, dec_l, z_l])),
                total=nlenses,
            )
        )

    # === calculating stack

    # reduce
    gt, gx, nbin = map(lambda x: np.vstack(x), zip(*results_map))

    # calculate sum over lenses
    # sigma_num[0,:]    = kap.sum(axis=0)
    dsigma_t_num[0, :] = gt.sum(axis=0)
    dsigma_x_num[0, :] = gx.sum(axis=0)
    n_bin[0, :] = nbin.sum(axis=0)

    # jackknife
    jidx = np.arange(0, len(SOURCE) - 1, max(len(SOURCE) // 100_000, 1), dtype=int)
    np.random.seed(cfg.jk_seed)  # kmeans_radec draws its initial centres from np.random
    kidx = get_jackknife_kmeans(
        ra_sample=SOURCE[cfg.scols["ra"]][jidx],
        dec_sample=SOURCE[cfg.scols["dec"]][jidx],
        ra_cl=ra_l,
        dec_cl=dec_l,
        nlenses=nlenses,
        NJK=localNJK,
    )
    for j, k in enumerate(range(localNJK)):
        mask = kidx != k
        # sigma_num[j+1,:]    = kap[mask].sum(axis=0)
        dsigma_t_num[j + 1, :] = gt[mask].sum(axis=0)
        dsigma_x_num[j + 1, :] = gx[mask].sum(axis=0)
        n_bin[j + 1, :] = nbin[mask].sum(axis=0)

    # profiles
    with np.errstate(divide="ignore", invalid="ignore"):
        # sigma    = sigma_num/n_bin
        dsigma_t = dsigma_t_num / n_bin
        dsigma_x = dsigma_x_num / n_bin

    rbins = bin_centres(cfg.RIN, cfg.ROUT, cfg.NBINS, cfg.BINNING)

    # ==== Saving
    outputname = (
        f"results/lensing_cg_flagship_{cfg.sample}_"
        f"z{100 * zmin:03.0f}-{100 * zmax:03.0f}_"
        f"bin{cfg.NBINS}{cfg.BINNING}"
    )
    if cfg.ADDNOISE:
        outputname += "_w-noise"
    outputname += ".fits"

    z_quartile = np.percentile(z_l, [16, 50, 84])

    head = fits.Header()
    head.update(
        {
            "nlenses": nlenses,
            "lenscat": cfg.lensname,
            "sourcat": cfg.sourcename,
            "z_min": zmin,
            "z_max": zmax,
            "z_mean": np.mean(z_l),
            "z_med": z_quartile[1],
            "z_low": z_quartile[0],
            "z_hig": z_quartile[2],
            "h": cfg.h,
            "Om0": cfg.Om0,
            "dz_min": cfg.DZMIN,
            "zmode": cfg.ZMODE,
            "addnoise": cfg.ADDNOISE,
            "RIN": cfg.RIN,
            "ROUT": cfg.ROUT,
            "NBINS": cfg.NBINS,
            "NJK": localNJK,
            "JKSEED": cfg.jk_seed,
            "binning": cfg.BINNING,
            "gsign1": cfg.gamma_sign[0],
            "gsign2": cfg.gamma_sign[1],
            "nside": cfg.NSIDE,
            "HISTORY": f"{asctime()}",
        }
    )
    for col, (lo, hi) in cfg.CUTS.items():
        head[f"HIERARCH cut_{col}"] = f"[{lo}, {hi})"

    table = Table(
        {
            "R": rbins,
            #'Sigma':sigma[0],
            "DSigma_t": dsigma_t[0],
            "DSigma_x": dsigma_x[0],
            "N_raw": n_bin[0],
        }
    )

    cov_hdu = [
        # fits.ImageHDU(cov_matrix(sigma[1:,:]), name='cov_Sigma'),
        fits.ImageHDU(cov_matrix(dsigma_t[1:, :]), name="cov_DSigma_t"),
        fits.ImageHDU(cov_matrix(dsigma_x[1:, :]), name="cov_DSigma_x"),
        fits.ImageHDU(cov_matrix(n_bin[1:, :]), name="cov_N_raw"),
    ]

    jack_hdu = [
        # fits.ImageHDU(sigma[1:localNJK+1, :], name='jack_Sigma'),
        fits.ImageHDU(dsigma_t[1 : localNJK + 1, :], name="jack_DSigma_t"),
        fits.ImageHDU(dsigma_x[1 : localNJK + 1, :], name="jack_DSigma_x"),
        fits.ImageHDU(n_bin[1 : localNJK + 1, :], name="jack_N_raw"),
    ]

    hdul = fits.HDUList(
        [
            fits.PrimaryHDU(header=head),
            fits.BinTableHDU(table, name="profiles"),
            *cov_hdu,
            *jack_hdu,
        ]
    )

    hdul.writeto(outputname, overwrite=cfg.OVERWRITE)
    print(f" File saved in: {outputname}", flush=True)

    if cfg.PLOT:
        plot_profile(
            r=rbins,
            dst=dsigma_t[0],
            e_dst=np.sqrt(np.diag(cov_matrix(dsigma_t[1:, :]))),
            dsx=dsigma_x[0],
            e_dsx=np.sqrt(np.diag(cov_matrix(dsigma_x[1:, :]))),
        )

    return 0


def plot_profile(r, dst, e_dst, dsx, e_dsx):

    fig, axes = plt.subplots(ncols=1, nrows=2, sharex=True, figsize=(5, 6))

    axes[0].errorbar(r, dst, e_dst, fmt="ok", capsize=2)
    axes[1].errorbar(r, dsx, e_dsx, fmt="ok", capsize=2)
    axes[0].loglog()
    plt.show()


def main():
    global cfg

    print(" Start ".center(15, "-"))
    parser = ArgumentParser()
    parser.add_argument(
        "--config", type=str, default="lensing/cg_config.toml", action="store"
    )
    args = parser.parse_args()

    t1 = time()

    cfg = CGConfig(args.config)
    init_globals()

    total = len(cfg.ZBINS)
    print(f">> Running {total} redshift bin(s)")

    print(">> RIN " + f"{'= ': >14}{cfg.RIN:.2f}")
    print(">> ROUT " + f"{'= ': >14}{cfg.ROUT:.2f}")
    print(">> NBINS " + f"{'= ': >17}{cfg.NBINS:<2d}")

    for i, (zmin, zmax) in enumerate(cfg.ZBINS, start=1):
        print(f"  \n[{i}/{total}]  ", flush=True)
        check = stacking(zmin, zmax)
        assert check == 0, ">>> Something went wrong. <<<"

    print(" End ".center(17, "-"))
    print(f">>> Took {time() - t1:.2f} s <<<")


if __name__ == "__main__":
    main()
