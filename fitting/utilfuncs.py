import numpy as np
import os
import h5py
import subprocess


def chi2_red(data, model, invC, ndof):
    d = data - model
    return np.sum(np.dot(d, np.dot(invC, d))) / ndof


def cov_matrix(array):
    """Jackknife covariance of K samples (rows of `array`)"""
    K = len(array)
    dif = array - np.average(array, axis=0)
    return (K - 1) / K * (dif.T @ dif)


def normalize_cov(cov):
    """Correlation matrix of a covariance matrix"""
    sigma = np.sqrt(np.diag(cov))
    return cov / np.outer(sigma, sigma)


def make_pos_gaussian(init_guess, NWALKERS, seed=0, limits=None, frac=0.15):
    """
    Gaussian ball around `init_guess`. The width is `frac` of the guess, or if `limits`
    (list of (min, max), one per parameter) is given, 1/3 of `frac` of the prior range:
    a relative width makes no sense for parameters like log10(M).
    """
    rng = np.random.default_rng(seed)
    nparam = len(init_guess)
    pos = np.zeros((NWALKERS, nparam))
    for i in range(nparam):
        if limits is not None:
            width = frac / 3.0 * (limits[i][1] - limits[i][0])
            pos[:, i] = rng.normal(init_guess[i], width, NWALKERS)
        elif init_guess[i] != 0.0:
            pos[:, i] = rng.normal(init_guess[i], np.abs(frac * init_guess[i]), NWALKERS)
        else:
            pos[:, i] = rng.normal(0.0, frac, NWALKERS)
    return pos


def make_pos_uniform(init_guess, nwalkers, seed=0, frac=0.2, abs_width=1e-2):

    rng = np.random.default_rng(seed)
    init_guess = np.asarray(init_guess)

    pos = np.zeros((nwalkers, len(init_guess)))

    for i, ig in enumerate(init_guess):
        width = np.max([np.abs(ig) * frac, abs_width])
        pos[:, i] = rng.uniform(ig - width, ig + width, size=nwalkers)

    return pos


def make_pos(init_guess, NWALKERS, seed, dist, limits=None):
    if dist == "gaussian":
        return make_pos_gaussian(init_guess, NWALKERS, seed, limits=limits)
    elif dist == "uniform":
        return make_pos_uniform(init_guess, NWALKERS, seed)
    raise ValueError(f'pos_dist must be "gaussian" or "uniform", got {dist!r}')


def validate_pos(pos, param_names, limits, seed=0):
    """
    pos          : (NWALKERS, nparams) initial walker positions
    param_names  : ordered list of free param names, e.g. L.param_name
    limits       : dict {param_name: (lmin, lmax)}, e.g. L.limits
    """
    rng = np.random.default_rng(seed=seed)
    for i, p in enumerate(param_names):
        lmin, lmax = limits[p]
        bad = (pos[:, i] <= lmin) | (pos[:, i] >= lmax)
        n_bad = np.count_nonzero(bad)
        if n_bad:
            print(f" >> Invalid pos for {p!r}: redrawing {n_bad} walker(s)...")
            pos[bad, i] = rng.uniform(lmin, lmax, size=n_bad)
    return pos


def get_fitted_params(chain, params):
    """
    chain : sampler.get_chain(discard=ndiscard) # posteriors
    params : L.param_name
    """
    fitted_params = {}
    error_params = {}
    for i, p in enumerate(params):
        percentil = np.percentile(chain[:, :, i], [16, 50, 84])
        fitted_params[p] = percentil[1]
        error_params[p] = tuple(percentil[[0, 2]] - percentil[1])

    return fitted_params, error_params


def load_fitted_params(chain_filename, model_name, cov_mode="diag", observable="delta_sigma"):
    """Median and (16%, 84%) - median of the parameters saved by main.py"""
    fitpar = {}
    errpar = {}

    with h5py.File(chain_filename, "r") as f:
        attrs = f[f"fitedparams/{model_name}/{observable}/{cov_mode}"].attrs
        for key in attrs:
            if key.endswith("_median"):
                name = key.removesuffix("_median")
                fitpar[name] = attrs[key]
                errpar[name] = tuple(attrs[f"{name}_err"])

    return fitpar, errpar


def repack_h5(filename, compression="GZIP=4"):

    tmpfile = filename.removesuffix(".hdf5") + "-tmp.hdf5"
    try:
        subprocess.run(
            ["h5repack", "f", compression, filename, tmpfile],
            check=True,
            capture_output=True,
        )
    except subprocess.CalledProcessError as e:
        print(f" !!! WARNING: h5repack failed for {e}", flush=True)
        return

    os.replace(tmpfile, filename)
    print(f">> Repacked {filename}")
    if os.path.exists(tmpfile):
        os.remove(tmpfile)


def check_group_exists(filename, path, overwrite, repack=False, compression="GZIP=4"):
    """
    checks for existence of file and the group in it.
    used for allowing to overwrite old fit in a h5 file
    """
    if not os.path.exists(filename):
        return True

    with h5py.File(filename, "a") as f:
        # check for path existence
        if path not in f:
            return True
        # check if we can overwrite
        if not overwrite:
            raise OSError(
                f'\n{"="*60}\n'
                f" Output file already exists: {filename}\n"
                f" Set overwrite = true in the config, or choose a different chain sample name.\n"
                f'{"="*60}'
            )
        # overwrite
        print(
            f" !!! WARNING: overwriting existing group: {filename}/{path}", flush=True
        )
        del f[path]

    if repack:
        repack_h5(str(filename), compression=compression)

    return True
