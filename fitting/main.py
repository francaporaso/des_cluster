import os

os.environ["OMP_NUM_THREADS"] = "1"

from argparse import ArgumentParser
from multiprocessing import get_context
from pathlib import Path
from time import time
import emcee
import h5py
import numpy as np
import matplotlib.pyplot as plt

from fitting.settings import Settings
from fitting.inference import Likelihood
from fitting.io import read_dataprofile_fits
from fitting.models import models_dict
from fitting.utilfuncs import (
    check_group_exists,
    get_fitted_params,
    validate_pos,
    make_pos,
)
from fitting.plotting import plot_chains, plot_corner, plot_profile


def run_emcee(
    cfg,
    data_filename,
    save_filename,
    model_name,
    observable,
):
    """
    Fits the profile of `data_filename` with the model `model_name`, saving the chain in
    `save_filename`. All the options are the ones of `cfg` (fitting.settings.Settings).
    """

    group_name = f"emcee/{model_name}/{observable}/{cfg.cov_mode}"
    assert check_group_exists(save_filename, group_name, cfg.overwrite)

    data = read_dataprofile_fits(filename=data_filename)
    model = models_dict[model_name](
        cfg.colossus_cosmo, data.redshift, **cfg.model_options[model_name]
    )

    L = Likelihood(
        data=data,
        model=model,
        param_limits=cfg.limits[model_name],
        fixed_params=cfg.fixed[model_name],
        observable=observable,
        cov_mode=cfg.cov_mode,
        hartlap=cfg.hartlap,
        rmin=cfg.rmin,
        rmax=cfg.rmax,
    )

    init_guess = [cfg.guess[model_name][p] for p in L.param_name]

    # the model must work at the guess: radii in range, finite...
    t0 = time()
    ll = L.log_likelihood(init_guess)
    print(f" >> log-likelihood of the guess = {ll:.4g} ({1e3 * (time() - t0):.1f} ms)")
    if not np.isfinite(ll):
        raise ValueError(f"the model is not finite at the guess {dict(zip(L.param_name, init_guess))}")

    init_pos = make_pos(
        init_guess=init_guess,
        NWALKERS=cfg.nwalkers,
        seed=cfg.seed,
        dist=cfg.pos_dist,
        limits=[L.limits[p] for p in L.param_name],
    )
    init_pos = validate_pos(init_pos, L.param_name, L.limits, seed=cfg.seed)
    assert init_pos.shape[1] == L.nparams, f"{init_pos.shape}!={L.nparams}"

    moves_list = [
        (emcee.moves.__dict__[m["name"]](), m["weight"]) for m in cfg.moves
    ]

    backend = emcee.backends.HDFBackend(str(save_filename), name=group_name)
    # 'fork': the workers inherit the tables of the model. It is not the default of python >= 3.14
    with get_context("fork").Pool(processes=cfg.ncores) as pool:
        sampler = emcee.EnsembleSampler(
            cfg.nwalkers,
            L.nparams,
            L.log_probability,
            pool=pool,
            backend=backend,
            moves=moves_list,
        )
        print(" >> running burn in")
        state = sampler.run_mcmc(init_pos, cfg.burn_in, progress=True, store=False)
        sampler.reset()
        print(" >> running emcee")
        sampler.run_mcmc(state, cfg.nit, progress=True, store=True)

    return sampler, L


def save_fit(cfg, L, sampler, save_filename, model_name, observable, data_filename):
    discard = int(cfg.nit * cfg.discardp)
    fitpar, errpar = get_fitted_params(
        sampler.get_chain(discard=discard), L.param_name
    )
    theta_fit = [fitpar[k] for k in L.param_name]
    chi2_red = L.chi2_red(theta_fit)
    # parameters that are not free but are not constants: c200 of a relation, b of the bias
    derived = L.model._params(list(L.params(theta_fit).values())) if hasattr(L.model, "_params") else {}
    derived = {k: v for k, v in derived.items() if k not in L.param_name and k not in L.fixed}

    print(" Fitted params:")
    for key in L.param_name:
        e = errpar[key]
        print(f"    > {key} = {fitpar[key]:.4g} ± ({e[0]:.4g},{e[1]:.4g})")
    for key, value in L.fixed.items():
        print(f"    > {key} = {value:.4g} (fixed)")
    for key, value in derived.items():
        print(f"    > {key} = {value:.4g} (from the model, at the fitted mass)")
    print(f"    > chi2_red = {chi2_red:.4g} (ndof = {L.ndof})")

    with h5py.File(save_filename, "a") as f:
        group_path = f"fitedparams/{model_name}/{observable}/{cfg.cov_mode}"

        # the group of the chain was already checked in run_emcee
        if group_path in f:
            del f[group_path]
        grp = f.create_group(group_path)

        grp.attrs["chi2_red"] = chi2_red
        grp.attrs["ndof"] = L.ndof
        grp.attrs["hartlap"] = cfg.hartlap
        grp.attrs["datafile"] = str(data_filename)
        grp.attrs["nbins_fitted"] = len(L.R)
        for key, value in cfg.model_options[model_name].items():
            grp.attrs[f"option_{key}"] = value

        for pname in L.param_name:
            grp.attrs[f"{pname}_median"] = fitpar[pname]
            grp.attrs[f"{pname}_err"] = np.array(errpar[pname])
            # used limits to plot the correct posteriors
            grp.attrs[f"{pname}_lim"] = np.array(L.limits[pname])

        for pname, value in L.fixed.items():
            grp.attrs[f"{pname}_fixed"] = value
        for pname, value in derived.items():
            grp.attrs[f"{pname}_derived"] = value

    return theta_fit, discard


def main():

    parser = ArgumentParser()
    parser.add_argument("--config", type=str, default="fitting/config.toml", action="store")
    args = parser.parse_args()

    cfg = Settings(args.config)

    files = cfg.data_files()
    Path(cfg.chain["folder"]).expanduser().mkdir(parents=True, exist_ok=True)

    total = len(files) * len(cfg.models) * len(cfg.observables)
    print(
        f" >> Fitting {len(files)} profile(s) x {len(cfg.models)} model(s) "
        f"x {len(cfg.observables)} observable(s) = {total}"
    )

    i = 0
    for data_filename in files:
        chain_filename = cfg.chain_path(data_filename)
        for model_name in cfg.models:
            for obs in cfg.observables:
                i += 1
                print(f"\n [{i}/{total}]")
                print(" " + "-" * 25)
                print(f" Profile: {data_filename.name}")
                print(f" Model: {model_name} {cfg.model_options[model_name]}")
                print(f" Observable: {obs}")
                print(" " + "-" * 25)

                sampler, L = run_emcee(
                    cfg, data_filename, chain_filename, model_name, obs
                )
                theta_fit, discard = save_fit(
                    cfg, L, sampler, chain_filename, model_name, obs, data_filename
                )

                if cfg.do_plot:
                    plot_chains(sampler.get_chain(), labels=L.param_name)
                    plot_corner(sampler, L.param_name, discard=discard)
                    plot_profile(L, theta_fit, color="k")
                    plt.show()


if __name__ == "__main__":

    print(" Start ".center(15, "#"))
    tini = time()
    main()
    print(" End :) ".center(15, "#"))
    print(f" >> Took {(time() - tini) / 60.0:.2f} min <<\n")
