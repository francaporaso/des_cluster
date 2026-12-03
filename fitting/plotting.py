import matplotlib.pyplot as plt
import numpy as np
from corner import corner

# line style of each term of the NFW profile
COMPONENT_STYLES = {
    "1h": dict(ls="--", label="1h"),
    "miss": dict(ls="-.", label="miscentred"),
    "2h": dict(ls=":", label="2h"),
}


def plot_profile(L, theta, color="k", residues=False, components=True, npoints=60):
    """
    Data with errors and the model of the fit `theta` of the likelihood `L`. With
    `components`, if the model has them (NFW), the 1-halo, miscentred and 2-halo
    terms are drawn, weighted as in the total.
    """
    err = np.sqrt(np.diag(L.cov))
    R = np.geomspace(L.R.min(), L.R.max(), npoints)

    if residues:
        fig, (ax1, ax2) = plt.subplots(
            2, 1, sharex=True, height_ratios=(2, 1), figsize=(5, 6)
        )
        fig.subplots_adjust(hspace=0)
        ax2.errorbar(
            L.R, (L.ydata - L.predict(theta)) / err, 1.0, fmt=f".{color}", capsize=2
        )
        ax2.axhline(0, ls=":", lw=0.8, alpha=0.5)
        ax2.set_ylabel(r"(data - model)/$\sigma$")
        ax2.set_xlabel("R [Mpc/h]")
    else:
        fig, ax1 = plt.subplots(1, 1)
        ax1.set_xlabel("R [Mpc/h]")

    ax1.errorbar(L.R, L.ydata, err, fmt=".k", capsize=2)
    ax1.plot(R, L.predict(theta, R=R), color, label="total")

    if components and hasattr(L.model, "components"):
        p = L.params(theta)
        comp = L.model.components(R, *p.values())
        weight = {"1h": p["pcc"], "miss": 1.0 - p["pcc"], "2h": 1.0}
        for key, values in comp.items():
            ax1.plot(R, weight[key] * values, color=color, alpha=0.6, **COMPONENT_STYLES[key])
        ax1.legend()

    ax1.set_ylabel(r"$\Delta\Sigma_t$ [h M$_\odot$/pc$^2$]")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    return fig


def plot_chains(chain, labels):

    nit, _, nparams = chain.shape

    fig, axes = plt.subplots(nparams, 1, sharex=True, squeeze=False)
    axes = axes[:, 0]
    for i in range(nparams):
        axes[i].plot(chain[:, :, i], "k", alpha=0.3)
        axes[i].set_xlim(0.0, nit)
        axes[i].set_ylabel(labels[i])
        axes[i].yaxis.set_label_coords(-0.1, 0.5)

    axes[-1].set_xlabel("Step Number")
    return fig


def plot_corner(sampler, labels, discard=100, fig=None, color=None, **kwargs):

    flat_samples = sampler.get_chain(discard=discard, flat=True)
    if fig is None:
        fig = corner(flat_samples, color=color, labels=labels, **kwargs)
        return fig
    else:
        corner(flat_samples, fig=fig, color=color, **kwargs)


def plot_pos(pos):

    nwalkers, nparams = pos.shape

    fig, axes = plt.subplots(1, nparams, figsize=(2 * nparams, 2), squeeze=False)
    for i in range(nparams):
        axes[0, i].hist(pos.T[i], bins=max(nwalkers // 10, 1))
        axes[0, i].set_xlabel(f"$a_{i}$")

    return fig


def set_mcsamples(
    sampler, names, labels, limits, discard=100, thin=1, label=None, **kwargs
):
    """getdist MCSamples of the chain of an emcee sampler. `limits` is L.limits"""
    from getdist import MCSamples

    chain = sampler.get_chain(discard=discard, thin=thin, flat=True)
    log_prob = sampler.get_log_prob(discard=discard, thin=thin, flat=True)
    return MCSamples(
        samples=chain,
        loglikes=-log_prob,
        names=names,
        labels=labels,
        ranges={k: limits[k] for k in names},
        label=label,
        **kwargs,
    )


def plot_getdist(mcsamples, fig=None, **kwargs):
    from getdist import plots as gdplots

    g = gdplots.get_subplot_plotter()
    g.triangle_plot(mcsamples, filled=True, **kwargs)
    return g
