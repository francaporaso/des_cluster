import numpy as np


def hartlap_factor(njk, p):
    """(Njk - p - 2)/(Njk - 1): debiases the inverse of a covariance of p bins
    estimated from Njk samples"""
    factor = (njk - p - 2) / (njk - 1)
    assert factor > 0, f"hartlap factor <= 0 (Njk={njk}, p={p}): too few samples"
    return factor


def invert_cov(cov, cov_mode, njk, hartlap=False):
    """Inverse covariance (precision matrix) used in the likelihood.

    cov_mode: "full" inverts the whole matrix; "diag" keeps only the variances
    (the result is still a matrix, so log_likelihood works with both modes).
    The Hartlap factor is only applied to the full inverse.
    """
    if cov_mode == "full":
        factor = hartlap_factor(njk, len(cov)) if hartlap else 1.0
        return np.linalg.inv(cov) * factor
    if cov_mode == "diag":
        yerr = np.zeros_like(cov)
        np.fill_diagonal(yerr, 1.0 / np.diag(cov))
        return yerr
    raise ValueError('cov_mode must be either "full" or "diag"')


class Likelihood:
    """
    Gaussian likelihood of the shear profile DSigma_t of a stack.

    Bins with a non finite profile or variance (empty bins) and the ones out of
    [rmin, rmax] are left out of the fit, covariance included.

    Args:
        data (DataProfile): see fitting.io.
        model: instance with `delta_sigma(R, *theta)` and `params['delta_sigma']`, the
            names of theta in order. If it has `prepare()`, it is called here to
            build its tables before a pool of workers is forked.
        param_limits (dict): {name: (min, max)} of every parameter of the model.
        observable (str): only 'delta_sigma'.
        cov_mode (str): 'full' | 'diag'.
        fixed_params (dict): {name: value} of parameters that are not fitted.
        hartlap (bool): Hartlap correction of the inverse covariance.
        rmin, rmax (float): fit range [Mpc/h].
    """

    OBSERVABLES = {
        "delta_sigma": ("DSigma_t", "covDSt", "delta_sigma"),
    }

    def __init__(
        self,
        data,
        model,
        param_limits,
        observable,
        cov_mode,
        fixed_params=None,
        hartlap=False,
        rmin=None,
        rmax=None,
    ):

        self.hartlap = hartlap
        self.model = model

        try:
            data_attr, cov_attr, func_name = self.OBSERVABLES[observable]
        except KeyError:
            raise ValueError(
                f"observable must be one of {list(self.OBSERVABLES)}, got {observable!r}"
            )

        R = np.asarray(data.R)
        ydata = np.asarray(getattr(data, data_attr))
        cov = np.asarray(getattr(data, cov_attr))

        var = np.diag(cov)
        good = np.isfinite(ydata) & np.isfinite(var) & (var > 0.0)
        if rmin is not None:
            good &= R >= rmin
        if rmax is not None:
            good &= R <= rmax
        if good.sum() == 0:
            raise ValueError("no bins left to fit")
        if (~good).any():
            print(f" >> Fitting {good.sum()}/{len(R)} bins: R = {R[~good]} left out")

        self.good = good
        self.R = R[good]
        self.ydata = ydata[good]
        self.cov = cov[np.ix_(good, good)]
        if not np.all(np.isfinite(self.cov)):
            raise ValueError("the covariance has non finite values in the fitted bins")
        self.njk = data.Njk
        if cov_mode == "full" and self.njk <= len(self.R) + 1:
            raise ValueError(
                f"Njk = {self.njk} jackknife regions can't give a covariance of "
                f"{len(self.R)} bins; use cov_mode = 'diag' or fewer bins."
            )

        self.func = getattr(model, func_name)
        self.yerr = invert_cov(self.cov, cov_mode, self.njk, hartlap)

        self._set_params(
            list(model.params[observable]), param_limits, fixed_params or {}
        )

        if hasattr(model, "prepare"):
            model.prepare()

    def _set_params(self, all_params, param_limits, fixed_params):
        unknown = set(fixed_params) - set(all_params)
        if unknown:
            print(f" >> Ignoring fixed params not in the model: {sorted(unknown)}")
        self.all_params = all_params
        self.fixed = {k: v for k, v in fixed_params.items() if k in self.all_params}
        self.param_name = [p for p in self.all_params if p not in self.fixed]
        missing = [p for p in self.param_name if p not in param_limits]
        if missing:
            raise ValueError(f"no limits for the free parameters {missing}")
        self.limits = {k: param_limits[k] for k in self.param_name}
        self.nparams = len(self.param_name)
        self.ndof = len(self.ydata) - self.nparams

    def params(self, theta):
        """free-parameter vector -> full {name: value} dict (fixed included),
        ordered as in the model signature"""
        values = {**dict(zip(self.param_name, theta)), **self.fixed}
        return {k: values[k] for k in self.all_params}

    def predict(self, theta, R=None):
        # positional: the model takes the parameters in the order of `params`
        R = self.R if R is None else R
        return self.func(R, *self.params(theta).values())

    def chi2(self, theta):
        """chi2 of the whole data vector, with the covariance used in the fit"""
        return -2.0 * self.log_likelihood(theta)

    def chi2_red(self, theta):
        return self.chi2(theta) / self.ndof

    def log_likelihood(self, theta):
        dist = self.ydata - self.predict(theta)
        return -0.5 * dist @ self.yerr @ dist

    def log_prior(self, theta):
        for name, value in zip(self.param_name, theta):
            lo, hi = self.limits[name]
            if not lo < value < hi:
                return -np.inf
        return 0.0

    def log_probability(self, theta):
        lp = self.log_prior(theta)
        if not np.isfinite(lp):
            return -np.inf
        ll = self.log_likelihood(theta)
        # a point where the model fails is outside the prior for the sampler
        return lp + ll if np.isfinite(ll) else -np.inf
