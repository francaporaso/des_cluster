import tomllib
from pathlib import Path

from fitting.constants import get_cosmo, set_colossus_cosmo
from fitting.models import LGM_TABLE, default_guess, default_limits, models_dict

OBSERVABLES = ("delta_sigma",)
COV_MODES = ("full", "diag")


def parse_cosmoargs(cosmo_cfg):
    """arguments of `get_cosmo` from the [cosmology] section"""
    model = cosmo_cfg.get("model", "lcdm").lower()
    if model not in ["lcdm", "wcdm", "w0wacdm"]:
        raise ValueError(f"invalid model, got {model!r}.")

    params = dict(cosmo_cfg[model])
    params.update({"model": model, "is_flat": cosmo_cfg["is_flat"]})

    return params


class Settings:
    def __init__(self, configfile):

        with open(configfile, "rb") as f:
            cfg = tomllib.load(f)

        # ---- profiles to fit
        data = cfg["data"]
        self.data: dict = {"folder": data["folder"], "pattern": data.get("pattern"), "files": data.get("files", [])}
        if not self.data["pattern"] and not self.data["files"]:
            raise ValueError("[data] needs a 'pattern' or a list of 'files'")

        self.chain: dict = {
            "folder": cfg["chain"]["folder"],
            "sample": cfg["chain"]["sample"],
        }

        # ---- cosmology: astropy (distances) and colossus (power spectrum, bias, c(M))
        self.cosmo = get_cosmo(**parse_cosmoargs(cfg["cosmology"]))
        self.sigma8: float = cfg["cosmology"]["sigma8"]
        self.ns: float = cfg["cosmology"]["ns"]
        self.colossus_cosmo = set_colossus_cosmo(self.cosmo, self.sigma8, self.ns)

        # ---- run
        self.ncores: int = cfg["run"]["ncores"]
        self.nit: int = cfg["run"]["nit"]
        self.burn_in: int = cfg["run"]["burn_in"]
        self.nwalkers: int = cfg["run"]["nwalkers"]
        self.do_plot: bool = cfg["run"]["do_plot"]
        self.overwrite: bool = cfg["run"]["overwrite"]

        # ---- fit
        fit = cfg["fit"]
        self.cov_mode: str = fit["cov_mode"]
        if self.cov_mode not in COV_MODES:
            raise ValueError(f"[fit] cov_mode must be in {COV_MODES}, got {self.cov_mode!r}")
        self.hartlap: bool = fit.get("hartlap", False)
        self.observables: list = fit["observables"]
        for obs in self.observables:
            if obs not in OBSERVABLES:
                raise ValueError(f"[fit] observables must be in {OBSERVABLES}, got {obs!r}")
        self.models: list = fit["models"]
        for model in self.models:
            if model not in models_dict:
                raise ValueError(f"[fit] models must be in {list(models_dict)}, got {model!r}")
        self.rmin: float | None = fit.get("r_min")
        self.rmax: float | None = fit.get("r_max")
        self.pos_dist: str = fit["pos_dist"]
        self.seed: int = fit["seed"]
        self.discardp: float = fit["discardp"]
        self.moves: list[dict] = fit["moves"]

        # limits, guess and fixed: the ones of the config over the defaults of models.py
        raw_limits = fit.get("limits", {})
        self.limits: dict = {
            model: {
                **default_limits[model],
                **{k: tuple(v) for k, v in raw_limits.get(model, {}).items()},
            }
            for model in self.models
        }
        raw_guess = fit.get("guess", {})
        self.guess: dict = {
            model: {**default_guess[model], **raw_guess.get(model, {})}
            for model in self.models
        }
        self.fixed: dict = {
            model: dict(fit.get("fixed", {}).get(model, {})) for model in self.models
        }

        # ---- options of the models (mdef, concentration, secondhalo...)
        self.model_options: dict = {
            model: dict(cfg.get("model", {}).get(model, {})) for model in self.models
        }
        self._check_model_options()

    def _check_model_options(self):
        for model in self.models:
            opts = self.model_options[model]
            fixed = self.fixed[model]
            if model == "NFW":
                conc = opts.get("concentration", "diemer19")
                if conc != "free" and "c200" in fixed:
                    raise ValueError(
                        f"[fit.fixed.NFW] c200 is set, but [model.NFW] concentration = {conc!r}: "
                        "use concentration = 'free' to fix c200"
                    )
                if opts.get("bias", "tinker10") != "free" and "b" in fixed:
                    raise ValueError(
                        "[fit.fixed.NFW] b is set, but [model.NFW] bias is not 'free'"
                    )
                if fixed.get("pcc") == 1.0 and "s_off" not in fixed:
                    # no miscentring: s_off has no effect, it would be a flat free parameter
                    fixed["s_off"] = self.guess[model]["s_off"]
                    print(" >> pcc = 1: s_off is fixed too, it has no effect.")
                lo, hi = self.limits[model]["lgM200"]
                if lo < LGM_TABLE[0] or hi > LGM_TABLE[1]:
                    raise ValueError(
                        f"[fit.limits.NFW] lgM200 = {(lo, hi)} must be inside {LGM_TABLE}"
                    )

    def data_files(self):
        """Paths of the profiles to fit, sorted"""
        folder = Path(self.data["folder"]).expanduser()
        files = [folder / f for f in self.data["files"]]
        if self.data["pattern"]:
            files += sorted(folder.glob(self.data["pattern"]))
        missing = [f for f in files if not f.exists()]
        if missing:
            raise FileNotFoundError(f"profile files not found: {missing}")
        if not files:
            raise FileNotFoundError(
                f"no profile in {folder} matches {self.data['pattern']!r}"
            )
        return files

    def chain_path(self, datafile):
        """HDF5 file of the chains of the profile `datafile`"""
        folder = Path(self.chain["folder"]).expanduser()
        return folder / f"fitting_{self.chain['sample']}_{Path(datafile).stem}.hdf5"
