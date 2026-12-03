from pathlib import Path
import healpy as hp
import tomllib

LENS_COLUMNS = ('ra', 'dec', 'z')
SOURCE_COLUMNS = ('ra', 'dec', 'redshift', 'pix', 'kappa', 'gamma1', 'gamma2')
NOISE_COLUMNS = ('eps1', 'eps2')

# ==== Input globals
# read from config file
class CGConfig:

    def __init__(self, configfile:str='lensing/cg_config.toml'):

        with open(configfile, 'rb') as f:
            cfg = tomllib.load(f)
        run = cfg['run']
        profile = cfg['profile']
        lenses = cfg['lenses']
        sources = cfg['sources']
        healpix = sources['healpix']
        cosmo = cfg['cosmology']

        self.sample = run['sample']
        self.NCORES = run['ncores']
        self.PLOT = run.get('plot', False)
        self.OVERWRITE = run['overwrite']

        self.RIN, self.ROUT = profile['rin'], profile['rout'] #Mpc/h
        self.NBINS = profile['nbins']
        self.NJK = profile['njk']
        self.jk_seed = profile.get('jk_seed', 0)
        self.BINNING = profile['binning']
        self.ADDNOISE = profile.get('addnoise', False)
        self.PADDING = profile.get('footprint_padding', 1.0)

        self.lensname = str(Path(lenses['name']).expanduser())
        self.lens_format = lenses.get('format', 'cg_dat')
        self.ZBINS = self._edges_to_bins(lenses['z_edges'], 'z_edges')
        self.CUTS = self._check_cuts(lenses.get('cuts', {}))
        self.lcols = self._check_columns(lenses['columns'], LENS_COLUMNS, 'lenses.columns')

        self.sourcename = str(Path(sources['name']).expanduser())
        self.pix2idx = str(Path(sources['pix2idx']).expanduser()) if sources.get('pix2idx') else None
        self.gamma_sign = self._check_sign(sources.get('gamma_sign', [1, 1]))
        self.DZMIN = sources.get('dz_min', 0.1)
        self.ZMODE = sources.get('zmode', 'zsource')
        needed = SOURCE_COLUMNS + (NOISE_COLUMNS if self.ADDNOISE else ())
        self.scols = self._check_columns(sources['columns'], needed, 'sources.columns')

        self.NSIDE_COL = healpix['nside_col']
        self.NEST = healpix['nest']
        self.NSIDE = healpix.get('nside', self.NSIDE_COL)
        self._check_healpix()

        self.h = cosmo['h']
        self.Om0 = cosmo['Om0']

        if self.ZMODE == 'photoz_bins':
            raise NotImplementedError('[sources] zmode="photoz_bins" is not implemented yet.')
        if self.ZMODE != 'zsource':
            raise ValueError('[sources] zmode must be "zsource" or "photoz_bins".')
        if self.BINNING not in ('log', 'lin'):
            raise ValueError('[profile] binning must be "log" or "lin".')
        if not isinstance(self.jk_seed, int) or self.jk_seed < 0:
            raise ValueError(f'[profile] jk_seed must be a non-negative integer, got {self.jk_seed}.')

    def _check_healpix(self):
        for name, nside in (('nside_col', self.NSIDE_COL), ('nside', self.NSIDE)):
            if not hp.isnsideok(nside, nest=True):
                raise ValueError(f'[sources.healpix] {name} must be a power of 2, got {nside}.')
        if self.NSIDE > self.NSIDE_COL:
            raise ValueError(f'[sources.healpix] nside ({self.NSIDE}) must be <= nside_col ({self.NSIDE_COL}).')
        if self.NSIDE < self.NSIDE_COL and not self.NEST:
            raise ValueError('[sources.healpix] a nside lower than nside_col needs a NESTED pixel column (nest = true).')

    def _check_sign(self, sign):
        if not isinstance(sign, list) or len(sign) != 2 or any(s not in (-1, 1) for s in sign):
            raise ValueError(f'[sources] gamma_sign must be two values of +1 or -1, got {sign}.')
        return tuple(float(s) for s in sign)

    def _check_columns(self, cols, needed, section):
        missing = [k for k in needed if k not in cols]
        if missing:
            raise ValueError(f'[{section}] missing column names: {missing}.')
        return dict(cols)

    def _edges_to_bins(self, edges, name):
        if not isinstance(edges, list) or len(edges) < 2:
            raise ValueError(f'[lenses] {name} must be a list with at least 2 values.')
        for lo, hi in zip(edges[:-1], edges[1:]):
            if lo >= hi:
                raise ValueError(f'[lenses] {name} must be strictly increasing, got {lo} >= {hi}.')
        return list(zip(edges[:-1], edges[1:]))

    def _check_cuts(self, cuts):
        for col, lims in cuts.items():
            if not isinstance(lims, list) or len(lims) != 2 or lims[0] >= lims[1]:
                raise ValueError(f'[lenses.cuts] {col} must be [min, max] with min < max.')
        return {col: tuple(lims) for col, lims in cuts.items()}
