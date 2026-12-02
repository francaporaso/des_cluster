from pathlib import Path
import numpy as np
from astropy.table import Table

# columns of the compact group catalogs (.dat, plain text, whitespace separated)
CG_DAT_COLUMNS = (
    'ncg',          # group id
    'alcm',         # right ascension [deg]
    'delcm',        # declination [deg]
    'mu',           # surface brightness
    'radio',        # angular radius [arcmin]
    'nmie',         # number of members
    'zdcm',         # redshift of the centre of the group
    'deltaz',
    'ddzeta',
    'frac_o',
    'sigmav',
    't_cross',
    'dij_median',   # [kpc/h]
    'radiop',       # [kpc/h]
    'mag1',
    'mag2',
    'rbri',
    'rfaint',
)
CG_DAT_INT_COLUMNS = ('ncg', 'nmie')

def read_cg_dat(filename):
    '''
    Reads a compact group catalog in plain text (.dat) into an astropy Table with the
    names of CG_DAT_COLUMNS. Lines starting with '#' are skipped.
    '''
    data = np.loadtxt(Path(filename).expanduser(), comments='#', ndmin=2)
    if data.shape[1] != len(CG_DAT_COLUMNS):
        raise ValueError(
            f'The compact group file {filename} has {data.shape[1]} columns, '
            f'expected {len(CG_DAT_COLUMNS)}: {", ".join(CG_DAT_COLUMNS)}.'
        )
    table = Table(data, names=CG_DAT_COLUMNS)
    for col in CG_DAT_INT_COLUMNS:
        table[col] = table[col].astype(np.int64)
    return table

def read_fits(filename):
    return Table.read(Path(filename).expanduser(), format='fits', memmap=True)

LENS_READERS = {
    'cg_dat': read_cg_dat,
    'fits': read_fits,
}

def read_lens_table(filename, fmt='cg_dat'):
    '''Reads the lens catalog with the reader `fmt` of LENS_READERS'''
    if fmt not in LENS_READERS:
        raise ValueError(f'Unknown lens catalog format {fmt}, must be one of {list(LENS_READERS)}.')
    return LENS_READERS[fmt](filename)
