"""Build a rabi-crop mask GeoTIFF from the four NRSC/ISRO LULC 250k rasters.

Classes kept (LULC_Classes.txt):
    3 = Rabi Crop
    5 = Double/Triple/Annual Crop   (includes irrigated rabi)

A pixel is rabi if it is class 3 or 5 in ANY of the four available years. Union, not
intersection: land that grew rabi in any year can grow it in another, and the mask is
applied to all 18 seasons. Intersection would drop rotated fields.

Output is uint8 0/1, LZW-compressed -- small enough to upload to Earth Engine, where
the current ESA WorldCover mask lives.

Usage: python build_rabi_mask.py [--demo]
"""
import glob, sys
import numpy as np
import rasterio
from rasterio.enums import Resampling

RABI = {3, 5}
OUT = 'lulc/rabi_mask.tif'


def main():
    files = sorted(glob.glob('lulc/lulc250k_*.tif'))
    print(f'{len(files)} LULC years: {[f.split("_")[1] for f in files]}')

    # The 2016-17 raster is on a DIFFERENT grid (9376x13308) from the other three
    # (10118x12420) despite identical bounds. Reading it with out_shape alone would
    # silently return its own shape; every year must be resampled onto one reference
    # grid or the union OR-s misaligned pixels together.
    acc, prof = None, None
    ref_shape = ref_tr = None
    for f in files:
        with rasterio.open(f) as s:
            if prof is None:
                prof = s.profile.copy()
                ref_shape, ref_tr = (s.height, s.width), s.transform
            a = s.read(1, out_shape=ref_shape, resampling=Resampling.nearest)
            assert a.shape == ref_shape, f'{f}: got {a.shape}, want {ref_shape}'
        m = np.isin(a, list(RABI)).astype(np.uint8)
        acc = m if acc is None else (acc | m)
        print(f'  {f.split("/")[-1]:28s} rabi {100*m.mean():5.2f}%  union {100*acc.mean():5.2f}%')

    prof.update(dtype='uint8', count=1, nodata=0, compress='LZW', tiled=True,
                blockxsize=512, blockysize=512, transform=ref_tr)
    with rasterio.open(OUT, 'w', **prof) as d:
        d.write(acc, 1)

    import os
    print(f'\n{OUT}: {100*acc.mean():.2f}% of pixels rabi, '
          f'{os.path.getsize(OUT)/1e6:.1f} MB')


def demo():
    """Union keeps a pixel that is rabi in only one year; non-rabi classes are dropped."""
    y1 = np.array([[3, 2, 14], [5, 2, 1]], np.uint8)     # rabi in some cells
    y2 = np.array([[2, 3, 14], [2, 2, 1]], np.uint8)     # different cells rabi
    m1 = np.isin(y1, list(RABI)).astype(np.uint8)
    m2 = np.isin(y2, list(RABI)).astype(np.uint8)
    u = m1 | m2
    assert u.tolist() == [[1, 1, 0], [1, 0, 0]], u.tolist()
    assert u.sum() == 3 and m1.sum() == 2 and m2.sum() == 1, 'union must grow the mask'
    # class 2 (kharif) and 14 (wasteland) must never survive
    assert u[0, 2] == 0 and u[1, 2] == 0
    print('demo OK')


if __name__ == '__main__':
    demo() if '--demo' in sys.argv else main()
