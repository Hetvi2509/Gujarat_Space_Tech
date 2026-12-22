"""Parse Gujarat Directorate of Agriculture weekly rabi sowing reports.

Source: https://dag.gujarat.gov.in/Home/WeeklySowingReport  (PDF per week)
Page 1 is the state crop table, page 2 the district table. Wheat is the first
two numeric columns of the district table (Irrigated, Unirrigated), in "00 Ha".

The column choice is NOT hard-coded on faith: parse() cross-checks the district
column sum against the state total on page 1 and refuses to return a frame that
does not reconcile. The headers do not survive text extraction, so this check is
the only thing standing between a silent column shift and a wrong forecast.

TIMING, which decides what this data can be used for:
    final  2025-26 (02-02-2026)  1,483,036 ha  == DES/AICRP 1483.0 kha
    live   2026-27 (14-12-2026)    720,332 ha  == 52.7% of normal
A mid-December figure is PARTIAL sowing. It is not comparable with the final
areas in data/yield/, so it cannot be used as a trained feature -- see
sowing_signal() for what it is used for instead.

Usage:  python sowing.py data/sowing/*.pdf
        python sowing.py --demo
"""
import re
import sys

import numpy as np
import pandas as pd

HA_PER_UNIT = 100           # district tables are printed in "00 Ha"
N_DISTRICT_COLS = 22        # crop columns per district row in the current layout
ROW = re.compile(r'^\s*(\d+)\s+([A-Za-z][A-Za-z .\-]+?)\s+((?:[\d,]+\s+)+[\d,]+)\s*$')
TOTAL = re.compile(r'^\s*([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d.]+)%\s*$')


def _page_text(path, page):
    from pypdf import PdfReader
    return PdfReader(str(path)).pages[page].extract_text() or ''


def state_wheat_ha(path):
    """(normal, last_year_same_period, this_season) total wheat area in ha, page 1."""
    for line in _page_text(path, 0).split('\n'):
        m = TOTAL.match(line)                       # the un-numbered wheat subtotal
        if m:
            return tuple(int(m.group(i).replace(',', '')) for i in (1, 2, 3))
    raise ValueError(f'no wheat total row found in {path}')


def districts(path):
    """District wheat area (ha) for the season the report covers."""
    rows = {}
    for line in _page_text(path, 1).split('\n'):
        m = ROW.match(line)
        if not m:
            continue
        nums = [int(x.replace(',', '')) for x in m.group(3).split()]
        if len(nums) != N_DISTRICT_COLS:
            continue                                # zone subtotals, footers
        name = m.group(2).strip()
        # cols 0,1 = wheat irrigated + unirrigated
        rows[name] = (nums[0] + nums[1]) * HA_PER_UNIT
    return pd.Series(rows, name='wheat_ha').sort_index()


def parse(path, tol=0.02):
    """District wheat area, checked against the page-1 state total.

    Raises if the two disagree by more than `tol`, which is what catches a
    column shift in a future layout instead of letting it through silently.
    """
    d = districts(path)
    _, _, state = state_wheat_ha(path)
    if state <= 0:
        raise ValueError(f'{path}: state wheat total is {state}')
    gap = abs(d.sum() - state) / state
    if gap > tol:
        raise ValueError(f'{path}: district sum {d.sum():,} vs state total '
                         f'{state:,} differ by {gap:.1%} (>{tol:.0%}) -- the wheat '
                         f'columns have probably moved; check the PDF layout')
    return d


def sowing_signal(path):
    """What a mid-season report can honestly say, as a dict.

    Deliberately NOT a yield feature. Every labelled season in data/yield/ holds
    FINAL area; this report holds area sown so far. Fitting on one and predicting
    from the other would compare a part with a whole. What it does give is a
    like-for-like ratio against the same report's own 'last year same period'
    column, which is the drift signal the model is otherwise blind to.
    """
    normal, last_year, now = state_wheat_ha(path)
    return {
        'wheat_ha': now,
        'pct_of_normal': 100 * now / normal if normal else np.nan,
        'vs_last_year': 100 * now / last_year if last_year else np.nan,
        'normal_ha': normal,
        'last_year_ha': last_year,
        'is_partial': now < 0.9 * normal,
    }


def demo():
    from pathlib import Path
    p_live = Path('data/sowing/rabi_2026-27_as_on_2026-12-14.pdf')
    p_final = Path('data/sowing/rabi_2025-26_final_2026-02-02.pdf')
    if not (p_live.exists() and p_final.exists()):
        print('demo skipped: sample reports not in data/sowing/')
        return

    # the reconciliation guard is the whole point of parse()
    d = parse(p_live)
    assert len(d) > 25, len(d)
    assert {'Kutch', 'Rajkot', 'Patan'} <= set(d.index), sorted(d.index)[:5]
    assert abs(d.sum() - state_wheat_ha(p_live)[2]) / state_wheat_ha(p_live)[2] < 0.02

    # a report whose final total matches the published series pins the units
    assert state_wheat_ha(p_final)[2] == 1_483_036
    assert abs(parse(p_final).sum() - 1_483_036) / 1_483_036 < 0.02

    # partial vs final must be distinguishable, or the two get mixed up downstream
    live, final = sowing_signal(p_live), sowing_signal(p_final)
    assert live['is_partial'] and not final['is_partial']
    assert live['pct_of_normal'] < 60 and final['pct_of_normal'] > 100

    # a shifted column must be caught, not returned
    import unittest.mock as mock
    with mock.patch(f'{__name__}.districts', return_value=pd.Series({'X': 1})):
        try:
            parse(p_live)
            raise AssertionError('parse() accepted a district sum that does not reconcile')
        except ValueError:
            pass

    print(f'demo OK  ({len(d)} districts; live {live["wheat_ha"]:,} ha = '
          f'{live["pct_of_normal"]:.1f}% of normal, flagged partial; final '
          f'{final["wheat_ha"]:,} ha matches the published 1,483,036; '
          f'a non-reconciling column set is rejected)')


def main(paths):
    for p in paths:
        s = sowing_signal(p)
        d = parse(p)
        tag = 'PARTIAL' if s['is_partial'] else 'final'
        print(f'\n{p}  [{tag}]')
        print(f'  state wheat {s["wheat_ha"]:,} ha | {s["pct_of_normal"]:.1f}% of normal '
              f'| {s["vs_last_year"]:.1f}% of last year same period')
        print(f'  {len(d)} districts, top 5: '
              + ', '.join(f'{k} {v:,}' for k, v in d.nlargest(5).items()))


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    demo() if '--demo' in sys.argv else main(args)
