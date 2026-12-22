// Diverging ramp for year-on-year change. Two hues, neutral midpoint, no rainbow.
// Adjacent-step separation validated: CVD dE 17.4 (protan), normal-vision dE 19.9.
export const DIVERGING = ['#8a3310', '#e8893f', '#d6d2ca', '#4ea588', '#14543f'];

// Sequential ramp for absolute yield: one hue, light to dark.
export const SEQUENTIAL = ['#e8f0ec', '#b4d7c7', '#7cc0a0', '#3f9472', '#14543f'];

export const INK = '#1c1917';
export const INK_MUTED = '#57534e';
export const SURFACE = '#ffffff';
export const SURFACE_ALT = '#faf9f7';
export const BORDER = '#e7e5e4';
export const NO_DATA = '#f5f5f4';

// Change in t/ha. Symmetric breaks so the midpoint is a true zero.
const CHANGE_BREAKS = [-0.3, -0.1, 0.1, 0.3];
export const CHANGE_LABELS = [
  'down > 0.30', 'down 0.10-0.30', 'within +/- 0.10', 'up 0.10-0.30', 'up > 0.30',
];   // green = higher yield, rust = lower; matches the intuitive reading for a crop

export function changeColor(d) {
  if (d == null || Number.isNaN(d)) return NO_DATA;
  let i = 0;
  while (i < CHANGE_BREAKS.length && d >= CHANGE_BREAKS[i]) i++;
  return DIVERGING[i];
}

export function yieldColor(v, min, max) {
  if (v == null || Number.isNaN(v)) return NO_DATA;
  const t = max > min ? (v - min) / (max - min) : 0.5;
  return SEQUENTIAL[Math.min(SEQUENTIAL.length - 1, Math.max(0, Math.floor(t * SEQUENTIAL.length)))];
}

export const YIELD_LABELS = ['lowest', 'low', 'mid', 'high', 'highest'];

// ---------------------------------------------------------------------------
// Operational layer (added for the government dashboard).
// Categorical slots and status steps are the dataviz reference palette,
// validated with scripts/validate_palette.js:
//   SERIES 4-slot light  -> chroma PASS, CVD dE 11.8 protan, normal dE 23.8,
//                           contrast WARN on slots 2-4 => direct labels + table
//                           view are mandatory relief, and are shipped.
// Status steps are reserved: never reused as a series colour, and always
// paired with an icon + text label so meaning never rests on colour alone.
// ---------------------------------------------------------------------------
export const SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600'];

export const STATUS = {
  good:     '#0aac23',
  warning:  '#fbb315',
  serious:  '#f18a59',
  critical: '#dc3c3d',
};

// Drift bands. Thresholds mirror forecast_operational.py: DRIFT_REF = 1.0
// widens the interval, DRIFT_GATE = 2.0 withholds the forecast entirely.
export const DRIFT_BANDS = [
  { max: 1.0,      key: 'good',     icon: '●', label: 'in distribution' },
  { max: 1.5,      key: 'warning',  icon: '▲', label: 'mild drift' },
  { max: 2.0,      key: 'serious',  icon: '▲', label: 'strong drift' },
  { max: Infinity, key: 'critical', icon: '■', label: 'out of distribution' },
];

export function driftBand(z) {
  if (z == null || Number.isNaN(z)) return { key: 'good', icon: '—', label: 'unknown', color: NO_DATA };
  const b = DRIFT_BANDS.find((b) => z < b.max);
  return { ...b, color: STATUS[b.key] };
}

export const GRID = '#e7e7e7';
export const AXIS = '#c2c2c2';
export const INK_SOFT = '#666666';
