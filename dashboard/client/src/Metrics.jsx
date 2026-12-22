import { useEffect, useState } from 'react';
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
  Cell, ReferenceLine, LineChart, Line, Legend,
} from 'recharts';
import { INK_MUTED, BORDER } from './theme.js';

const GREEN = '#14543f';
const GREEN_MID = '#4ea588';
const GREY = '#a8a29e';
const RUST = '#8a3310';
const BLUE = '#1d4e89';

const BASELINES = new Set(['Climatology', 'Trend', 'Persistence']);
const DEPLOYED = 'Ridge+Transfer';   // best LOYO model; falls back to Ensemble if absent
const f = (v, d = 3) => (v == null ? '--' : v.toFixed(d));

export default function Metrics() {
  const [m, setM] = useState(null);
  const [metric, setMetric] = useState('rrmse');

  useEffect(() => {
    fetch('/api/metrics').then((r) => r.json()).then(setM).catch(() => setM({ error: true }));
  }, []);

  if (!m) return <div className="card"><h2>Model accuracy</h2><p className="sub">Loading…</p></div>;
  if (m.error) {
    return (
      <div className="card">
        <h2>Model accuracy</h2>
        <p className="sub">metrics.json not found. Run <code>python prepare_data.py</code>.</p>
      </div>
    );
  }

  const spec = {
    rrmse:   { label: 'Relative RMSE (%)',  better: 'lower',  dp: 2 },
    rmse:    { label: 'RMSE (t/ha)',        better: 'lower',  dp: 3 },
    mae:     { label: 'MAE (t/ha)',         better: 'lower',  dp: 3 },
    r2_anom: { label: 'Anomaly R\u00b2',    better: 'higher', dp: 3 },
  }[metric];

  const rows = Object.entries(m.models)
    .map(([name, v]) => ({ name, value: v[metric], ...v }))
    .sort((a, b) => (spec.better === 'lower' ? a.value - b.value : b.value - a.value));

  const best = rows[0];
  const trend = m.models.Trend;
  const ens = m.models[DEPLOYED] || m.models.Ensemble;
  const deployedName = m.models[DEPLOYED] ? DEPLOYED : 'Ensemble';
  const gain = metric === 'r2_anom'
    ? ens.r2_anom - trend.r2_anom
    : 100 * (trend[metric] - ens[metric]) / trend[metric];

  const series = m.per_season.map((r) => ({
    season: r.season.slice(2, 4) + '-' + r.season.slice(7, 9),
    Trend: r.Trend, Ensemble: r.Ensemble, Persistence: r.Persistence,
    'Ridge+Transfer': r['Ridge+Transfer'],
  }));

  const colorFor = (name) =>
    name === DEPLOYED ? BLUE : name === 'Ensemble' ? GREEN : BASELINES.has(name) ? GREY : GREEN_MID;

  return (
    <div className="card">
      <h2>Model accuracy</h2>
      <p className="sub">
        Leave-one-year-out validation: each season forecast by a model that never saw it.
        {' '}{m.n} district-seasons, {m.seasons} seasons, {m.districts} districts.
      </p>

      <div className="stat-row" style={{ marginBottom: 14 }}>
        <div className="stat">
          <div className="label">Best model</div>
          <div className="value" style={{ fontSize: 19 }}>{best.name}</div>
          <div className="note">{f(best.rrmse, 2)}% rRMSE</div>
        </div>
        <div className="stat">
          <div className="label">{deployedName} vs trend</div>
          <div className="value" style={{ fontSize: 19 }}>
            {metric === 'r2_anom' ? `+${f(gain, 3)}` : `${f(Math.abs(gain), 1)}%`}
          </div>
          <div className="note">
            {metric === 'r2_anom'
              ? 'anomaly R\u00b2 gained over trend-only'
              : `${gain > 0 ? 'less' : 'more'} error than trend-only`}
          </div>
        </div>
        <div className="stat">
          <div className="label">Anomaly R&sup2;</div>
          <div className="value" style={{ fontSize: 19 }}>{f(ens.r2_anom)}</div>
          <div className="note">share of year-to-year variation explained</div>
        </div>
      </div>

      <label style={{ fontSize: 12, color: INK_MUTED, display: 'block', marginBottom: 8 }}>
        Metric{' '}
        <select value={metric} onChange={(e) => setMetric(e.target.value)}
                style={{ font: 'inherit', padding: '4px 8px', borderRadius: 6,
                         border: `1px solid ${BORDER}`, marginLeft: 6 }}>
          <option value="rrmse">Relative RMSE (%)</option>
          <option value="rmse">RMSE (t/ha)</option>
          <option value="mae">MAE (t/ha)</option>
          <option value="r2_anom">Anomaly R²</option>
        </select>
      </label>

      <ResponsiveContainer width="100%" height={230}>
        <BarChart data={rows} layout="vertical" margin={{ top: 4, right: 46, bottom: 0, left: 4 }}>
          <CartesianGrid stroke={BORDER} horizontal={false} />
          <XAxis type="number" tick={{ fontSize: 11, fill: INK_MUTED }}
                 axisLine={false} tickLine={false}
                 domain={metric === 'r2_anom' ? ['auto', 'auto'] : [0, 'dataMax']} />
          <YAxis type="category" dataKey="name" width={92}
                 tick={{ fontSize: 11, fill: INK_MUTED }} axisLine={false} tickLine={false} />
          <Tooltip
            cursor={{ fill: 'rgba(0,0,0,0.03)' }}
            contentStyle={{ fontSize: 12, borderRadius: 8, border: `1px solid ${BORDER}` }}
            formatter={(v) => [f(v, spec.dp), spec.label]}
          />
          {metric === 'r2_anom' && <ReferenceLine x={0} stroke={INK_MUTED} />}
          <Bar dataKey="value" radius={[0, 4, 4, 0]} isAnimationActive={false}
               label={{ position: 'right', fontSize: 10, fill: INK_MUTED,
                        formatter: (v) => f(v, spec.dp) }}>
            {rows.map((r) => <Cell key={r.name} fill={colorFor(r.name)} />)}
          </Bar>
        </BarChart>
      </ResponsiveContainer>

      <div className="legend" style={{ flexDirection: 'row', gap: 16, marginTop: 4 }}>
        <div className="legend-row"><span className="swatch" style={{ background: BLUE }} />Ridge + all-India pretrain</div>
        <div className="legend-row"><span className="swatch" style={{ background: GREEN }} />Ensemble</div>
        <div className="legend-row"><span className="swatch" style={{ background: GREEN_MID }} />learner</div>
        <div className="legend-row"><span className="swatch" style={{ background: GREY }} />baseline</div>
      </div>

      <h2 style={{ marginTop: 20 }}>Error by held-out season</h2>
      <p className="sub">RMSE when that season was the one left out.</p>
      <ResponsiveContainer width="100%" height={190}>
        <LineChart data={series} margin={{ top: 4, right: 10, bottom: 0, left: -20 }}>
          <CartesianGrid stroke={BORDER} vertical={false} />
          <XAxis dataKey="season" tick={{ fontSize: 10, fill: INK_MUTED }}
                 axisLine={{ stroke: BORDER }} tickLine={false} interval={1} />
          <YAxis tick={{ fontSize: 11, fill: INK_MUTED }} axisLine={false} tickLine={false} width={46} />
          <Tooltip contentStyle={{ fontSize: 12, borderRadius: 8, border: `1px solid ${BORDER}` }}
                   formatter={(v, n) => [`${f(v)} t/ha`, n]} />
          <Legend wrapperStyle={{ fontSize: 11 }} iconType="plainline" />
          <Line dataKey="Ridge+Transfer" stroke={BLUE} strokeWidth={2} dot={{ r: 2 }} isAnimationActive={false} />
          <Line dataKey="Ensemble" stroke={GREEN} strokeWidth={2} dot={{ r: 2 }} isAnimationActive={false} />
          <Line dataKey="Trend" stroke={GREY} strokeWidth={2} dot={{ r: 2 }} isAnimationActive={false} />
          <Line dataKey="Persistence" stroke={RUST} strokeWidth={2} strokeDasharray="4 3"
                dot={{ r: 2 }} isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer>

      <div style={{ marginTop: 14 }}>
        <table>
          <thead>
            <tr>
              <th>Model</th><th>rRMSE %</th><th>RMSE</th><th>MAE</th>
              <th>Bias</th><th>R² anom</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.name}>
                <td>
                  {r.name}
                  {BASELINES.has(r.name) && <span className="badge">baseline</span>}
                </td>
                <td>{f(r.rrmse, 2)}</td>
                <td>{f(r.rmse)}</td>
                <td>{f(r.mae)}</td>
                <td>{f(r.bias)}</td>
                <td>{f(r.r2_anom)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <p className="sub" style={{ marginTop: 12 }}>
        <b>Ridge + all-India pretrain</b> pools 2,616 district-seasons from the five
        largest wheat states (UP, MP, Punjab, Haryana, Rajasthan), each state detrended
        against its own trend so only the anomaly is shared. Gujarat rows are weighted
        20x. Pooling all ten belt states instead made accuracy worse: the low-yield
        rainfed states (Maharashtra, Himachal, Uttarakhand) have a weaker NDVI-yield
        relationship and cause negative transfer.
      </p>

      <p className="sub" style={{ marginTop: 12 }}>
        <b>Anomaly R²</b> is the honest measure here. Absolute R² looks far higher only
        because districts differ in level, which no model had to learn. A value of
        {' '}{f(ens.r2_anom, 2)} means the model explains about {Math.round(ens.r2_anom * 100)}%
        of year-to-year departure from each district's trend. Trend-only scores 0 by
        construction.
      </p>
    </div>
  );
}
