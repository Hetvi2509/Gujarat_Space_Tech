import { useEffect, useMemo, useState } from 'react';
import {
  BarChart, Bar, LineChart, Line, ComposedChart, Area, XAxis, YAxis, CartesianGrid,
  Tooltip, Legend, ResponsiveContainer, ReferenceLine, ReferenceArea, Cell,
} from 'recharts';
import { SERIES, STATUS, driftBand, GRID, AXIS, INK, INK_SOFT, BORDER, SURFACE_ALT } from './theme.js';

const TIP = {
  contentStyle: { background: '#fff', border: `1px solid ${BORDER}`, borderRadius: 6, fontSize: 13 },
  labelStyle: { color: INK, fontWeight: 600 },
};
const AX = { stroke: AXIS, tick: { fill: INK_SOFT, fontSize: 12 } };
const short = (s) => s.replace('20', '').replace('-20', '-');

function Card({ title, subtitle, children, note }) {
  return (
    <section style={{
      background: '#fff', border: `1px solid ${BORDER}`, borderRadius: 8,
      padding: '18px 20px', marginBottom: 18,
    }}>
      <h3 style={{ margin: '0 0 2px', fontSize: 15, color: INK }}>{title}</h3>
      {subtitle && <p style={{ margin: '0 0 14px', fontSize: 13, color: INK_SOFT }}>{subtitle}</p>}
      {children}
      {note && <p style={{ margin: '12px 0 0', fontSize: 12, color: INK_SOFT, lineHeight: 1.55 }}>{note}</p>}
    </section>
  );
}

function Table({ cols, rows, caption }) {
  const [open, setOpen] = useState(false);
  return (
    <details open={open} onToggle={(e) => setOpen(e.target.open)} style={{ marginTop: 12 }}>
      <summary style={{ cursor: 'pointer', fontSize: 12, color: INK_SOFT }}>
        {open ? 'Hide' : 'Show'} data table
      </summary>
      <div style={{ maxHeight: 320, overflowY: 'auto' }}>
        <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12, marginTop: 8 }}>
          {caption && <caption style={{ textAlign: 'left', color: INK_SOFT, paddingBottom: 6 }}>{caption}</caption>}
          <thead><tr>{cols.map((c) => (
            <th key={c.k} scope="col" style={{
              textAlign: c.num ? 'right' : 'left', padding: '4px 8px', position: 'sticky', top: 0,
              background: '#fff', borderBottom: `1px solid ${BORDER}`, color: INK_SOFT, fontWeight: 600,
            }}>{c.label}</th>))}</tr></thead>
          <tbody>{rows.map((r, i) => (
            <tr key={i}>{cols.map((c) => (
              <td key={c.k} style={{
                textAlign: c.num ? 'right' : 'left', padding: '4px 8px',
                borderBottom: `1px solid ${BORDER}`,
                fontVariantNumeric: c.num ? 'tabular-nums' : 'normal',
              }}>{c.fmt ? c.fmt(r[c.k], r) : (r[c.k] ?? '--')}</td>))}</tr>))}
          </tbody>
        </table>
      </div>
    </details>
  );
}

function Badge({ color, icon, children }) {
  return (
    <span style={{
      display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: 12,
      padding: '3px 9px', borderRadius: 999, border: `1px solid ${color}`,
      color: INK, background: '#fff', whiteSpace: 'nowrap',
    }}>
      <span aria-hidden="true" style={{ color }}>{icon}</span>{children}
    </span>
  );
}

export default function Context() {
  const [d, setD] = useState(null);
  const [err, setErr] = useState(null);
  const [season, setSeason] = useState('2025-2026');

  useEffect(() => {
    fetch('/context.json')
      .then((r) => { if (!r.ok) throw new Error(`context.json ${r.status}`); return r.json(); })
      .then(setD).catch((e) => setErr(e.message));
  }, []);

  const unseen = useMemo(() => (d ? d.drift.filter((x) => !x.labelled).map((x) => x.season) : []), [d]);

  if (err) return <p style={{ color: STATUS.critical }}>Could not load context data: {err}</p>;
  if (!d) return <p style={{ color: INK_SOFT }}>Loading…</p>;

  const sel = d.drift.find((x) => x.season === season) || d.drift[d.drift.length - 1];
  const band = driftBand(sel.mean_abs_z);

  // Per-feature z for the selected season, largest magnitude first.
  const zRows = [...sel.features].sort((a, b) => Math.abs(b.z) - Math.abs(a.z));

  // Drift over every season: labelled ones establish the baseline, unseen are the question.
  const driftSeries = d.drift.map((x) => ({
    season: short(x.season), mean_abs_z: x.mean_abs_z, labelled: x.labelled, full: x.season,
    beyond: x.beyond_1_5,
  }));

  // NDVI trajectory: training envelope as a band, unseen seasons as lines.
  const traj = d.ndvi_envelope.map((w) => ({
    window: w.window, p10: w.p10, median: w.median, p90: w.p90,
    span: [w.p10, w.p90],
    ...Object.fromEntries(unseen.filter((s) => w[s] != null).map((s) => [short(s), w[s]])),
  }));

  const heat = d.heat.map((h) => ({ ...h, s: short(h.season) }));
  const s2 = d.sentinel.map((r) => ({ ...r, s: short(r.season) }));

  return (
    <div>
      {/* ---- 14: per-feature drift ------------------------------------ */}
      <Card
        title="Why the interval is this wide — feature drift"
        subtitle="Each input compared with the 18 training seasons. These are the nine features the out-of-distribution gate acts on."
        note={<>A z-score of ±1 is one standard deviation from what the model was trained on.
          The mean of these absolute values sets the interval multiplier, and a season beyond
          {' '}{d.drift_gate} has its point estimate withheld entirely. These values are asserted
          to match <code>forecast_operational.py</code> at build time — the panel cannot show
          drift the gate did not see.</>}
      >
        <div style={{ display: 'flex', gap: 10, alignItems: 'center', flexWrap: 'wrap', marginBottom: 14 }}>
          <label style={{ fontSize: 12, color: INK_SOFT }}>
            Season{' '}
            <select value={season} onChange={(e) => setSeason(e.target.value)}
              style={{ fontSize: 12, padding: '3px 6px', border: `1px solid ${BORDER}`, borderRadius: 4 }}>
              {d.drift.map((x) => (
                <option key={x.season} value={x.season}>
                  {x.season}{x.labelled ? '' : ' (forecast)'}
                </option>
              ))}
            </select>
          </label>
          <Badge color={band.color} icon={band.icon}>{band.label}</Badge>
          <span style={{ fontSize: 12, color: INK_SOFT }}>
            mean |z| <strong style={{ color: INK }}>{sel.mean_abs_z.toFixed(2)}</strong>
            {' · '}{sel.beyond_1_5} of {sel.n_feats} beyond 1.5 SD
            {' · '}interval ×{sel.band_x.toFixed(2)}
          </span>
        </div>

        <ResponsiveContainer width="100%" height={300}>
          <BarChart data={zRows} layout="vertical" margin={{ top: 4, right: 30, bottom: 4, left: 92 }}>
            <CartesianGrid stroke={GRID} horizontal={false} />
            <XAxis type="number" domain={[-3.2, 3.2]} {...AX} />
            <YAxis type="category" dataKey="feature" width={96} {...AX} />
            <Tooltip {...TIP} formatter={(v) => [`${v >= 0 ? '+' : ''}${v.toFixed(2)} SD`, 'z-score']} />
            <ReferenceArea x1={-1.5} x2={1.5} fill={STATUS.good} fillOpacity={0.06} />
            <ReferenceLine x={0} stroke={AXIS} />
            <ReferenceLine x={1.5} stroke={STATUS.warning} strokeDasharray="3 3" />
            <ReferenceLine x={-1.5} stroke={STATUS.warning} strokeDasharray="3 3" />
            <Bar dataKey="z" radius={[0, 4, 4, 0]} maxBarSize={16}>
              {zRows.map((r, i) => (
                <Cell key={i} fill={Math.abs(r.z) > 1.5 ? STATUS.serious : SERIES[0]} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
        <Table
          caption={`${sel.season}: shaded band is ±1.5 SD, the threshold for counting a feature as drifted.`}
          cols={[
            { k: 'feature', label: 'Feature' },
            { k: 'z', label: 'z-score (SD)', num: true, fmt: (v) => `${v >= 0 ? '+' : ''}${v.toFixed(2)}` },
          ]}
          rows={zRows}
        />
      </Card>

      {/* ---- drift over time ------------------------------------------ */}
      <Card
        title="Drift across every season"
        subtitle="How unusual each season's inputs were, on the same scale."
        note="The three forecast seasons sit to the right. 2025-26 is the most unusual season in the record — which is why its interval is the widest, and why its point estimate should carry the least weight."
      >
        <ResponsiveContainer width="100%" height={230}>
          <BarChart data={driftSeries} margin={{ top: 8, right: 16, bottom: 4, left: 0 }}>
            <CartesianGrid stroke={GRID} vertical={false} />
            <XAxis dataKey="season" {...AX} angle={-40} textAnchor="end" height={60} interval={0} />
            <YAxis {...AX} label={{ value: 'mean |z|', angle: -90, position: 'insideLeft', fill: INK_SOFT, fontSize: 12 }} />
            <Tooltip {...TIP} formatter={(v, n, p) => [`${v.toFixed(2)} mean |z|`, p.payload.labelled ? 'training season' : 'forecast season']} />
            <ReferenceLine y={d.drift_ref} stroke={STATUS.warning} strokeDasharray="4 3"
              label={{ value: 'widen above here', position: 'right', fill: INK_SOFT, fontSize: 11 }} />
            <ReferenceLine y={d.drift_gate} stroke={STATUS.critical} strokeDasharray="4 3"
              label={{ value: 'withhold', position: 'right', fill: INK_SOFT, fontSize: 11 }} />
            <Bar dataKey="mean_abs_z" radius={[4, 4, 0, 0]} maxBarSize={26}>
              {driftSeries.map((r, i) => (
                <Cell key={i} fill={r.labelled ? SERIES[0] : SERIES[1]} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
        <p style={{ fontSize: 12, color: INK_SOFT, margin: '8px 0 0' }}>
          <span aria-hidden="true" style={{ color: SERIES[0] }}>■</span> training season{'   '}
          <span aria-hidden="true" style={{ color: SERIES[1] }}>■</span> forecast season
        </p>
        <Table
          cols={[
            { k: 'full', label: 'Season' },
            { k: 'labelled', label: 'Type', fmt: (v) => (v ? 'training' : 'forecast') },
            { k: 'mean_abs_z', label: 'mean |z|', num: true, fmt: (v) => v.toFixed(2) },
            { k: 'beyond', label: 'Features > 1.5 SD', num: true },
          ]}
          rows={driftSeries}
        />
      </Card>

      {/* ---- 13: NDVI trajectory -------------------------------------- */}
      <Card
        title="Canopy development against the historical envelope"
        subtitle="Area-weighted state NDVI at each observation window, versus the spread of 18 training seasons."
        note="The shaded band is the 10th–90th percentile of training seasons. All three forecast seasons track at or above the historical range, yet 2025-26 yielded below trend — greener does not mean higher yielding, which is the core difficulty this system faces."
      >
        <ResponsiveContainer width="100%" height={260}>
          <ComposedChart data={traj} margin={{ top: 8, right: 56, bottom: 4, left: 0 }}>
            <CartesianGrid stroke={GRID} vertical={false} />
            <XAxis dataKey="window" {...AX} />
            <YAxis domain={['auto', 'auto']} {...AX} label={{ value: 'NDVI', angle: -90, position: 'insideLeft', fill: INK_SOFT, fontSize: 12 }} />
            <Tooltip {...TIP} formatter={(v, n) => [Array.isArray(v) ? `${v[0].toFixed(3)} – ${v[1].toFixed(3)}` : v.toFixed(3), n]} />
            <Legend wrapperStyle={{ fontSize: 12 }} />
            <Area dataKey="span" name="training range (p10–p90)" stroke="none"
                  fill={SERIES[0]} fillOpacity={0.12} />
            <Line type="monotone" dataKey="median" name="training median" stroke={INK_SOFT}
                  strokeWidth={2} strokeDasharray="4 3" dot={false} />
            {unseen.map((s, i) => (
              <Line key={s} type="monotone" dataKey={short(s)} name={s}
                    stroke={SERIES[(i % 3) + 1]} strokeWidth={2} dot={{ r: 3 }} />
            ))}
          </ComposedChart>
        </ResponsiveContainer>
        <Table
          cols={[
            { k: 'window', label: 'Window' },
            { k: 'p10', label: 'p10', num: true, fmt: (v) => v.toFixed(3) },
            { k: 'median', label: 'Median', num: true, fmt: (v) => v.toFixed(3) },
            { k: 'p90', label: 'p90', num: true, fmt: (v) => v.toFixed(3) },
            ...unseen.map((s) => ({ k: short(s), label: s, num: true, fmt: (v) => (v == null ? '--' : v.toFixed(3)) })),
          ]}
          rows={traj}
        />
      </Card>

      {/* ---- 15: Feb-Mar heat ----------------------------------------- */}
      <Card
        title="February–March heat — the driver that arrives after the cutoff"
        subtitle="Mean killing-degree-days above 30 °C during grain fill, by season."
        note="Grain fill happens six to ten weeks after the forecast is issued, so this is unknown on 15 January. It is the largest single unmeasured driver of yield: an operational system can only react to it in a revised estimate, never in the mid-season one."
      >
        <ResponsiveContainer width="100%" height={230}>
          <BarChart data={heat} margin={{ top: 8, right: 16, bottom: 4, left: 0 }}>
            <CartesianGrid stroke={GRID} vertical={false} />
            <XAxis dataKey="s" {...AX} angle={-40} textAnchor="end" height={60} interval={0} />
            <YAxis {...AX} label={{ value: 'KDD30', angle: -90, position: 'insideLeft', fill: INK_SOFT, fontSize: 12 }} />
            <Tooltip {...TIP} formatter={(v, n, p) => [`${v.toFixed(1)} (z ${p.payload.z >= 0 ? '+' : ''}${p.payload.z})`, 'KDD30']} />
            <Bar dataKey="kdd30" radius={[4, 4, 0, 0]} maxBarSize={26}>
              {heat.map((r, i) => (
                <Cell key={i} fill={r.z > 1 ? STATUS.serious : r.labelled ? SERIES[0] : SERIES[1]} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
        <Table
          cols={[
            { k: 'season', label: 'Season' },
            { k: 'kdd30', label: 'KDD30', num: true, fmt: (v) => v.toFixed(1) },
            { k: 'days_gt34', label: 'Days > 34 °C', num: true, fmt: (v) => v.toFixed(1) },
            { k: 'tmax_mean', label: 'Mean Tmax °C', num: true, fmt: (v) => v.toFixed(1) },
            { k: 'z', label: 'z', num: true, fmt: (v) => `${v >= 0 ? '+' : ''}${v.toFixed(2)}` },
          ]}
          rows={heat}
        />
      </Card>

      {/* ---- 16: Sentinel-2 ------------------------------------------- */}
      <Card
        title="Sentinel-2 indices (context only)"
        subtitle="Higher-resolution canopy and water indices, 10 m, rabi-season composite."
        note={<><strong>Not model inputs.</strong> {d.sentinel_note} NDRE tracks nitrogen status
          and NDMI tracks crop water content — both are informative, but nine seasons is too
          short a record to fit against an 18-season panel without discarding half the labels.</>}
      >
        <ResponsiveContainer width="100%" height={230}>
          <LineChart data={s2} margin={{ top: 8, right: 56, bottom: 4, left: 0 }}>
            <CartesianGrid stroke={GRID} vertical={false} />
            <XAxis dataKey="s" {...AX} angle={-40} textAnchor="end" height={60} interval={0} />
            <YAxis {...AX} />
            <Tooltip {...TIP} formatter={(v, n) => [v.toFixed(3), n]} />
            <Legend wrapperStyle={{ fontSize: 12 }} />
            {['NDRE', 'NDMI', 'EVI'].map((k, i) => (
              s2.some((r) => r[k] != null) &&
                <Line key={k} type="monotone" dataKey={k} stroke={SERIES[i]} strokeWidth={2} dot={{ r: 2.5 }} />
            ))}
          </LineChart>
        </ResponsiveContainer>
        <Table
          cols={[
            { k: 'season', label: 'Season' },
            { k: 'districts', label: 'Districts', num: true },
            { k: 'NDRE', label: 'NDRE', num: true, fmt: (v) => (v == null ? '--' : v.toFixed(3)) },
            { k: 'NDMI', label: 'NDMI', num: true, fmt: (v) => (v == null ? '--' : v.toFixed(3)) },
            { k: 'EVI', label: 'EVI', num: true, fmt: (v) => (v == null ? '--' : v.toFixed(3)) },
          ]}
          rows={s2}
        />
      </Card>

      {/* ---- 17: mask comparison -------------------------------------- */}
      {d.masks.length > 0 && (
        <Card
          title="Cropland mask comparison"
          subtitle="Which pixels count as wheat, and what that choice is worth."
          note="The deployed mask is NRSC rabi classes 3+5. At district scale the choice barely matters, because each feature is detrended per district and that already removes the level difference a mask introduces. It matters at state scale, where no such detrending happens."
        >
          <ResponsiveContainer width="100%" height={200}>
            <BarChart data={d.masks} margin={{ top: 8, right: 16, bottom: 4, left: 0 }}>
              <CartesianGrid stroke={GRID} vertical={false} />
              <XAxis dataKey="mask" {...AX} />
              <YAxis domain={[0.12, 0.15]} {...AX} label={{ value: 'anomaly R²', angle: -90, position: 'insideLeft', fill: INK_SOFT, fontSize: 12 }} />
              <Tooltip {...TIP} formatter={(v, n) => [v.toFixed(4), n === 'r2_anom' ? 'anomaly R²' : n]} />
              <Bar dataKey="r2_anom" name="anomaly R²" fill={SERIES[2]} radius={[4, 4, 0, 0]} maxBarSize={56} />
            </BarChart>
          </ResponsiveContainer>
          <Table
            cols={[
              { k: 'mask', label: 'Mask' },
              { k: 'rmse', label: 'RMSE', num: true, fmt: (v) => v.toFixed(4) },
              { k: 'r2_anom', label: 'Anomaly R²', num: true, fmt: (v) => v.toFixed(4) },
            ]}
            rows={d.masks}
          />
        </Card>
      )}

      {/* ---- 18: district similarity ---------------------------------- */}
      <Card
        title="Which districts move together"
        subtitle="Correlation of detrended yield anomalies across seasons. Districts with at least 10 seasons of record."
        note="A high mean correlation means a district follows the state-wide seasonal shock closely, so the forecast for it rests on a signal the satellite can see. A low one means it is driven by local factors — the part of the variance that is not predictable from orbit."
      >
        <ResponsiveContainer width="100%" height={Math.max(220, d.similarity.length * 15)}>
          <BarChart data={d.similarity} layout="vertical" margin={{ top: 4, right: 30, bottom: 4, left: 104 }}>
            <CartesianGrid stroke={GRID} horizontal={false} />
            <XAxis type="number" domain={[0, 0.5]} {...AX} />
            <YAxis type="category" dataKey="district" width={108} {...AX} interval={0} />
            <Tooltip {...TIP} formatter={(v, n, p) => [
              `mean r ${v.toFixed(2)} · closest ${p.payload.closest} (${p.payload.closest_r.toFixed(2)})`,
              'co-movement']} />
            <Bar dataKey="mean_corr" fill={SERIES[0]} radius={[0, 4, 4, 0]} maxBarSize={12} />
          </BarChart>
        </ResponsiveContainer>
        <Table
          cols={[
            { k: 'district', label: 'District' },
            { k: 'mean_corr', label: 'Mean r', num: true, fmt: (v) => v.toFixed(2) },
            { k: 'closest', label: 'Moves most with' },
            { k: 'closest_r', label: 'r', num: true, fmt: (v) => v.toFixed(2) },
            { k: 'most_independent', label: 'Least alike' },
            { k: 'lowest_r', label: 'r', num: true, fmt: (v) => v.toFixed(2) },
          ]}
          rows={d.similarity}
        />
      </Card>
    </div>
  );
}
