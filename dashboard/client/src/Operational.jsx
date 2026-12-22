import { useEffect, useState } from 'react';
import {
  BarChart, Bar, LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  Legend, ResponsiveContainer, ReferenceLine, Cell, ErrorBar,
} from 'recharts';
import { SERIES, STATUS, driftBand, GRID, AXIS, INK, INK_SOFT, BORDER, SURFACE_ALT } from './theme.js';

const t3 = (v) => (v == null ? '--' : v.toFixed(3));
const sgn = (v) => (v == null ? '--' : `${v >= 0 ? '+' : ''}${v.toFixed(3)}`);

/** Values and labels share one tooltip style across every chart on this page. */
const TIP = {
  contentStyle: { background: '#fff', border: `1px solid ${BORDER}`, borderRadius: 6, fontSize: 13 },
  labelStyle: { color: INK, fontWeight: 600 },
};
const AX = { stroke: AXIS, tick: { fill: INK_SOFT, fontSize: 12 } };

function Card({ title, subtitle, children, note }) {
  return (
    <section style={{
      background: '#fff', border: `1px solid ${BORDER}`, borderRadius: 8,
      padding: '18px 20px', marginBottom: 18,
    }}>
      <h3 style={{ margin: '0 0 2px', fontSize: 15, color: INK }}>{title}</h3>
      {subtitle && <p style={{ margin: '0 0 14px', fontSize: 13, color: INK_SOFT }}>{subtitle}</p>}
      {children}
      {note && <p style={{ margin: '12px 0 0', fontSize: 12, color: INK_SOFT, lineHeight: 1.5 }}>{note}</p>}
    </section>
  );
}

/** A table view accompanies every chart: the validated palette carries a
 *  contrast WARN on slots 2-4, for which visible labels + a table are the
 *  required relief. It is also how a screen-reader user reads the figure. */
function Table({ cols, rows, caption }) {
  const [open, setOpen] = useState(false);
  return (
    <details open={open} onToggle={(e) => setOpen(e.target.open)} style={{ marginTop: 12 }}>
      <summary style={{ cursor: 'pointer', fontSize: 12, color: INK_SOFT }}>
        {open ? 'Hide' : 'Show'} data table
      </summary>
      <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12, marginTop: 8 }}>
        {caption && <caption style={{ textAlign: 'left', color: INK_SOFT, paddingBottom: 6 }}>{caption}</caption>}
        <thead>
          <tr>{cols.map((c) => (
            <th key={c.k} scope="col" style={{
              textAlign: c.num ? 'right' : 'left', padding: '4px 8px',
              borderBottom: `1px solid ${BORDER}`, color: INK_SOFT, fontWeight: 600,
            }}>{c.label}</th>
          ))}</tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>{cols.map((c) => (
              <td key={c.k} style={{
                textAlign: c.num ? 'right' : 'left', padding: '4px 8px',
                borderBottom: `1px solid ${BORDER}`,
                fontVariantNumeric: c.num ? 'tabular-nums' : 'normal',
              }}>{c.fmt ? c.fmt(r[c.k], r) : (r[c.k] ?? '--')}</td>
            ))}</tr>
          ))}
        </tbody>
      </table>
    </details>
  );
}

/** Status is never colour alone: every badge carries an icon and a word. */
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

function Stat({ label, value, unit, tone, hint }) {
  return (
    <div style={{ flex: '1 1 150px', padding: '12px 14px', background: SURFACE_ALT, borderRadius: 6 }}>
      <div style={{ fontSize: 12, color: INK_SOFT, marginBottom: 4 }}>{label}</div>
      <div style={{ fontSize: 24, fontWeight: 600, color: tone || INK, fontVariantNumeric: 'tabular-nums' }}>
        {value}<span style={{ fontSize: 13, fontWeight: 400, color: INK_SOFT }}>{unit}</span>
      </div>
      {hint && <div style={{ fontSize: 11, color: INK_SOFT, marginTop: 3 }}>{hint}</div>}
    </div>
  );
}

export default function Operational() {
  const [d, setD] = useState(null);
  const [err, setErr] = useState(null);

  useEffect(() => {
    fetch('/operational.json')
      .then((r) => { if (!r.ok) throw new Error(`operational.json ${r.status}`); return r.json(); })
      .then(setD).catch((e) => setErr(e.message));
  }, []);

  if (err) return <p style={{ color: STATUS.critical }}>Could not load operational data: {err}</p>;
  if (!d) return <p style={{ color: INK_SOFT }}>Loading…</p>;

  const { state, scorecard, leaderboard, coverage, per_season } = d;
  const live = state[state.length - 1];
  const band = driftBand(live.drift_z);
  const beatsTrend = scorecard.forecast.rmse < scorecard.trend.rmse;

  // Forecast vs actual, with the interval drawn as an error bar.
  const fcData = state.map((s) => ({
    season: s.season.replace('20', '').replace('-20', '-'),
    forecast: s.forecast, actual: s.actual,
    err90: [s.forecast - s.lo90, s.hi90 - s.forecast],
    drift_z: s.drift_z, error: s.error, covered: s.covered, full: s.season,
  }));

  // Correction stack: what each stage moved, for the live season.
  const stack = [
    { stage: 'Trend', value: live.trend, delta: null },
    { stage: 'Forecast', value: live.forecast, delta: live.forecast - live.trend },
  ];

  return (
    <div>
      {/* ---- headline ------------------------------------------------- */}
      <Card
        title={`State forecast — ${live.season}`}
        subtitle="Issued 15 January. Coherent by construction: district rows sum to this state row."
      >
        <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap', marginBottom: 14 }}>
          <Stat label="Forecast yield" value={t3(live.forecast)} unit=" t/ha"
                hint={`${live.districts} districts`} />
          <Stat label="90% interval" value={`${t3(live.lo90)} – ${t3(live.hi90)}`} unit=""
                hint={`±${t3(live.halfwidth90)} t/ha`} />
          <Stat label="Long-term trend" value={t3(live.trend)} unit=" t/ha"
                hint={`forecast is ${sgn(live.forecast - live.trend)} vs trend`} />
          <Stat label="Feature drift" value={live.drift_z.toFixed(2)} unit=" mean |z|"
                tone={band.color} hint={`interval widened ×${live.band_x.toFixed(2)}`} />
        </div>
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          <Badge color={band.color} icon={band.icon}>{band.label}</Badge>
          {live.withheld
            ? <Badge color={STATUS.critical} icon="■">forecast withheld — OOD gate fired</Badge>
            : <Badge color={STATUS.good} icon="●">gate not triggered</Badge>}
        </div>
      </Card>

      {/* ---- the honest headline -------------------------------------- */}
      <Card
        title="Validation against published DES yields"
        subtitle="The only external check this system has. Three seasons."
        note={
          <>
            <strong>Read this before using the forecast.</strong> Over these three seasons the
            long-term trend alone is more accurate than the model
            (RMSE {scorecard.trend.rmse.toFixed(4)} vs {scorecard.forecast.rmse.toFixed(4)} t/ha).
            The model over-predicts every season (bias {sgn(scorecard.forecast.bias)} t/ha).
            Three seasons is far too few to rank two methods, and the model is validated on 18
            seasons of leave-one-year-out resampling where it does beat the trend — but on the
            evidence available from live operation, the trend is the stronger baseline and the
            forecast should be read alongside it, not instead of it.
          </>
        }
      >
        <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap', marginBottom: 16 }}>
          <Stat label="Forecast RMSE" value={scorecard.forecast.rmse.toFixed(4)} unit=" t/ha"
                tone={beatsTrend ? STATUS.good : STATUS.serious} hint={`bias ${sgn(scorecard.forecast.bias)}`} />
          <Stat label="Trend-only RMSE" value={scorecard.trend.rmse.toFixed(4)} unit=" t/ha"
                tone={beatsTrend ? undefined : STATUS.good} hint={`bias ${sgn(scorecard.trend.bias)}`} />
          <Stat label="Interval coverage" value={`${scorecard.covered}/${scorecard.forecast.n}`} unit=""
                tone={STATUS.good} hint="actual fell inside the 90% band" />
        </div>

        <ResponsiveContainer width="100%" height={260}>
          <BarChart data={fcData} margin={{ top: 8, right: 16, bottom: 4, left: 0 }} barGap={2}>
            <CartesianGrid stroke={GRID} vertical={false} />
            <XAxis dataKey="season" {...AX} />
            <YAxis domain={[2.6, 3.6]} {...AX} label={{
              value: 't/ha', angle: -90, position: 'insideLeft', fill: INK_SOFT, fontSize: 12 }} />
            <Tooltip {...TIP} formatter={(v, n) => [typeof v === 'number' ? `${v.toFixed(3)} t/ha` : v, n]} />
            <Legend wrapperStyle={{ fontSize: 12 }} />
            <Bar dataKey="forecast" name="Model forecast" fill={SERIES[0]} radius={[4, 4, 0, 0]} maxBarSize={46}>
              <ErrorBar dataKey="err90" width={6} strokeWidth={1.5} stroke={INK_SOFT} direction="y" />
            </Bar>
            <Bar dataKey="actual" name="DES actual" fill={SERIES[2]} radius={[4, 4, 0, 0]} maxBarSize={46} />
          </BarChart>
        </ResponsiveContainer>

        <Table
          caption="Error is forecast minus actual; positive means over-prediction."
          cols={[
            { k: 'full', label: 'Season' },
            { k: 'forecast', label: 'Forecast', num: true, fmt: t3 },
            { k: 'actual', label: 'DES actual', num: true, fmt: t3 },
            { k: 'error', label: 'Error', num: true, fmt: sgn },
            { k: 'drift_z', label: 'Drift |z|', num: true, fmt: (v) => v.toFixed(2) },
            { k: 'covered', label: 'In 90% band', fmt: (v) => (v ? 'yes' : 'no') },
          ]}
          rows={fcData}
        />
      </Card>

      {/* ---- correction stack ----------------------------------------- */}
      <Card
        title="Correction stack"
        subtitle={`How ${live.season} moves from the raw trend to the published figure.`}
        note="The model's contribution is the gap between the two bars. A small gap means the forecast is close to a straight-line extrapolation; a large gap means the satellite signal is driving the result."
      >
        <ResponsiveContainer width="100%" height={180}>
          <BarChart data={stack} layout="vertical" margin={{ top: 4, right: 60, bottom: 4, left: 60 }}>
            <CartesianGrid stroke={GRID} horizontal={false} />
            <XAxis type="number" domain={[2.9, 3.4]} {...AX} />
            <YAxis type="category" dataKey="stage" width={70} {...AX} />
            <Tooltip {...TIP} formatter={(v) => [`${v.toFixed(3)} t/ha`, 'yield']} />
            <ReferenceLine x={live.actual ?? undefined} stroke={STATUS.critical} strokeDasharray="4 3"
              label={{ value: live.actual ? `actual ${t3(live.actual)}` : '', position: 'top',
                       fill: STATUS.critical, fontSize: 11 }} />
            <Bar dataKey="value" radius={[0, 4, 4, 0]} maxBarSize={34}>
              {stack.map((s, i) => <Cell key={i} fill={i === 0 ? SERIES[3] : SERIES[0]} />)}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
        <Table
          cols={[
            { k: 'stage', label: 'Stage' },
            { k: 'value', label: 'Yield (t/ha)', num: true, fmt: t3 },
            { k: 'delta', label: 'Change', num: true, fmt: (v) => (v == null ? 'baseline' : sgn(v)) },
          ]}
          rows={stack}
        />
      </Card>

      {/* ---- leaderboard ---------------------------------------------- */}
      <Card
        title="Model comparison (18-season leave-one-year-out)"
        subtitle="Anomaly R² after removing each district's own trend. Higher is better; 0 means no better than the trend."
        note={<>Coherent means district forecasts sum exactly to the state figure — a requirement for official
          statistics. <strong>top_down</strong> is deployed: it is the only option that is both coherent and
          positive at state scale. Measured ceiling for district anomaly R² is {d.ceiling}; {d.note_ceiling}</>}
      >
        <ResponsiveContainer width="100%" height={230}>
          <BarChart data={leaderboard} margin={{ top: 8, right: 16, bottom: 4, left: 0 }}>
            <CartesianGrid stroke={GRID} vertical={false} />
            <XAxis dataKey="forecast" {...AX} />
            <YAxis domain={[-0.06, 0.26]} {...AX} />
            <Tooltip {...TIP} formatter={(v, n) => [v.toFixed(4), n === 'r2_district' ? 'R² district' : 'R² state']} />
            <Legend wrapperStyle={{ fontSize: 12 }} />
            <ReferenceLine y={0} stroke={AXIS} />
            <ReferenceLine y={d.ceiling} stroke={INK_SOFT} strokeDasharray="4 3"
              label={{ value: `ceiling ${d.ceiling}`, position: 'right', fill: INK_SOFT, fontSize: 11 }} />
            <Bar dataKey="r2_district" name="R² district" fill={SERIES[0]} radius={[4, 4, 0, 0]} maxBarSize={30} />
            <Bar dataKey="r2_state" name="R² state" fill={SERIES[1]} radius={[4, 4, 0, 0]} maxBarSize={30} />
          </BarChart>
        </ResponsiveContainer>
        <Table
          cols={[
            { k: 'forecast', label: 'Model', fmt: (v, r) => (r.deployed ? `${v}  (deployed)` : v) },
            { k: 'r2_district', label: 'R² district', num: true, fmt: (v) => v.toFixed(4) },
            { k: 'r2_state', label: 'R² state', num: true, fmt: (v) => v.toFixed(4) },
            { k: 'coherent', label: 'Coherent', fmt: (v) => (v ? 'yes' : 'no') },
          ]}
          rows={leaderboard}
        />
      </Card>

      {/* ---- interval calibration ------------------------------------- */}
      <Card
        title="Interval calibration by district size"
        subtitle="Mondrian conformal bands: each size group gets its own width, calibrated on 18 seasons."
        note="A well-calibrated 80% band contains the truth about 80% of the time. All four groups land within a few points of target, so the intervals mean what they say. Small districts need a wider band because their yields are noisier."
      >
        <ResponsiveContainer width="100%" height={210}>
          <BarChart data={coverage} margin={{ top: 8, right: 16, bottom: 4, left: 0 }}>
            <CartesianGrid stroke={GRID} vertical={false} />
            <XAxis dataKey="bin" {...AX} />
            <YAxis domain={[0, 100]} {...AX} label={{
              value: '% covered', angle: -90, position: 'insideLeft', fill: INK_SOFT, fontSize: 12 }} />
            <Tooltip {...TIP} formatter={(v, n) => [n === 'covered_pct' ? `${v}%` : v, n]} />
            <ReferenceLine y={80} stroke={STATUS.good} strokeDasharray="4 3"
              label={{ value: 'target 80%', position: 'right', fill: INK_SOFT, fontSize: 11 }} />
            <Bar dataKey="covered_pct" name="covered" fill={SERIES[2]} radius={[4, 4, 0, 0]} maxBarSize={48} />
          </BarChart>
        </ResponsiveContainer>
        <Table
          cols={[
            { k: 'bin', label: 'Size group' },
            { k: 'n', label: 'n', num: true },
            { k: 'median_area_ha', label: 'Median area (ha)', num: true, fmt: (v) => v.toLocaleString() },
            { k: 'half_width', label: '± half-width', num: true, fmt: t3 },
            { k: 'covered_pct', label: 'Covered %', num: true, fmt: (v) => `${v}%` },
          ]}
          rows={coverage}
        />
      </Card>

      {/* ---- per-season skill ----------------------------------------- */}
      <Card
        title="Per-season error, 18 held-out seasons"
        subtitle="Each season predicted by a model that never saw it. Lower is better."
        note="Where the deployed line sits below the trend line, the satellite signal added skill that season. Seasons where it sits above are the ones that justify showing the trend alongside the forecast."
      >
        <ResponsiveContainer width="100%" height={240}>
          <LineChart data={per_season} margin={{ top: 8, right: 56, bottom: 4, left: 0 }}>
            <CartesianGrid stroke={GRID} vertical={false} />
            <XAxis dataKey="season" {...AX} angle={-40} textAnchor="end" height={64} interval={0} />
            <YAxis {...AX} label={{ value: 'RMSE t/ha', angle: -90, position: 'insideLeft', fill: INK_SOFT, fontSize: 12 }} />
            <Tooltip {...TIP} formatter={(v, n) => [v.toFixed(4), n]} />
            <Legend wrapperStyle={{ fontSize: 12 }} />
            <Line type="monotone" dataKey="Trend" stroke={SERIES[3]} strokeWidth={2} dot={false} />
            <Line type="monotone" dataKey="top_down" name="top_down (deployed)" stroke={SERIES[0]} strokeWidth={2} dot={{ r: 2.5 }} />
          </LineChart>
        </ResponsiveContainer>
        <Table
          cols={[
            { k: 'season', label: 'Season' },
            { k: 'n', label: 'Districts', num: true },
            { k: 'Trend', label: 'Trend RMSE', num: true, fmt: (v) => (v ?? 0).toFixed(4) },
            { k: 'top_down', label: 'Deployed RMSE', num: true, fmt: (v) => (v ?? 0).toFixed(4) },
          ]}
          rows={per_season}
        />
      </Card>

      {/* ---- limitations ---------------------------------------------- */}
      <Card title="Known limitations" subtitle="Stated plainly, because they bound how this forecast should be used.">
        <ul style={{ margin: 0, paddingLeft: 20, fontSize: 13, color: INK, lineHeight: 1.75 }}>
          <li><strong>The trend currently beats the model on live seasons.</strong> Three seasons only; the model wins on 18-season resampling. Read both figures together.</li>
          <li><strong>A measured ceiling of ~{d.ceiling} anomaly R² exists.</strong> 23.7% of district anomaly variance is a shared seasonal shock a satellite can see; 76.3% is district-specific and is not visible from orbit.</li>
          <li><strong>Yield labels are derived arithmetic</strong> (production ÷ area), so crop-cutting sampling error enters the target directly and cannot be modelled away.</li>
          <li><strong>The forecast is issued before the yield is set.</strong> Anthesis and grain fill happen after 15 January; February–March heat is the largest single unmeasured driver.</li>
          <li><strong>Drift is a season-level signal.</strong> Every district in a season shares one drift score, so it flags an unusual year, not an unusual district.</li>
          <li><strong>Sown area is held fixed</strong> at the last published season for unlabelled years, because area is not predictable from satellite data before 15 January.</li>
        </ul>
      </Card>
    </div>
  );
}
