import { useEffect, useMemo, useState } from 'react';
import Map from './Map.jsx';
import History from './History.jsx';
import Metrics from './Metrics.jsx';
import Operational from './Operational.jsx';
import Context from './Context.jsx';
import Odo from './Odo.jsx';
import Wheat from './Wheat.jsx';
import { DIVERGING, SEQUENTIAL, CHANGE_LABELS, YIELD_LABELS } from './theme.js';

const f2 = (v) => (v == null ? '--' : v.toFixed(2));
const sign = (v) => (v == null ? '--' : (v >= 0 ? '+' : '') + v.toFixed(2));

export default function App() {
  const [geo, setGeo] = useState(null);
  const [seasons, setSeasons] = useState([]);
  const [season, setSeason] = useState('');
  const [payload, setPayload] = useState(null);
  const [mode, setMode] = useState('change');
  const [selected, setSelected] = useState(null);
  const [sort, setSort] = useState('delta');
  const [tab, setTab] = useState('map');
  const [err, setErr] = useState(null);

  useEffect(() => { fetch('/districts.geojson').then((r) => r.json()).then(setGeo).catch(() => {}); }, []);

  useEffect(() => {
    fetch('/api/seasons')
      .then((r) => r.json())
      .then((s) => { setSeasons(s); setSeason(s[s.length - 1]); })
      .catch(() => setErr('Cannot reach the API. Is the server running on port 4000?'));
  }, []);

  useEffect(() => {
    if (!season) return;
    fetch(`/api/season/${season}`).then((r) => r.json()).then(setPayload).catch(() => {});
  }, [season]);

  const byDistrict = useMemo(
    () => Object.fromEntries((payload?.districts ?? []).map((d) => [d.district, d])),
    [payload]
  );

  const rows = useMemo(() => {
    const r = [...(payload?.districts ?? [])];
    r.sort((a, b) => (sort === 'district'
      ? a.district.localeCompare(b.district)
      : (b[sort] ?? -Infinity) - (a[sort] ?? -Infinity)));
    return r;
  }, [payload, sort]);

  const stats = useMemo(() => {
    const ds = payload?.districts ?? [];
    const withArea = ds.filter((d) => d.area_ha && d.yield_t_ha != null);
    const totalArea = withArea.reduce((s, d) => s + d.area_ha, 0);
    const wmean = totalArea
      ? withArea.reduce((s, d) => s + d.yield_t_ha * d.area_ha, 0) / totalArea : null;
    const deltas = ds.map((d) => d.delta).filter((v) => v != null);
    return {
      wmean,
      up: deltas.filter((v) => v > 0.1).length,
      down: deltas.filter((v) => v < -0.1).length,
      n: ds.length,
      isForecast: ds.some((d) => d.kind === 'forecast'),
      oneSided: deltas.length > 0 && (deltas.every((v) => v >= -0.1) || deltas.every((v) => v <= 0.1)),
    };
  }, [payload]);

  const missing = useMemo(() => {
    if (!geo || !payload) return [];
    return geo.features
      .map((f) => f.properties.district)
      .filter((d) => !byDistrict[d])
      .sort();
  }, [geo, payload, byDistrict]);

  const ramp = mode === 'change' ? DIVERGING : SEQUENTIAL;
  const labels = mode === 'change' ? CHANGE_LABELS : YIELD_LABELS;

  return (
    <div className="app">
      <header>
        <Wheat />
        <h1>Gujarat wheat yield — district forecasts</h1>
        <p>
          Mid-season forecasts issued 15 January, compared with the previous season.
          Observed yields to 2022-23; 2023-24 onward are model forecasts.
        </p>
      </header>

      <div className="seg" style={{ width: 'fit-content', marginBottom: 16 }}>
        <button aria-pressed={tab === 'map'} onClick={() => setTab('map')}>Forecast map</button>
        <button aria-pressed={tab === 'operational'} onClick={() => setTab('operational')}>
          Operational forecast
        </button>
        <button aria-pressed={tab === 'context'} onClick={() => setTab('context')}>
          Diagnostics
        </button>
        <button aria-pressed={tab === 'metrics'} onClick={() => setTab('metrics')}>
          Model accuracy
        </button>
      </div>

      {err && <div className="notice">{err}</div>}

      {tab === 'operational' && <Operational />}
      {tab === 'context' && <Context />}
      {tab === 'metrics' && <Metrics />}

      {tab === 'map' && <>
      {payload && stats.isForecast && (
        <div className="notice">
          <b>{season} is a forecast.</b> Where the previous season is also a forecast, the
          comparison is forecast-vs-forecast, not against observed yield. Only 2023-24 is
          compared against an observed season (2022-23).
        </div>
      )}

      <div className="filters">
        <label>
          Season
          <select value={season} onChange={(e) => setSeason(e.target.value)}>
            {seasons.map((s) => <option key={s} value={s}>{s}</option>)}
          </select>
        </label>
        <label>
          Colour by
          <div className="seg">
            <button aria-pressed={mode === 'change'} onClick={() => setMode('change')}>
              Change vs previous
            </button>
            <button aria-pressed={mode === 'level'} onClick={() => setMode('level')}>
              Yield level
            </button>
          </div>
        </label>
        {selected && (
          <button onClick={() => setSelected(null)}>Clear selection ({selected})</button>
        )}
      </div>

      <div className="stat-row">
        <div className="stat rise">
          <div className="label">Area-weighted yield</div>
          <div className="value"><Odo key={f2(stats.wmean)} text={f2(stats.wmean)} /> <span style={{ fontSize: 13 }}>t/ha</span></div>
          <div className="note">{season} {stats.isForecast ? '(forecast)' : '(observed)'}</div>
        </div>
        <div className="stat rise">
          <div className="label">Districts up</div>
          <div className="value"><Odo key={stats.up} text={stats.up} base={450} /></div>
          <div className="note">more than +0.10 t/ha vs {payload?.prevSeason ?? '--'}</div>
        </div>
        <div className="stat rise">
          <div className="label">Districts down</div>
          <div className="value"><Odo key={stats.down} text={stats.down} base={600} /></div>
          <div className="note">more than -0.10 t/ha vs {payload?.prevSeason ?? '--'}</div>
        </div>
        <div className="stat rise">
          <div className="label">Districts covered</div>
          <div className="value"><Odo key={stats.n} text={stats.n} base={750} /></div>
          <div className="note">of 33 in Gujarat</div>
        </div>
      </div>

      <div className="grid">
        <div className="card rise">
          <h2>
            {mode === 'change'
              ? `Change from ${payload?.prevSeason ?? ''} to ${season}`
              : `Yield level, ${season}`}
          </h2>
          <p className="sub">
            Click a district to see its full history.
            {mode === 'change' && stats.oneSided &&
              ' Every district moves the same way this season, so only one side of the scale is in use.'}
          </p>
          <Map
            geo={geo} byDistrict={byDistrict} mode={mode} season={season}
            prevSeason={payload?.prevSeason} selected={selected} onSelect={setSelected}
          />
          {missing.length > 0 && (
            <p className="sub" style={{ marginTop: 10 }}>
              Grey, unlabelled: {missing.join(', ')} — under 1,000 ha of wheat, so the
              reported yield is too noisy to model and these are excluded.
            </p>
          )}
          <div className="legend">
            {ramp.map((c, i) => (
              <div className="legend-row" key={c}>
                <span className="swatch" style={{ background: c }} />
                <span>{labels[i]}{mode === 'change' ? ' t/ha' : ''}</span>
              </div>
            ))}
          </div>
        </div>

        <div>
          <div className="card rise" style={{ marginBottom: 18 }}>
            <h2>{selected ?? 'District history'}</h2>
            <History district={selected} />
          </div>

          <div className="card rise">
            <h2>All districts</h2>
            <p className="sub">
              The same numbers as the map, so nothing depends on colour alone.
              Click a column heading to sort.
            </p>
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    <th onClick={() => setSort('district')}>District</th>
                    <th onClick={() => setSort('prev_yield')}>{payload?.prevSeason ?? 'prev'}</th>
                    <th onClick={() => setSort('yield_t_ha')}>{season}</th>
                    <th onClick={() => setSort('delta')}>Change</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((d) => (
                    <tr key={d.district} aria-selected={selected === d.district}
                        onClick={() => setSelected(d.district)}>
                      <td>
                        {d.district}
                        {d.kind === 'forecast' && <span className="badge">fc</span>}
                      </td>
                      <td>{f2(d.prev_yield)}</td>
                      <td>{f2(d.yield_t_ha)}</td>
                      <td>{sign(d.delta)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
      </>}
    </div>
  );
}
