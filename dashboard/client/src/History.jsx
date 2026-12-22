import { useEffect, useState } from 'react';
import {
  ComposedChart, Line, Area, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, ReferenceLine,
} from 'recharts';
import { INK_MUTED, BORDER } from './theme.js';

const GREEN = '#14543f';
const BAND = '#b4d7c7';

export default function History({ district }) {
  const [rows, setRows] = useState([]);

  useEffect(() => {
    if (!district) return setRows([]);
    fetch(`/api/district/${encodeURIComponent(district)}`)
      .then((r) => r.json())
      .then((d) => setRows(Array.isArray(d) ? d : []))
      .catch(() => setRows([]));
  }, [district]);

  if (!district) {
    return <p className="sub">Select a district on the map or in the table to see its history.</p>;
  }
  if (!rows.length) return <p className="sub">Loading…</p>;

  const firstForecast = rows.find((r) => r.kind === 'forecast')?.season;
  const iFirst = rows.findIndex((r) => r.kind === 'forecast');
  const short = (s) => s.slice(2, 4) + '-' + s.slice(7, 9);
  const data = rows.map((r, i) => ({
    season: short(r.season),
    yield: r.yield_t_ha,
    // Anchor the band on the last observed point so the shaded area is continuous
    // rather than starting as a detached blob at the first forecast year.
    band: r.lo80 != null
      ? [r.lo80, r.hi80]
      : (iFirst > 0 && i === iFirst - 1 ? [r.yield_t_ha, r.yield_t_ha] : null),
  }));

  return (
    <>
      <ResponsiveContainer width="100%" height={260}>
        <ComposedChart data={data} margin={{ top: 6, right: 22, bottom: 0, left: -18 }}>
          <CartesianGrid stroke={BORDER} vertical={false} />
          <XAxis dataKey="season" tick={{ fontSize: 10, fill: INK_MUTED }}
                 axisLine={{ stroke: BORDER }} tickLine={false} interval={1} />
          <YAxis tick={{ fontSize: 11, fill: INK_MUTED }} axisLine={false} tickLine={false}
                 width={46} domain={['auto', 'auto']} />
          <Tooltip
            contentStyle={{ fontSize: 12, borderRadius: 8, border: `1px solid ${BORDER}` }}
            formatter={(v, n) => (n === 'band'
              ? [`${v[0].toFixed(2)} - ${v[1].toFixed(2)}`, '80% interval']
              : [`${Number(v).toFixed(2)} t/ha`, 'yield'])}
          />
          <Area dataKey="band" stroke="none" fill={BAND} fillOpacity={0.45}
                connectNulls={false} isAnimationActive={false} />
          {firstForecast && (
            <ReferenceLine
              x={short(firstForecast)}
              stroke={INK_MUTED} strokeDasharray="3 3"
              label={{ value: 'forecast', fontSize: 10, fill: INK_MUTED, position: 'insideTopRight' }}
            />
          )}
          <Line type="monotone" dataKey="yield" stroke={GREEN} strokeWidth={2}
                dot={{ r: 2.5, fill: GREEN, stroke: '#fff', strokeWidth: 1 }}
                isAnimationActive={false} connectNulls />
        </ComposedChart>
      </ResponsiveContainer>
      <p className="sub" style={{ marginTop: 8 }}>
        Observed to 2022-23, forecast from 2023-24. Shaded band is the 80% prediction interval.
      </p>
    </>
  );
}
