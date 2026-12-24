import { useEffect, useState } from 'react';
import {
  BarChart, Bar, Cell, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
} from 'recharts';
import { INK_MUTED, BORDER } from './theme.js';

const GREEN = '#2f7a44';
const GOLD = '#e0a526';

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

  const short = (s) => s.slice(2, 4) + '-' + s.slice(7, 9);
  const last = rows.length - 1;
  const data = rows.map((r, i) => ({
    season: short(r.season),
    yield: r.yield_t_ha,
    fill: r.kind !== 'forecast' ? GREEN : i === last ? GOLD : 'url(#hatch)',
    band: r.lo80 != null ? `${r.lo80.toFixed(2)} - ${r.hi80.toFixed(2)}` : null,
  }));

  return (
    <>
      <ResponsiveContainer width="100%" height={260}>
        <BarChart data={data} margin={{ top: 6, right: 6, bottom: 0, left: -18 }}>
          <defs>
            <pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
              <rect width="6" height="6" fill="#6e5522" /><rect width="3" height="6" fill="#d9a93a" />
            </pattern>
          </defs>
          <CartesianGrid stroke={BORDER} vertical={false} />
          <XAxis dataKey="season" tick={{ fontSize: 10, fill: INK_MUTED }}
                 axisLine={{ stroke: BORDER }} tickLine={false} interval={1} />
          <YAxis tick={{ fontSize: 11, fill: INK_MUTED }} axisLine={false} tickLine={false} width={46} />
          <Tooltip
            cursor={{ fill: 'rgba(183,121,31,.08)' }}
            contentStyle={{ fontSize: 12, borderRadius: 8, border: `1px solid ${BORDER}` }}
            formatter={(v, n, { payload }) => [`${Number(v).toFixed(2)} t/ha`
              + (payload.band ? ` (80%: ${payload.band})` : ''), 'yield']}
          />
          {/* grow from the baseline on load / district change */}
          <Bar dataKey="yield" radius={[2, 2, 0, 0]} animationDuration={900} animationEasing="ease-out">
            {data.map((d, i) => <Cell key={i} fill={d.fill} />)}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
      <div className="legend">
        <span className="legend-row"><span className="swatch" style={{ background: GREEN }} />observed</span>
        <span className="legend-row"><span className="swatch" style={{ background: 'repeating-linear-gradient(45deg,#d9a93a 0 2px,#6e5522 2px 4px)' }} />forecast</span>
        <span className="legend-row"><span className="swatch" style={{ background: GOLD }} />latest season</span>
      </div>
      <p className="sub" style={{ marginTop: 8 }}>
        Observed to 2022-23, forecast from 2023-24. Hover a bar for the 80% prediction interval.
      </p>
    </>
  );
}
