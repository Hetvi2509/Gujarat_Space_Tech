import { useMemo } from 'react';
import { changeColor, yieldColor, NO_DATA, INK } from './theme.js';

// Tile map: one hexagon per district, [col, row] roughly where it sits in Gujarat.
const POS = {
  Kachchh: [1, 0], 'Banas Kantha': [4, 0], Patan: [3, 1], Mahesana: [4, 1], 'Sabar Kantha': [5, 1],
  Aravalli: [6, 1], Morbi: [1, 2], Surendranagar: [2, 2], Ahmadabad: [3, 2], Gandhinagar: [4, 2],
  Kheda: [5, 2], Mahisagar: [6, 2], Dahod: [7, 2], 'Devbhumi Dwarka': [0, 3], Jamnagar: [1, 3],
  Rajkot: [2, 3], Botad: [3, 3], Anand: [4, 3], Vadodara: [5, 3], 'Panch Mahals': [6, 3],
  Porbandar: [0, 4], Junagadh: [1, 4], Amreli: [2, 4], Bhavnagar: [3, 4], Bharuch: [4, 4],
  Narmada: [5, 4], 'Chhota Udaipur': [6, 4], 'Gir Somnath': [1, 5], Surat: [4, 5], Tapi: [5, 5],
  Navsari: [4, 6], Dang: [5, 6], Valsad: [4, 7],
};
const WAVE = 'M0 548' + ' q12 -8 24 0 t24 0'.repeat(13);
const SHORT = (n) => n.slice(0, 3).toUpperCase();
const f2 = (v) => (v == null ? '--' : v.toFixed(2));
const sg = (v) => (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(2);

export default function Map({ byDistrict, mode, selected, onSelect }) {
  const range = useMemo(() => {
    const vs = Object.values(byDistrict).map((d) => d.yield_t_ha).filter((v) => v != null);
    return vs.length ? [Math.min(...vs), Math.max(...vs)] : [0, 1];
  }, [byDistrict]);

  return (
    <svg className="hex" viewBox="0 0 680 590" role="img" aria-label="Tile map of Gujarat districts">
      <g aria-hidden="true">
        <text x="26" y="520" fontSize="11" letterSpacing="2" fill="#2f7c9c">ARABIAN SEA</text>
        <g style={{ animation: 'wave 7s linear infinite' }}><path d={WAVE} fill="none" stroke="#7fb6cc" strokeWidth="1.5" /></g>
        <g style={{ animation: 'wave 9s linear infinite' }}><path d={WAVE.replace('548', '568')} fill="none" stroke="#a9d0df" strokeWidth="1.5" /></g>
      </g>
      {Object.entries(POS).map(([name, [c, r]], k) => {
        const d = byDistrict[name];
        const has = d && d.yield_t_ha != null;
        const fill = !has ? 'none'
          : mode === 'change' ? changeColor(d.delta) : yieldColor(d.yield_t_ha, range[0], range[1]);
        const dark = has && /^#(?:[0-7])/.test(fill) && !['#7db04a', '#e8893f'].includes(fill);
        const tc = dark ? '#fff' : INK;
        const isSel = selected === name;
        return (
          <g key={name} className="t" transform={`translate(${44 + c * 78 + (r % 2) * 39} ${52 + r * 67})`}
             onClick={() => onSelect(name)}>
            <title>{has ? `${name}: ${f2(d.yield_t_ha)} t/ha${d.delta != null ? ` (${sg(d.delta)})` : ''}` : `${name}: no data`}</title>
            <g style={{ transformBox: 'fill-box', transformOrigin: '50% 50%', animation: `pop .55s cubic-bezier(.3,1.4,.5,1) ${200 + (7 - r) * 70 + c * 25}ms backwards` }}>
            <polygon points="0,-43 37.2,-21.5 37.2,21.5 0,43 -37.2,21.5 -37.2,-21.5"
              fill={fill === 'none' ? NO_DATA : fill} fillOpacity={has ? 1 : 0.5}
              stroke={isSel ? INK : has ? '#fff' : '#c9c1a8'} strokeWidth={isSel ? 3 : 1.5}
              strokeDasharray={has ? '0' : '4 3'} />
            <text y="-4" textAnchor="middle" fontSize="10" fill={tc} opacity=".8">{SHORT(name)}</text>
            <text y="13" textAnchor="middle" fontSize="12.5" fontWeight="700" fill={tc}>
              {!has ? 'n/a' : mode === 'change' ? sg(d.delta) : f2(d.yield_t_ha)}
            </text>
            </g>
          </g>
        );
      })}
    </svg>
  );
}
