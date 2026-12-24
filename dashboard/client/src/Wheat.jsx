import { useMemo } from 'react';

// Swaying wheat field behind the page header (seeded, so it is stable across renders).
const LAYERS = [
  { n: 72, lo: 35, hi: 68, ear: '#9bb86a', stem: '#b9c98f', sc: .62, sw: 1.4, d: [5.5, 8.5] },
  { n: 60, lo: 40, hi: 70, ear: '#d6b24a', stem: '#c9b36a', sc: .9, sw: 1.8, d: [4.5, 7] },
  { n: 40, lo: 45, hi: 68, ear: '#e0a526', stem: '#b8923a', sc: 1.2, sw: 2.4, d: [3.8, 5.8] },
];
export default function Wheat() {
  const field = useMemo(() => {
    let s = 11; const r = () => { s = (s * 16807) % 2147483647; return (s - 1) / 2147483646; };
    return LAYERS.flatMap((L) => Array.from({ length: L.n }, (_, i) => {
      const h = L.lo + r() * (L.hi - L.lo);
      return { L, h, x: (i + r() * .8) * 1440 / L.n - 8, dur: L.d[0] + r() * (L.d[1] - L.d[0]), del: -r() * 6 };
    }));
  }, []);
  return (
    <svg className="wheat" viewBox="0 185 1440 135" preserveAspectRatio="xMidYMax slice" aria-hidden="true">
      <defs><symbol id="ear" viewBox="0 0 30 54">
        <ellipse cx="15" cy="6" rx="3.4" ry="6" />
        {[16, 27, 38].flatMap((y) => [[9, -24], [21, 24]].map(([x, a]) =>
          <ellipse key={x + '' + y} cx={x} cy={y} rx="3.6" ry="6.4" transform={`rotate(${a} ${x} ${y})`} />))}
        <rect x="14" y="40" width="2" height="14" />
      </symbol></defs>
      <circle cx="1130" cy="230" r="120" fill="#f6e7b4" opacity=".6" />
      {field.map(({ L, h, x, dur, del }, i) => (
        <g key={i} transform={`translate(${x} 320)`}>
          <g style={{ transformBox: 'fill-box', transformOrigin: '50% 100%',
            animation: `hsway ${dur}s ease-in-out ${del}s infinite alternate` }}>
            <line x1="0" y1="0" x2="0" y2={-h} stroke={L.stem} strokeWidth={L.sw} />
            <use href="#ear" x={-15 * L.sc} y={-h - 54 * L.sc + 8} width={30 * L.sc} height={54 * L.sc} fill={L.ear} />
          </g>
        </g>
      ))}
    </svg>
  );
}
