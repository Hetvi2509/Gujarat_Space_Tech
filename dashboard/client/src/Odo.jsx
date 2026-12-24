import { useEffect, useState } from 'react';

// Odometer: each digit is a 0-9 column that slides to its value after mount.
export default function Odo({ text, base = 300 }) {
  const [go, setGo] = useState(false);
  useEffect(() => { const t = setTimeout(() => setGo(true), 80); return () => clearTimeout(t); }, []);
  return (
    <span className="odo">
      {String(text).split('').map((ch, i) => /\d/.test(ch)
        ? <span className="od" key={i}>
            <span style={{ display: 'block', transform: `translateY(${go ? -ch : 0}em)`,
              transition: `transform 1.8s cubic-bezier(.16,1,.3,1) ${base + i * 110}ms` }}>
              {[0,1,2,3,4,5,6,7,8,9].map((n) => <i key={n}>{n}</i>)}
            </span>
          </span>
        : <span key={i}>{ch}</span>)}
    </span>
  );
}
