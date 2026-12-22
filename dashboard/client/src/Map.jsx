import { useEffect, useMemo, useRef } from 'react';
import { MapContainer, GeoJSON } from 'react-leaflet';
import 'leaflet/dist/leaflet.css';
import { changeColor, yieldColor, NO_DATA, SURFACE } from './theme.js';

const f2 = (v) => (v == null ? '--' : v.toFixed(2));

export default function Map({ geo, byDistrict, mode, season, prevSeason, selected, onSelect }) {
  const ref = useRef(null);

  const range = useMemo(() => {
    const vs = Object.values(byDistrict).map((d) => d.yield_t_ha).filter((v) => v != null);
    return vs.length ? [Math.min(...vs), Math.max(...vs)] : [0, 1];
  }, [byDistrict]);

  const style = (feature) => {
    const d = byDistrict[feature.properties.district];
    const fill = !d
      ? NO_DATA
      : mode === 'change'
        ? changeColor(d.delta)
        : yieldColor(d.yield_t_ha, range[0], range[1]);
    const isSel = selected === feature.properties.district;
    return {
      fillColor: fill,
      fillOpacity: 0.92,
      // 2px surface gap between adjacent fills so shapes stay separable.
      color: isSel ? '#1c1917' : SURFACE,
      weight: isSel ? 2.5 : 2,
    };
  };

  const onEach = (feature, layer) => {
    const name = feature.properties.district;
    const d = byDistrict[name];
    const body = !d
      ? '<span class="muted">no data</span>'
      : mode === 'change'
        ? `${prevSeason}: <b style="display:inline">${f2(d.prev_yield)}</b> t/ha<br/>` +
          `${season}: <b style="display:inline">${f2(d.yield_t_ha)}</b> t/ha<br/>` +
          `change: <b style="display:inline">${d.delta >= 0 ? '+' : ''}${f2(d.delta)}</b> t/ha ` +
          `(${d.delta_pct >= 0 ? '+' : ''}${f2(d.delta_pct)}%)`
        : `${season}: <b style="display:inline">${f2(d.yield_t_ha)}</b> t/ha` +
          (d.kind === 'forecast' && d.lo80 != null
            ? `<br/><span class="muted">80% interval ${f2(d.lo80)} - ${f2(d.hi80)}</span>`
            : '');
    const tag = d?.kind === 'forecast' ? ' <span class="muted">(forecast)</span>' : '';
    layer.bindTooltip(`<div class="tip"><b>${name}${tag}</b>${body}</div>`, { sticky: true });
    layer.on('click', () => onSelect(name));
  };

  // Re-style and re-bind when the data or mode changes.
  useEffect(() => {
    if (ref.current) {
      ref.current.eachLayer((l) => l.unbindTooltip());
      ref.current.setStyle(style);
      ref.current.eachLayer((l) => onEach(l.feature, l));
    }
  }, [byDistrict, mode, selected, season, prevSeason]);

  if (!geo) return <div className="map" />;

  return (
    <MapContainer
      className="map"
      center={[22.6, 71.5]}
      zoom={7}
      scrollWheelZoom
      attributionControl={false}
    >
      <GeoJSON ref={ref} data={geo} style={style} onEachFeature={onEach} />
    </MapContainer>
  );
}
