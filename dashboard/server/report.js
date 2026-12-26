/**
 * Builds one analysis report from the stored model outputs, then writes it as CSV or PDF.
 * Nothing is re-run here: figures are the ones the pipeline last published.
 */
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import PDFDocument from 'pdfkit';
import { allSeasons, findBySeasons, metrics } from './store.js';

const LOGO = path.join(path.dirname(fileURLToPath(import.meta.url)), 'logo.png');

const here = path.dirname(fileURLToPath(import.meta.url));
const json = (name) => JSON.parse(fs.readFileSync(path.join(here, '..', `${name}.json`), 'utf8'));

const SPELLING = {
  'Banas kantha': 'Banas Kantha', 'Sabar kantha': 'Sabar Kantha', 'Panch mahals': 'Panch Mahals',
  'Devbhumi dwarka': 'Devbhumi Dwarka', 'Gir somnath': 'Gir Somnath', Dohad: 'Dahod', Chhotaudepur: 'Chhota Udaipur'
};
const label = (d) => SPELLING[d] ?? d;
const num = (v, dp = 2) => (v == null ? '-' : v.toFixed(dp));
const signed = (v, dp = 2) => (v == null ? '-' : `${v >= 0 ? '+' : ''}${v.toFixed(dp)}`);
const whole = (v) => (v == null ? '-' : Math.round(v).toLocaleString('en-IN'));
const short = (s) => `${s.slice(0, 4)}-${s.slice(7)}`;

const rows = async () => findBySeasons(await allSeasons());
const weighted = (list) => {
  const l = list.filter((r) => r.area_ha);
  const area = l.reduce((a, r) => a + r.area_ha, 0);
  return { area, yield: area ? l.reduce((a, r) => a + r.yield_t_ha * r.area_ha, 0) / area : null, n: l.length };
};

export async function options() {
  const all = await rows();
  return {
    seasons: (await allSeasons()).reverse(),
    districts: [...new Set(all.map((r) => r.district))].map((d) => ({ value: d, label: label(d) }))
      .sort((a, b) => a.label.localeCompare(b.label)),
  };
}

const reportMeta = (note) => [['Date of generation', new Date().toLocaleDateString('en-GB', { day: '2-digit', month: 'long', year: 'numeric', timeZone: 'Asia/Kolkata' })],
  ...(note ? [['Reference', note]] : [])];

/** district '' means the whole state. Returns null for an unknown district or season. */
export async function build({ district = '', season, note = '', user, diagnostics = false }) {
  const all = await rows();
  const seasons = await allSeasons();
  if (!seasons.includes(season) || (district && !all.some((r) => r.district === district))) return null;

  const op = json('operational');
  const ctx = json('context');
  const prev = seasons[seasons.indexOf(season) - 1];
  const inSeason = all.filter((r) => r.season === season);
  const inPrev = Object.fromEntries(all.filter((r) => r.season === prev).map((r) => [r.district, r]));
  const official = op.state.find((s) => s.season === season);
  const area = district ? label(district) : 'Gujarat State';
  const mine = district ? inSeason.find((r) => r.district === district) : null;
  const forecast = inSeason.some((r) => r.kind === 'forecast');
  const sections = [];
  const add = (heading, { text = [], table } = {}) => sections.push({ heading, text, table });

  // Key figures. For the state, a forecast season uses the published state forecast.
  const state = weighted(inSeason);
  const value = district ? mine?.yield_t_ha : (official?.forecast ?? state.yield);
  const before = district ? inPrev[district]?.yield_t_ha
    : prev && (op.state.find((s) => s.season === prev)?.forecast ?? weighted(Object.values(inPrev)).yield);
  const hectares = district ? mine?.area_ha : state.area;
  const change = value != null && before != null ? value - before : null;
  const key = [
    ['Area of analysis', area],
    ['Crop season (rabi wheat)', short(season)],
    ['Nature of figure', forecast ? 'Model forecast issued on 15 January' : 'Observed (DES records)'],
    ['Yield (tonnes per hectare)', num(value, 3)],
    [`Previous season${prev ? `, ${short(prev)}` : ''} (t/ha)`, num(before, 3)],
    ['Change on previous season (t/ha)', signed(change, 3)],
    ['Change on previous season (%)', change == null ? '-' : signed((100 * change) / before, 1)],
    [forecast ? 'Wheat area, last recorded (ha)' : 'Wheat area (ha)', whole(hectares)],
    ['Production, yield x area (tonnes, derived)', value != null && hectares ? whole(value * hectares) : '-'],
  ];
  const f = district ? mine : official;
  if (forecast && f) {
    const trend = f.trend;
    key.push(['Long-term trend (t/ha)', num(trend, 3)],
      ['Departure from trend (%)', trend && value != null ? signed((100 * (value - trend)) / trend, 1) : '-'],
      ['80% interval (t/ha)', f.lo80 == null ? '-' : `${num(f.lo80, 3)} to ${num(f.hi80, 3)}`],
      ['90% interval (t/ha)', f.lo90 == null ? '-' : `${num(f.lo90, 3)} to ${num(f.hi90, 3)}`],
      ['Feature drift this season, state-wide mean |z|', num(official?.drift_z)]);
  }

  const summary = value == null
    ? [`No yield estimate is available for ${area} in ${short(season)}.`]
    : [`The ${forecast ? 'forecast' : 'observed'} wheat yield for ${area} in the ${short(season)} season is ${num(value, 3)} tonnes per hectare.`
      + (change == null ? '' : ` This is ${Math.abs(change) < 0.1 ? 'broadly unchanged from' : change > 0 ? 'higher than' : 'lower than'} the previous season (${signed(change, 3)} t/ha).`),
    ...(forecast && f?.lo90 != null ? [`With 90 per cent confidence the yield is expected to lie between ${num(f.lo90, 3)} and ${num(f.hi90, 3)} tonnes per hectare.`] : []),
    ...(forecast && f?.drift_z > 1.5 ? ['Satellite readings this season differ markedly from the seasons the model learned from. The point forecast should be used with caution.'] : [])];
  add('Summary', { text: summary, table: { columns: ['Indicator', 'Value'], rows: key } });

  const history = seasons.map((s) => {
    const list = all.filter((r) => r.season === s);
    const r = district ? list.find((x) => x.district === district) : weighted(list);
    const y = district ? r?.yield_t_ha : r.yield;
    if (y == null) return null;
    return [short(s), list.some((x) => x.kind === 'forecast') ? 'Forecast' : 'Observed', num(y, 3),
    whole(district ? r.area_ha : r.area), ...(district ? [num(weighted(list).yield, 3)] : [String(r.n)])];
  }).filter(Boolean);
  add('Yield record by season', {
    text: district ? [] : ['State yield in this table is the district yields weighted by wheat area. For forecast seasons it can differ slightly from the published state forecast.'],
    table: { columns: ['Season', 'Type', 'Yield (t/ha)', 'Area (ha)', district ? 'State yield (t/ha)' : 'Districts'], rows: history },
  });

  const ranked = [...inSeason].sort((a, b) => b.yield_t_ha - a.yield_t_ha);
  const rank = ranked.findIndex((r) => r.district === district) + 1;
  add(district ? 'Position among districts' : 'District-wise results', {
    text: [district
      ? (rank ? `${area} ranks ${rank} of ${ranked.length} districts by yield in ${short(season)}.` : `${area} has no estimate for ${short(season)}.`)
      : `${ranked.length} districts are listed, highest yield first. Districts with very small wheat area are not modelled.`],
    table: {
      columns: ['Rank', 'District', 'Yield (t/ha)', 'Previous (t/ha)', 'Change (t/ha)', 'Area (ha)'],
      rows: ranked.map((r, i) => {
        const p = inPrev[r.district]?.yield_t_ha;
        return [String(i + 1), label(r.district), num(r.yield_t_ha, 3), num(p, 3), p == null ? '-' : signed(r.yield_t_ha - p, 3), whole(r.area_ha)];
      })
    },
  });

  if (district) {
    const s = ctx.similarity.find((x) => x.district === district);
    if (s) add('Relationship with other districts', {
      text: ['Correlation of year-to-year yield departures. A value near 1 means the district rises and falls with the other district; near 0 means it behaves independently.'],
      table: {
        columns: ['Measure', 'Value'], rows: [['Average correlation with other districts', num(s.mean_corr)],
        [`Closest district: ${label(s.closest)}`, num(s.closest_r)], [`Least related district: ${label(s.most_independent)}`, num(s.lowest_r)]]
      },
    });
  }

  const stateNote = district ? ['These readings are for Gujarat as a whole, not for the district alone.'] : [];
  const drift = ctx.drift.find((d) => d.season === season);
  if (drift) add('Satellite conditions compared with the training seasons', {
    text: [...stateNote, `Mean absolute z-score ${num(drift.mean_abs_z)}; ${drift.beyond_1_5} of ${drift.n_feats} indicators lie more than 1.5 standard deviations from normal.`],
    table: { columns: ['Indicator', 'z-score'], rows: drift.features.map((x) => [x.feature, signed(x.z)]) },
  });
  if (ctx.ndvi_envelope[0][season] != null) add('Crop canopy (NDVI) up to 15 January', {
    text: stateNote,
    table: {
      columns: ['Window', 'This season', 'Median', '10th percentile', '90th percentile'],
      rows: ctx.ndvi_envelope.map((w) => [w.window, num(w[season], 3), num(w.median, 3), num(w.p10, 3), num(w.p90, 3)])
    },
  });
  const heat = ctx.heat.find((h) => h.season === season);
  const sentinel = ctx.sentinel.find((x) => x.season === season);
  if (heat || sentinel) add('Weather and additional satellite readings', {
    text: [...stateNote, ...(forecast ? ['February-March heat occurs after the forecast date and is not used in the forecast.'] : [])],
    table: {
      columns: ['Measure', 'Value'], rows: [
        ...(heat ? [['February-March killing degree days above 30 °C', num(heat.kdd30, 1)], ['Days above 34 °C', num(heat.days_gt34, 1)], ['Mean maximum temperature (°C)', num(heat.tmax_mean, 1)]] : []),
        ...(sentinel ? ['NDVI', 'EVI', 'NDRE', 'NDMI'].map((k) => [`Sentinel-2 ${k}`, num(sentinel[k], 3)]) : [])]
    },
  });

  add('State forecast checked against published yields', {
    text: [`Over ${op.scorecard.forecast.n} seasons the model forecast has a root mean square error of ${num(op.scorecard.forecast.rmse, 3)} t/ha and the long-term trend alone ${num(op.scorecard.trend.rmse, 3)} t/ha. ${op.scorecard.trend.rmse < op.scorecard.forecast.rmse ? 'The trend has so far been the closer of the two. Three seasons are too few to settle this.' : 'Three seasons are too few to draw a firm conclusion.'}`],
    table: {
      columns: ['Season', 'Forecast (t/ha)', 'Published (t/ha)', 'Difference', 'Within 90% interval'],
      rows: op.state.map((s) => [short(s.season), num(s.forecast, 3), num(s.actual, 3), signed(s.error, 3), s.covered == null ? '-' : s.covered ? 'Yes' : 'No'])
    },
  });

  if (user.role === 'superadmin') {
    const m = metrics();
    add('Model accuracy (restricted)', {
      text: [`Leave-one-year-out validation on ${m.n} district-seasons, ${m.seasons} seasons, ${m.districts} districts.`],
      table: {
        columns: ['Model', 'RMSE (t/ha)', 'Relative RMSE (%)', 'MAE (t/ha)', 'Anomaly R²'],
        rows: Object.entries(m.models).sort((a, b) => a[1].rmse - b[1].rmse)
          .map(([name, x]) => [name, num(x.rmse, 3), num(x.rrmse), num(x.mae, 3), num(x.r2_anom, 3)])
      },
    });
  }

  add('Method, sources and limitations', {
    text: [
      'Yield records: Department of Economics and Statistics (data.desagri.gov.in), 2005-06 to 2022-23.',
      'Satellite and weather inputs: MODIS vegetation, evapotranspiration and productivity products, Sentinel-2 (context only) and ERA5-Land, processed in Google Earth Engine. Cropland mask: NRSC/ISRO land use and land cover, 1:250,000.',
      'Forecast method: district long-term trend, corrected by a state-level and a district-level adjustment estimated from satellite indicators available by 15 January.',
      '*These are research estimate values and not official crop statistics and should be firstly reviewed by agriculture government officer. It does not observe weather after 15 January. Production is derived from yield and area and is not a separate measurement.',
    ],
  });

  const map = {
    selected: district ? label(district) : '',
    values: Object.fromEntries(inSeason.map((r) => [label(r.district), r.yield_t_ha])),
    caption: district
      ? `Location of ${area} district in Gujarat (highlighted).`
      : `District yield in ${short(season)}, tonnes per hectare. A darker shade means a higher yield; white means no estimate.`,
  };

  // Diagnostics: the condition checks for the same area and season, as a document of their own.
  if (diagnostics) {
    const keep = ['Relationship with other districts', 'Satellite conditions compared with the training seasons',
      'Crop canopy (NDVI) up to 15 January', 'Weather and additional satellite readings', 'Method, sources and limitations'];
    const chosen = sections.filter((s) => keep.includes(s.heading));
    const method = chosen.pop();
    chosen.push({
      heading: 'How unusual is each season?',
      text: [...stateNote, 'A higher mean absolute z-score means satellite readings further from those of the seasons the model learned from.'],
      table: {
        columns: ['Season', 'Mean |z|', 'Indicators beyond 1.5'],
        rows: ctx.drift.map((d) => [short(d.season), num(d.mean_abs_z), `${d.beyond_1_5} of ${d.n_feats}`]),
      },
    });
    if (!district) chosen.push({
      heading: 'Which districts move together',
      text: ['Correlation of year-to-year yield departures between districts.'],
      table: {
        columns: ['District', 'Average correlation', 'Closest district', 'Least related district'],
        rows: ctx.similarity.map((s) => [label(s.district), num(s.mean_corr), label(s.closest), label(s.most_independent)]),
      },
    });
    return {
      title: `Samriddhi Wheat Diagnostics: ${area}, ${short(season)}`,
      filename: `wheat-diagnostics-${area.toLowerCase().replace(/[^a-z]+/g, '-')}-${short(season)}`,
      meta: reportMeta(note),
      sections: [...chosen, method],
      map,
    };
  }

  return {
    title: `Samriddhi Wheat Yield Analysis: ${area}, ${short(season)}`,
    filename: `wheat-analysis-${area.toLowerCase().replace(/[^a-z]+/g, '-')}-${short(season)}`,
    meta: reportMeta(note),
    sections,
    map,
  };
}

export function toCsv(report) {
  const cell = (v) => {
    let s = String(v);
    // a spreadsheet would run text starting with these as a formula; signed numbers are fine
    if (/^[=+\-@\t\r]/.test(s) && !/^[+-]?[\d.,]+$/.test(s) && s !== '-') s = `'${s}`;
    return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  const out = [[report.title], ...report.meta];
  report.sections.forEach((s, i) => {
    out.push([], [`${i + 1}. ${s.heading}`], ...s.text.map((t) => [t]));
    if (s.table) out.push(s.table.columns, ...s.table.rows);
  });
  return `\uFEFF${out.map((r) => r.map(cell).join(',')).join('\r\n')}\r\n`;
}

const blend = (a, b, t) => a.map((v, i) => Math.round(v + (b[i] - v) * t));
const PALE = [251, 241, 214];
const DARK = [138, 97, 0];

// District outlines: { name: [[x1, y1, x2, y2, ...], ...] }, y pointing down, the same file the web map uses.
function drawMap(doc, { selected, values, caption }, left, width) {
  const shapes = JSON.parse(fs.readFileSync(path.join(here, '..', 'client', 'public', 'design', 'assets', 'gujarat_districts.json'), 'utf8'));
  const points = Object.values(shapes).flat();
  const xs = points.flatMap((r) => r.filter((_, i) => i % 2 === 0));
  const ys = points.flatMap((r) => r.filter((_, i) => i % 2 === 1));
  const [x0, y0] = [Math.min(...xs), Math.min(...ys)];
  const [w, h] = [Math.max(...xs) - x0, Math.max(...ys) - y0];
  const scale = Math.min(width / w, 270 / h);
  if (doc.y + h * scale + 50 > doc.page.height - doc.page.margins.bottom) doc.addPage();
  const ox = left + (width - w * scale) / 2;
  const oy = doc.y + 6;

  const known = Object.values(values);
  const [lo, hi] = [Math.min(...known), Math.max(...known)];
  doc.save().lineWidth(0.5);
  for (const [name, rings] of Object.entries(shapes)) {
    let fill = [255, 255, 255];
    if (selected) fill = name === selected ? DARK : PALE;
    else if (values[name] != null) fill = blend(PALE, DARK, (values[name] - lo) / (hi - lo || 1));
    for (const r of rings) {
      doc.moveTo(ox + (r[0] - x0) * scale, oy + (r[1] - y0) * scale);
      for (let i = 2; i < r.length; i += 2) doc.lineTo(ox + (r[i] - x0) * scale, oy + (r[i + 1] - y0) * scale);
      doc.closePath().fillAndStroke(fill, [110, 90, 40]);
    }
  }
  doc.restore();
  doc.y = oy + h * scale + 8;
  doc.fillColor('black').font('Times-Italic').fontSize(9).text(caption, left, doc.y, { width, align: 'center' });
  if (!selected && known.length) doc.text(`Lightest ${num(lo)} t/ha, darkest ${num(hi)} t/ha.`, left, doc.y, { width, align: 'center' });
}

export function toPdf(report, stream) {
  const doc = new PDFDocument({ size: 'A4', margin: 56, bufferPages: true, info: { Title: report.title } });
  doc.pipe(stream);
  const left = doc.page.margins.left;
  const width = doc.page.width - left - doc.page.margins.right;
  const bottom = () => doc.page.height - doc.page.margins.bottom - 16;
  const space = (h) => { if (doc.y + h > bottom()) doc.addPage(); };

  doc.image(LOGO, left + width / 2 - 24, doc.y, { width: 48 });
  doc.y += 58;
  doc.font('Times-Bold').fontSize(16).text(report.title, { align: 'center' }).moveDown(0.6);
  doc.font('Times-Roman').fontSize(10);
  report.meta.forEach(([k, v]) => doc.text(`${k}: ${v}`));
  doc.moveDown(0.4).moveTo(left, doc.y).lineTo(left + width, doc.y).lineWidth(1).stroke();
  doc.moveDown(0.6);
  drawMap(doc, report.map, left, width);

  report.sections.forEach((s, i) => {
    space(90);
    doc.moveDown(1).font('Times-Bold').fontSize(12).text(`${i + 1}. ${s.heading}`, left, doc.y, { width }).moveDown(0.3);
    doc.font('Times-Roman').fontSize(10.5);
    s.text.forEach((t) => { doc.text(t, left, doc.y, { width, align: 'justify' }).moveDown(0.3); });
    if (!s.table) return;

    const { columns, rows: body } = s.table;
    // first column is wide for two-column tables, otherwise columns share the width
    const widths = columns.length === 2 ? [width * 0.65, width * 0.35] : columns.map(() => width / columns.length);
    const draw = (cells, font) => {
      doc.font(font).fontSize(9.5);
      const h = Math.max(...cells.map((c, j) => doc.heightOfString(c, { width: widths[j] - 8 }))) + 7;
      if (doc.y + h > bottom()) {
        doc.addPage();
        if (font !== 'Times-Bold') { draw(columns, 'Times-Bold'); doc.font(font); }
      }
      const y = doc.y;
      let x = left;
      cells.forEach((c, j) => {
        doc.rect(x, y, widths[j], h).lineWidth(0.5).stroke();
        doc.text(c, x + 4, y + 4, { width: widths[j] - 8 });
        x += widths[j];
      });
      doc.x = left;
      doc.y = y + h;
    };
    space(50);
    draw(columns, 'Times-Bold');
    body.forEach((r) => draw(r, 'Times-Roman'));
  });

  const { start, count } = doc.bufferedPageRange();
  for (let p = start; p < start + count; p += 1) {
    doc.switchToPage(p);
    doc.page.margins.bottom = 0;     // writing in the margin would otherwise start a new page
    doc.font('Times-Roman').fontSize(9).text(`Page ${p + 1} of ${count}`, left, doc.page.height - 40, { width, align: 'center', lineBreak: false });
  }
  doc.end();
}

/** Four headline figures for a page header: [label, value, note]. Null for an unknown page. */
export function glance(page, user) {
  if (page === 'model' && user.role === 'superadmin') {
    const m = metrics();
    const [best, x] = Object.entries(m.models).sort((a, b) => a[1].rmse - b[1].rmse)[0];
    return [['Best model', best, `of ${Object.keys(m.models).length} compared`], ['Best RMSE', `${num(x.rmse, 3)} t/ha`, `relative ${num(x.rrmse)}%`],
    ['Trend-only RMSE', `${num(m.models.Trend.rmse, 3)} t/ha`, 'the baseline to beat'], ['Anomaly R²', num(x.r2_anom, 3), `${m.n} district-seasons`]];
  }
  const op = json('operational');
  const ctx = json('context');
  const now = op.state.at(-1);
  const last = op.state.at(-2);
  const season = short(now.season);
  if (page === 'forecast') {
    return [['State forecast', `${num(now.forecast, 3)} t/ha`, `${season} season`], ['Change on last season', `${signed(now.forecast - last.forecast, 3)} t/ha`, `against ${short(last.season)} forecast`],
    ['90% range', `${num(now.lo90, 3)} to ${num(now.hi90, 3)}`, 'tonnes per hectare'], ['Districts forecast', String(now.districts), 'in Gujarat']];
  }
  if (page === 'operational') {
    return [['Long-term trend', `${num(now.trend, 3)} t/ha`, `forecast is ${signed(now.forecast - now.trend, 3)}`], ['Published yield', `${num(now.actual, 3)} t/ha`, `${season}, state`],
    ['Forecast error', `${signed(now.error, 3)} t/ha`, `${season}, against published`], ['Inside 90% range', `${op.scorecard.covered} of ${op.scorecard.forecast.n}`, 'seasons checked']];
  }
  if (page === 'diagnostics') {
    const drift = ctx.drift.find((d) => d.season === now.season);
    const canopy = ctx.ndvi_envelope.at(-1);
    const heat = ctx.heat.find((h) => h.season === now.season);
    return [['Feature drift', num(drift.mean_abs_z), `mean |z|, ${season}`], ['Unusual indicators', `${drift.beyond_1_5} of ${drift.n_feats}`, 'beyond 1.5 standard deviations'],
    ['Canopy NDVI, 15 Jan', num(canopy[now.season], 3), `usual value ${num(canopy.median, 3)}`], ['Feb-Mar heat', num(heat.kdd30, 1), 'degree days above 30 °C']];
  }
  return null;
}
