import express from 'express';
import cors from 'cors';
import { init, allSeasons, findBySeasons, findByDistrict, usingMemory, metrics } from './store.js';

const app = express();
app.use(cors());

app.get('/api/health', async (_req, res) => {
  res.json({ ok: true, storage: usingMemory() ? 'memory' : 'mongodb' });
});

// Leave-one-year-out validation metrics (held-out, not training fit).
app.get('/api/metrics', (_req, res) => {
  try { res.json(metrics()); }
  catch { res.status(404).json({ error: 'metrics.json not found — run prepare_data.py' }); }
});

app.get('/api/seasons', async (_req, res) => {
  res.json(await allSeasons());
});

// One season for every district, joined to the previous season for comparison.
app.get('/api/season/:season', async (req, res) => {
  const { season } = req.params;
  const all = await allSeasons();
  const i = all.indexOf(season);
  if (i === -1) return res.status(404).json({ error: `unknown season ${season}` });
  const prev = i > 0 ? all[i - 1] : null;

  const docs = await findBySeasons(prev ? [season, prev] : [season]);
  const cur = docs.filter((d) => d.season === season);
  const prevBy = Object.fromEntries(
    docs.filter((d) => d.season === prev).map((d) => [d.district, d])
  );

  res.json({
    season,
    prevSeason: prev,
    districts: cur.map((d) => {
      const p = prevBy[d.district];
      const delta = p ? +(d.yield_t_ha - p.yield_t_ha).toFixed(3) : null;
      return {
        district: d.district,
        kind: d.kind,
        yield_t_ha: d.yield_t_ha,
        area_ha: d.area_ha ?? null,
        trend: d.trend ?? null,
        lo80: d.lo80 ?? null, hi80: d.hi80 ?? null,
        lo90: d.lo90 ?? null, hi90: d.hi90 ?? null,
        anomaly_pct: d.anomaly_pct ?? null,
        prev_yield: p ? p.yield_t_ha : null,
        prev_kind: p ? p.kind : null,
        delta,
        delta_pct: p ? +(100 * delta / p.yield_t_ha).toFixed(2) : null,
      };
    }),
  });
});

app.get('/api/district/:district', async (req, res) => {
  const rows = await findByDistrict(req.params.district);
  if (!rows.length) return res.status(404).json({ error: `unknown district ${req.params.district}` });
  res.json(rows);
});

const PORT = process.env.PORT || 4000;
await init();
app.listen(PORT, () => console.log(`api on http://localhost:${PORT}`));
