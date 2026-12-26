import express from 'express';
import path from 'path';
import { fileURLToPath } from 'url';
import {
  clean, invalid, createUser, verify, startSession, endSession, currentUser, locked, failed, passed,
} from './auth.js';
import { options, build, glance, toCsv, toPdf } from './report.js';
import { reply } from './chat.js';
import { init, allSeasons, findBySeasons, findByDistrict, usingMemory, metrics } from './store.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const PUBLIC = path.join(here, '..', 'client', 'public');
const ADMIN = path.join(here, 'admin');
const home = (u) => (u.role === 'superadmin' ? '/admin' : '/design/forecast.html');

const app = express();
app.use(express.json({ limit: '10kb' }));

// ---- open to everyone: the landing page, the login page, its stylesheet and fonts, and the auth calls
app.get('/', (req, res) => res.sendFile(path.join(here, 'landing.html')));
app.get('/login', (req, res) => res.sendFile(path.join(here, 'login.html')));
app.get(/^\/design\/assets\/(layout\.css|public\.css|gujarat\.svg|logo\.svg|favicon\.svg|[\w-]+\.woff2)$/, (req, res) =>
  res.sendFile(path.join(PUBLIC, 'design', 'assets', req.params[0])));

// Only JSON posts: a form on another site cannot send one without a CORS preflight.
app.post('/api/auth/:action', (req, res, next) =>
  (req.is('application/json') ? next() : res.status(415).json({ error: 'JSON only' })));

app.post('/api/auth/signup', async (req, res) => {
  const problem = invalid(req.body);
  if (problem) return res.status(400).json({ error: problem });
  const user = await createUser(req.body);      // role is always "user" here, whatever was sent
  if (!user) return res.status(409).json({ error: 'That email already has an account.' });
  startSession(res, user);
  res.status(201).json({ home: home(user) });
});

app.post('/api/auth/login', async (req, res) => {
  const { email, password } = req.body;
  const key = `${req.ip} ${clean(email)}`;
  if (locked(key)) return res.status(429).json({ error: 'Too many attempts. Try again in 15 minutes.' });
  const user = await verify(email, password);
  if (!user) { failed(key); return res.status(401).json({ error: 'Wrong email or password.' }); }
  passed(key);
  // the superadmin form only lets superadmins in; the check is here, not in the page
  if (req.body.as === 'superadmin' && user.role !== 'superadmin') {
    return res.status(403).json({ error: 'This account is not a superadmin.' });
  }
  startSession(res, user);
  res.json({ home: home(user) });
});

app.post('/api/auth/logout', (req, res) => { endSession(req, res); res.json({ ok: true }); });

// ---- everything below needs a signed-in user
app.use((req, res, next) => {
  req.user = currentUser(req);
  if (req.user) return next();
  if (req.path.startsWith('/api/')) return res.status(401).json({ error: 'sign in first' });
  res.redirect('/');
});

app.get('/api/me', (req, res) => res.json({ name: req.user.name, email: req.user.email, role: req.user.role }));

// ---- analysis report: ?district=&season=&note=&format=json|csv|pdf (no district = whole state)
app.get('/api/report/options', async (_req, res) => res.json(await options()));
app.get('/api/report', async (req, res) => {
  const str = (v) => (typeof v === 'string' ? v : '');
  const report = await build({
    district: str(req.query.district), season: str(req.query.season), note: str(req.query.note).slice(0, 120), user: req.user, diagnostics: req.query.part === 'diagnostics' });
  if (!report) return res.status(400).json({ error: 'Unknown district or season.' });
  if (req.query.format === 'csv') return res.attachment(`${report.filename}.csv`).send(toCsv(report));
  if (req.query.format === 'pdf') { res.attachment(`${report.filename}.pdf`); return toPdf(report, res); }
  res.json(report);
});

app.post('/api/chat', async (req, res) => {
  const message = typeof req.body?.message === 'string' ? req.body.message.trim().slice(0, 300) : '';
  if (!message || !req.is('application/json')) return res.status(400).json({ error: 'Type a question first.' });
  res.json({ reply: await reply(message, req.user) });
});

app.get('/api/glance/:page', (req, res) => {
  const tiles = glance(req.params.page, req.user);
  if (!tiles) return res.status(404).json({ error: 'nothing for this page' });
  res.json(tiles);
});

// ---- superadmin only
const admin = express.Router();
admin.use((req, res, next) => (req.user.role === 'superadmin' ? next() : res.status(403).send('Superadmin only.')));
admin.get('/', (_req, res) => res.sendFile(path.join(ADMIN, 'model.html')));
admin.get('/data.js', (_req, res) => {
  try { res.type('js').send(`window.DATA = ${JSON.stringify({ metrics: metrics() })};`); }
  catch { res.status(404).send('metrics.json not found: run prepare_data.py'); }
});
app.use('/admin', admin);

app.get('/api/health', async (_req, res) => {
  res.json({ ok: true, storage: usingMemory() ? 'memory' : 'mongodb' });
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
app.use(express.static(PUBLIC));

await init();
app.listen(PORT, () => console.log(`api on http://localhost:${PORT}`));
