import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'fs';
import os from 'os';
import path from 'path';
import { spawn, execFileSync } from 'child_process';
import { fileURLToPath } from 'url';

const here = path.dirname(fileURLToPath(import.meta.url));
const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'auth-'));
const env = { ...process.env, USERS_FILE: path.join(dir, 'users.json'), PORT: '4599', MONGO_URI: 'mongodb://127.0.0.1:1/x' };
const url = 'http://localhost:4599';
const post = (action, body, headers = {}) => fetch(`${url}/api/auth/${action}`, {
  method: 'POST', headers: { 'Content-Type': 'application/json', ...headers }, body: JSON.stringify(body),
});
const get = (p, cookie) => fetch(url + p, { redirect: 'manual', headers: cookie ? { cookie } : {} });
const sid = (r) => r.headers.get('set-cookie').split(';')[0];

test('login, roles and the superadmin wall', async (t) => {
  execFileSync(process.execPath, [path.join(here, 'create-superadmin.js')], { env, input: 'Boss\nboss@x.in\nsuper-secret-1\n' });
  const server = spawn(process.execPath, [path.join(here, 'index.js')], { env });
  t.after(() => { server.kill(); fs.rmSync(dir, { recursive: true, force: true }); });
  await new Promise((ok) => server.stdout.on('data', (d) => d.includes('api on') && ok()));

  for (const p of ['/design/forecast.html', '/design/assets/data.js', '/admin', '/admin/data.js', '/context.json']) {
    const r = await get(p);
    assert.deepEqual([r.status, r.headers.get('location')], [302, '/'], `${p} must need a login`);
  }
  assert.equal((await get('/api/seasons')).status, 401);
  assert.equal((await get('/login')).status, 200);
  assert.match(await (await get('/')).text(), /href="\/login"/, 'the landing page is public');

  const signup = await post('signup', { name: 'A', email: 'a@x.in', password: 'password-1', role: 'superadmin' });
  assert.equal(signup.status, 201);
  const user = sid(signup);
  assert.equal((await get('/design/forecast.html', user)).status, 200);
  assert.equal((await get('/admin', user)).status, 403, 'signup must not make a superadmin');
  assert.equal((await get('/admin/data.js', user)).status, 403);
  assert.equal((await get('/design/model.html', user)).status, 404);
  assert.doesNotMatch(await (await get('/design/assets/data.js', user)).text(), /rrmse/);
  assert.equal((await post('signup', { name: 'B', email: 'A@x.in', password: 'password-2' })).status, 409);
  assert.doesNotMatch(fs.readFileSync(env.USERS_FILE, 'utf8'), /password-1|super-secret/);

  const boss = await post('login', { email: 'boss@x.in', password: 'super-secret-1' });
  assert.equal((await boss.json()).home, '/admin');
  assert.match(await (await get('/admin/data.js', sid(boss))).text(), /rrmse/);

  const q = '/api/report?season=2025-2026&district=Anand';
  const report = await (await get(q, user)).json();
  assert.match(report.title, /Anand, 2025-26/);
  assert.doesNotMatch(JSON.stringify(report), /Model accuracy/);
  assert.match(await (await get(q, sid(boss))).text(), /Model accuracy/);
  assert.match(await (await get(`${q}&format=csv&note=%3DHYPERLINK(1)`, user)).text(), /'=HYPERLINK/);
  const diag = await (await get(`${q}&part=diagnostics`, user)).json();
  assert.match(diag.title, /Diagnostics/);
  assert.ok(diag.sections.some((s) => /unusual/.test(s.heading)) && !diag.sections.some((s) => /Yield record|accuracy/.test(s.heading)));
  const onMap = Object.keys(JSON.parse(fs.readFileSync(new URL('../client/public/design/assets/gujarat_districts.json', import.meta.url))));
  const { districts } = await (await get('/api/report/options', user)).json();
  assert.deepEqual(districts.map((d) => d.label).filter((l) => !onMap.includes(l)), [], 'every district can be highlighted');
  const pdf = await get('/api/report?season=2010-2011&format=pdf', user);
  assert.equal(Buffer.from(await pdf.arrayBuffer()).subarray(0, 4).toString(), '%PDF');
  assert.equal((await get('/api/report?season=1999-2000', user)).status, 400);

  const ask = async (message) => (await (await fetch(`${url}/api/chat`, {
    method: 'POST', headers: { 'Content-Type': 'application/json', cookie: user }, body: JSON.stringify({ message }),
  })).json()).reply;
  const cases = [
    ['Hi', /Hello/], ['how are you?', /doing well/], ["What's up", /help with wheat/], ['thank you', /welcome/], ['no', /good day/],
    ['yield in Anand 2025-26', /Anand.*3\.169/], ['What is the wheat forecast for Gujarat?', /3\.\d+ tonnes/], ['what was the wheat yield of Ahmedabad in 2010', /observed.*Ahmadabad.*2010-11/],
    ['Kutch', /Kachchh/], ['wheat production in gujarat', /Production/], ['highest yield district', /Devbhumi Dwarka/],
    ['how do I download a report?', /New analysis/], ['what is feature drift', /satellite readings/], ['how accurate is the model', /administrators/],
    ['what is the yield in 1990', /2005-06 to 2025-26 only/],
    ...['who is the chief minister of Gujarat', 'weather forecast in Rajkot', 'write me a python program', 'what is the bond yield',
      'tell me a joke', 'hi, who won the cricket match', 'wheat flour recipe', 'fashion trends this year'].map((q) => [q, /only provide you with answers related/]),
  ];
  for (const [question, expected] of cases) assert.match(await ask(question), expected, question);

  const wrongDoor = await post('login', { email: 'a@x.in', password: 'password-1', as: 'superadmin' });
  assert.equal(wrongDoor.status, 403);
  assert.equal(wrongDoor.headers.get('set-cookie'), null);

  for (const page of ['forecast', 'operational', 'diagnostics']) {
    const tiles = await (await get(`/api/glance/${page}`, user)).json();
    assert.equal(tiles.length, 4, page);
    assert.doesNotMatch(JSON.stringify(tiles), /NaN|undefined|"-"/, page);
  }
  assert.equal((await get('/api/glance/model', user)).status, 404, 'accuracy tiles are superadmin only');
  assert.equal((await get('/api/glance/model', sid(boss))).status, 200);

  await post('logout', {}, { cookie: user });
  assert.equal((await get('/design/forecast.html', user)).status, 302);

  for (const bad of [{ email: { toString: 1 } }, { name: { toString: 1 }, password: { toString: 1 } }]) {
    assert.equal((await post('login', bad)).status, 401);
    assert.equal((await post('signup', bad)).status, 400);
  }
  for (let i = 0; i < 5; i++) assert.equal((await post('login', { email: 'a@x.in', password: 'nope' })).status, 401);
  assert.equal((await post('login', { email: 'a@x.in', password: 'password-1' })).status, 429);
});
