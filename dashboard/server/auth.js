/** Accounts and sessions. Passwords are scrypt hashes; sessions are random tokens in an HttpOnly cookie. */
import crypto from 'crypto';
import fs from 'fs';
import path from 'path';
import { promisify } from 'util';
import { fileURLToPath } from 'url';

const scrypt = promisify(crypto.scrypt);
const FILE = process.env.USERS_FILE
  || path.join(path.dirname(fileURLToPath(import.meta.url)), 'users.json');
const TTL_MS = 8 * 60 * 60 * 1000;

// ponytail: JSON file read/written whole, sessions in memory (a restart signs everyone out),
// one server process only. Move both to MongoDB when there is more than one.
const sessions = new Map();

const load = () => (fs.existsSync(FILE) ? JSON.parse(fs.readFileSync(FILE, 'utf8')) : []);
function save(users) {
  fs.writeFileSync(`${FILE}.tmp`, JSON.stringify(users, null, 2), { mode: 0o600 });
  fs.renameSync(`${FILE}.tmp`, FILE);
}
const hash = async (password, salt) => (await scrypt(password, salt, 64)).toString('hex');
// request bodies are untrusted: anything that is not a string counts as empty
const text = (v) => (typeof v === 'string' ? v : '');
export const clean = (email) => text(email).trim().toLowerCase();

export function invalid({ name, email, password }) {
  if (!text(name).trim() || text(name).length > 80) return 'Enter your name (up to 80 characters).';
  if (clean(email).length > 120 || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(clean(email))) return 'Enter a valid email address.';
  if (typeof password !== 'string' || password.length < 8 || password.length > 200) return 'Password must be 8 to 200 characters.';
  return null;
}

export async function createUser({ name, email, password }, role = 'user') {
  const salt = crypto.randomBytes(16).toString('hex');
  const user = { name: name.trim(), email: clean(email), role, salt, hash: await hash(password, salt) };
  const users = load();          // read after the await, so two signups cannot overwrite each other
  if (users.some((u) => u.email === user.email)) return null;
  save([...users, user]);
  return user;
}

export async function verify(email, password) {
  const user = load().find((u) => u.email === clean(email));
  // hash even when the account is unknown, so response time does not reveal which emails exist
  const got = Buffer.from(await hash(text(password).slice(0, 200), user?.salt ?? 'none'), 'hex');
  return user && crypto.timingSafeEqual(got, Buffer.from(user.hash, 'hex')) ? user : null;
}

const token = (req) => /(?:^|;\s*)sid=([a-f0-9]{64})/.exec(req.headers.cookie ?? '')?.[1];
const cookie = (value, maxAge) => `sid=${value}; HttpOnly; SameSite=Lax; Path=/; Max-Age=${maxAge}`
  + (process.env.NODE_ENV === 'production' ? '; Secure' : '');

export function startSession(res, { name, email, role }) {
  const id = crypto.randomBytes(32).toString('hex');
  sessions.set(id, { name, email, role, expires: Date.now() + TTL_MS });
  res.setHeader('Set-Cookie', cookie(id, TTL_MS / 1000));
}
export function endSession(req, res) {
  sessions.delete(token(req));
  res.setHeader('Set-Cookie', cookie('', 0));
}
export function currentUser(req) {
  const s = sessions.get(token(req));
  return s && s.expires > Date.now() ? s : null;
}

// Five wrong passwords for one email from one address locks that pair for 15 minutes.
const fails = new Map();
export function locked(key) {
  const f = fails.get(key);
  if (f && Date.now() > f.until) fails.delete(key);
  return (fails.get(key)?.n ?? 0) >= 5;
}
export const failed = (key) => fails.set(key, { n: (fails.get(key)?.n ?? 0) + 1, until: Date.now() + 15 * 60 * 1000 });
export const passed = (key) => fails.delete(key);
