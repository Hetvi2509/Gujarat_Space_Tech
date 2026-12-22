/**
 * Data access. Uses MongoDB when it is reachable; otherwise falls back to the
 * seed file in memory so the dashboard runs without a local mongod.
 * The query surface is identical either way, so index.js does not care which is live.
 */
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import mongoose from 'mongoose';
import { Yield } from './model.js';

const here = path.dirname(fileURLToPath(import.meta.url));
export const MONGO_URI = process.env.MONGO_URI || 'mongodb://127.0.0.1:27017/gujarat_wheat';

let memory = null;   // non-null means we are running without Mongo

function loadSeed() {
  return JSON.parse(fs.readFileSync(path.join(here, '..', 'seed.json'), 'utf8'));
}

export async function init({ seedIfEmpty = true } = {}) {
  try {
    await mongoose.connect(MONGO_URI, { serverSelectionTimeoutMS: 3000 });
    if (seedIfEmpty && (await Yield.countDocuments()) === 0) {
      await Yield.insertMany(loadSeed());
      console.log('mongo was empty — seeded from seed.json');
    }
    console.log(`storage: mongodb (${MONGO_URI})`);
    return 'mongo';
  } catch (e) {
    memory = loadSeed();
    console.warn(`storage: in-memory fallback — mongo unreachable (${e.message.split('\n')[0]})`);
    console.warn('  start mongod and restart to use the database.');
    return 'memory';
  }
}

export const usingMemory = () => memory !== null;

export async function allSeasons() {
  const s = memory ? [...new Set(memory.map((r) => r.season))] : await Yield.distinct('season');
  return s.sort();
}

export async function findBySeasons(seasons) {
  return memory
    ? memory.filter((r) => seasons.includes(r.season))
    : Yield.find({ season: { $in: seasons } }).lean();
}

export function metrics() {
  return JSON.parse(fs.readFileSync(path.join(here, '..', 'metrics.json'), 'utf8'));
}

export async function findByDistrict(district) {
  const rows = memory
    ? memory.filter((r) => r.district === district)
    : await Yield.find({ district }).lean();
  return [...rows].sort((a, b) => a.season.localeCompare(b.season));
}
