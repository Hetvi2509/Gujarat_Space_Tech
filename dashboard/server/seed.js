/** Explicit reseed of MongoDB from seed.json. Requires a reachable mongod. */
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import mongoose from 'mongoose';
import { MONGO_URI } from './store.js';
import { Yield } from './model.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const rows = JSON.parse(fs.readFileSync(path.join(here, '..', 'seed.json'), 'utf8'));

await mongoose.connect(MONGO_URI, { serverSelectionTimeoutMS: 5000 });
await Yield.deleteMany({});
await Yield.insertMany(rows);
console.log(`seeded ${await Yield.countDocuments()} documents into ${MONGO_URI}`);
await mongoose.disconnect();
