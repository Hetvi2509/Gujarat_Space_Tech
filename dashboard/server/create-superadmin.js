/** Create a superadmin account. This is the only way to make one: signup only makes users. */
import readline from 'readline/promises';
import { createUser, invalid } from './auth.js';

const rl = readline.createInterface({ input: process.stdin, output: process.stdout });
const lines = rl[Symbol.asyncIterator]();
const ask = async (q) => { process.stdout.write(q); return (await lines.next()).value ?? ''; };
const account = {
  name: await ask('Name: '),
  email: await ask('Email: '),
  password: await ask('Password (min 8 characters, shown as you type): '),
};
rl.close();

const problem = invalid(account) || (!(await createUser(account, 'superadmin')) && 'That email already has an account.');
if (problem) { console.error(problem); process.exit(1); }
console.log('Superadmin created.');
