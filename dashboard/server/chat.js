/**
 * Help assistant: rule-based, no external service. It answers three kinds of message
 * (small talk, yield figures, questions about the site) and declines everything else.
 */
// ponytail: keyword rules only understand phrasings listed here; put an LLM behind
// this same reply() if free-form questions matter more than cost and privacy.
import { options, build } from './report.js';

const MORE = 'Would you like to ask anything else?';
const REFUSE = `I can only provide you with answers related to this website and Gujarat wheat yield: forecasts, districts, reports, data sources and how to use the site. ${MORE}`;

// Small talk must be the whole message, so "hi, who won the match" is not waved through.
const TALK = [
  [/(hi+|hello|hey+|namaste|good (morning|afternoon|evening))( there)?/, 'Hello! Ask me about wheat yields, reports or anything on Samriddhi.'],
  [/((hi|hello|hey) )?(how are (you|u)( doing)?( today)?|how r u|hows it going|how do you do)/, 'I am doing well, thank you for asking. How can I help you today?'],
  [/((hi|hello|hey) )?(whats up|what is up|sup|wassup)/, 'Not much, just here to help with wheat yields. What would you like to know?'],
  [/(who|what) are (you|u)|whats your name|what is your name|are you (a )?(bot|human|real)/, 'I am the help assistant for this website. I am an automated program, not a person.'],
  [/(what can you (do|answer)|help( me)?|what can i ask( you)?)/, 'You can ask things like "yield in Anand 2025-26", "highest yield district", "how do I download a report" or "what is feature drift".'],
  [/(ok |okay )?(thanks|thank you|thankyou|thx)( so much| very much| a lot)?/, `You are welcome. ${MORE}`],
  [/(bye|goodbye|see (you|ya)|good night|no|nope|no thanks|nothing( else)?|thats all)/, 'Alright. Have a good day!'],
  [/(yes|yeah|yep|sure)/, 'Please go ahead with your question.'],
  [/(ok|okay|nice|great|good|cool|awesome)/, MORE],
  [/(i am|im) (fine|good|great|well|doing well)( thanks| thank you)?/, 'Glad to hear it. What would you like to know?'],
  [/(have a (nice|good) day)/, 'Thank you, you too!'],
];

// Questions about the site. Patterns are deliberately specific: a loose word lets other topics in.
const SITE = [
  [/new analysis|(generate|create|make|get|download|run)\b.*\b(report|analysis)|\b(pdf|csv)\b|\breports?\b/, 'Press "New analysis" at the top of the sidebar, choose the whole state or one district and a crop season, then press "Run analysis". You can then download the report as PDF or CSV.'],
  [/forecast map|district map|\b(rotate|turn|tilt)\b.*\bmap\b/, 'The Forecast map shows every district for a season. Drag to turn the map and click a district to see its history.'],
  [/operational forecast/, 'Operational forecast shows the state figure issued on 15 January, its likely range, and how earlier forecasts compared with published yields.'],
  [/diagnostic/, 'Diagnostics explains how unusual a season looks from satellite data, the crop canopy, February-March heat and which districts move together.'],
  [/(government|govt) resources?|data sources?|where.*\b(data|numbers|figures)\b.*\b(come|from)|which (data|satellites?)/, 'The main sources are DES yield records, MODIS and Sentinel satellite data, ERA5-Land weather and NRSC land cover. The "Government resources" page in the sidebar lists them all with links.'],
  [/\bdrift\b|z.?scores?/, 'Feature drift measures how different this season\'s satellite readings are from the seasons the model learned from. The higher it is, the wider the forecast range.'],
  [/(confidence|prediction|forecast) (interval|range)|\b(80|90) ?(%|percent)? interval|\binterval\b/, 'The interval is the range the yield is expected to fall in. A 90% interval should contain the actual yield about nine times in ten.'],
  [/long.?term trend|yield trend|trend line|what is (the )?trend$/, 'The long-term trend is where the yield would be if it simply continued its past rise. The forecast adjusts it using satellite data.'],
  [/\bndvi\b|\bcanopy\b|greenness/, 'NDVI is a satellite measure of how green and dense the crop is. A greener crop does not always mean a higher yield.'],
  [/\b(heat|temperature).*\b(wheat|crop|yield|forecast|season)|\b(wheat|crop|yield).*\bheat\b|february.*march/, 'Heat in February and March affects grain filling. It happens after the 15 January forecast, so the forecast cannot see it.'],
  [/how.*(forecast|prediction|model).*(work|made|calculated)|how do you (forecast|predict)|\bmethod(ology)?\b/, 'Each forecast starts from the district\'s long-term trend and adjusts it using satellite readings available by 15 January.'],
  [/when.*(forecast|issued)|forecast date|15 january/, 'Forecasts are issued on 15 January, a few months before harvest.'],
  [/official (figure|statistic|estimate|data)|is (this|it) official/, 'No. These are research estimates, not official crop statistics.'],
  [/t\/ha|tonnes? per hectare|what unit/, 'Yield is given in tonnes per hectare (t/ha).'],
  [/\brabi\b|crop season|which seasons?|what years/, 'Wheat is a rabi crop, sown around November and harvested around April. The site covers 2005-06 to 2025-26.'],
  [/district.*(missing|not (shown|listed)|grey)|missing district/, 'Districts with very little wheat are left out because their reported yields are too noisy to model.'],
  [/log ?out|sign ?out/, 'Use the "Sign out" button at the bottom of the sidebar.'],
  [/sign ?up|create.*account|register|log ?in|sign ?in/, 'On the sign-in page, choose "Create an account" and enter your name, email and a password of at least 8 characters.'],
  [/password/, 'There is no password reset on the site yet. Please ask the person who runs it.'],
  [/(collapse|hide|shrink).*(sidebar|menu)|sidebar/, 'The "Collapse" button at the bottom of the sidebar shrinks it to icons.'],
  [/(wheat|crop|market) prices?|\bmandi\b/, 'This site does not carry prices. AGMARKNET (agmarknet.gov.in) publishes daily market prices.'],
  [/what (is|does) this (web ?site|site|dashboard|platform|project)|about (this|the) (web ?site|site|dashboard|project)|samriddhi/, 'Samriddhi gives mid-season wheat yield forecasts for Gujarat by district and for the state, with the diagnostics needed to judge them.'],
];

const ALIASES = { ahmedabad: 'Ahmadabad', dahod: 'Dohad', kutch: 'Kachchh', kutchh: 'Kachchh', mehsana: 'Mahesana',
  banaskantha: 'Banas kantha', sabarkantha: 'Sabar kantha', panchmahal: 'Panch mahals', panchmahals: 'Panch mahals',
  'panch mahal': 'Panch mahals', dwarka: 'Devbhumi dwarka', somnath: 'Gir somnath', baroda: 'Vadodara', 'chhota udaipur': 'Chhotaudepur' };

const clean = (text) => text.toLowerCase().replace(/['’]/g, '').replace(/[?!.,]+(?=\s|$)/g, ' ').replace(/\s+/g, ' ').trim();

function seasonIn(text, seasons) {                 // seasons are newest first, "2025-2026"
  const m = /\b((?:19|20)\d\d)(?:\s*[-–/]\s*(\d\d(?:\d\d)?))?\b/.exec(text);
  if (m) return seasons.find((s) => s.startsWith(m[1])) ?? null;
  return /last season|previous season/.test(text) ? seasons[1] : seasons[0];
}

async function figures(text, user) {
  const { seasons, districts } = await options();
  const names = [...districts.flatMap((d) => [[d.value.toLowerCase(), d.value], [d.label.toLowerCase(), d.value]]), ...Object.entries(ALIASES)];
  const hit = names.find(([n]) => new RegExp(`\\b${n}\\b`).test(text));
  const district = hit?.[1] ?? '';

  const asks = /\b(yields?|production|wheat area|forecast)\b/.test(text) && !/weather|rain/.test(text);
  const ranking = /(highest|best|top|most|lowest|least|worst)\b.*\b(yield|district)/.exec(text);
  const where = district || /\b(gujarat|state)\b/.test(text);
  const bare = hit && text === hit[0];
  // "yield" alone is too loose ("bond yield"): it needs a place, a season, or the word wheat.
  if (!(ranking || bare || (asks && (where || /\bwheat\b|(19|20)\d\d|season/.test(text))))) return null;

  const season = seasonIn(text, seasons);
  if (!season) return `I have data for 2005-06 to 2025-26 only. ${MORE}`;
  const report = await build({ district: ranking ? '' : district, season, user });
  const short = `${season.slice(0, 4)}-${season.slice(7)}`;

  if (ranking) {
    const list = report.sections.find((s) => s.heading === 'District-wise results').table.rows;
    const low = /lowest|least|worst/.test(ranking[1]);
    const [, name, value] = low ? list.at(-1) : list[0];
    return `${name} has the ${low ? 'lowest' : 'highest'} wheat yield in ${short}: ${value} t/ha. ${MORE}`;
  }
  const [first, ...rest] = report.sections[0].text;
  const row = (start) => report.sections[0].table.rows.find((r) => r[0].startsWith(start))?.[1];
  const extra = /production/.test(text) ? `Production (yield x area) is about ${row('Production')} tonnes.`
    : /area/.test(text) ? `Wheat area is ${row('Wheat area')} hectares.`
      : rest.find((t) => t.startsWith('With 90'));
  return [first, extra, 'For the full report, use "New analysis".'].filter(Boolean).join(' ');
}

export async function reply(message, user) {
  const text = clean(message);
  const talk = TALK.find(([p]) => new RegExp(`^(?:${p.source})$`).test(text));
  if (talk) return talk[1];

  if (/accura|rmse|\br2\b|how (good|reliable|correct)|which model/.test(text) && /model|forecast|prediction|rmse|accura/.test(text)) {
    return user.role === 'superadmin'
      ? 'Detailed model accuracy is on the "Model accuracy" page in your sidebar.'
      : 'Detailed model accuracy is limited to administrators. The Operational forecast page shows how past forecasts compared with published yields.';
  }
  const site = SITE.find(([p]) => p.test(text));
  // "how do I download the yield report" is about the site; "yield in Anand" is about figures
  if (site && /\b(how (do|can|to)|where|what (is|does))\b/.test(text)) return site[1];
  return (await figures(text, user)) ?? site?.[1] ?? REFUSE;
}
