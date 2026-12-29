// Pure client-side V2 LightGBM + Bilingual TF-IDF + OOF Breed/State TE + Isotonic Calibration (<1ms, $0 server cost)

export interface TreeNode {
  v?: number;
  f?: number;
  t?: number;
  l?: TreeNode;
  r?: TreeNode;
}

export interface AdoptionBrowserModel {
  version?: string;
  feature_names: string[];
  trees: TreeNode[];
  calibration: { x: number[]; y: number[] };
  lookups: {
    global_mean: number;
    breed1_te: Record<string, number>;
    breed1_freq: Record<string, number>;
    state_te: Record<string, number>;
    state_freq: Record<string, number>;
    tfidf_intercept: number;
    tfidf_terms: Record<string, [number, number]>; // [idf, coef]
  };
  state_map: Record<string, string>;
  breed_map: Record<string, string>;
  cost_anchors_rm: {
    daily_kibble_dog: number;
    daily_kibble_cat: number;
    vaccine: number;
    deworm: number;
    sterilize_dog: number;
    sterilize_cat: number;
    minor_injury: number;
    serious_injury: number;
  };
}

export interface PetListingInput {
  type: 1 | 2;
  ageMonths: number;
  gender: 1 | 2 | 3;
  maturitySize: 1 | 2 | 3 | 4;
  furLength: 1 | 2 | 3;
  vaccinated: 1 | 2 | 3;
  dewormed: 1 | 2 | 3;
  sterilized: 1 | 2 | 3;
  health: 1 | 2 | 3;
  quantity: number;
  feeRm: number;
  videoAmt: number;
  photoAmt: number;
  breed1: number;
  breed2: number;
  isBlackCoat: boolean;
  numColors: number;
  stateId: number;
  name: string;
  description: string;
  // Optional V3 live browser ONNX vision features from Tab 1 Photo Coach
  visHasCover?: boolean;
  visPawpularity?: number;
  visBlur?: number;
  visOcclusion?: number;
  visEyes?: number;
  visFace?: number;
  visNear?: number;
}

export interface RiskPrediction {
  rawProbability: number;
  calibratedProbability: number;
  riskTier: "LOW" | "MODERATE" | "HIGH" | "CRITICAL";
  expectedDaysInCare: number;
  estimatedFoodRm: number;
  estimatedMedicalRm: number;
  totalEstimatedBurdenRm: number;
  urgencyScore: number;
  keyRiskDrivers: string[];
  inferenceMs: number;
}

let cachedModel: AdoptionBrowserModel | null = null;

export async function loadAdoptionModel(): Promise<AdoptionBrowserModel> {
  if (cachedModel) return cachedModel;
  const res = await fetch(`${import.meta.env.BASE_URL}models/adoption_risk_browser_model.json`);
  if (!res.ok) throw new Error(`Failed to load adoption risk model: ${res.status}`);
  cachedModel = (await res.json()) as AdoptionBrowserModel;
  return cachedModel;
}

function evalTree(node: TreeNode, feats: number[]): number {
  let cur = node;
  while (cur.v === undefined) {
    const val = feats[cur.f!];
    cur = val <= cur.t! ? cur.l! : cur.r!;
  }
  return cur.v;
}

function interpolateIsotonic(p: number, xs: number[], ys: number[]): number {
  if (xs.length === 0) return p;
  if (p <= xs[0]) return ys[0];
  if (p >= xs[xs.length - 1]) return ys[ys.length - 1];
  let lo = 0;
  let hi = xs.length - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (xs[mid] <= p) lo = mid;
    else hi = mid;
  }
  const t = (p - xs[lo]) / Math.max(xs[hi] - xs[lo], 1e-9);
  return ys[lo] + t * (ys[hi] - ys[lo]);
}

function computeBrowserTfidfProb(desc: string, lookups: AdoptionBrowserModel["lookups"]): number {
  const clean = (desc || "").toLowerCase().replace(/[^a-z0-9\s]+/g, " ").trim();
  if (!clean) return lookups.global_mean;
  const tokens = clean.split(/\s+/).filter(Boolean);
  const counts: Record<string, number> = {};
  for (let i = 0; i < tokens.length; i++) {
    const u = tokens[i];
    if (lookups.tfidf_terms[u]) counts[u] = (counts[u] || 0) + 1;
    if (i + 1 < tokens.length) {
      const bi = `${u} ${tokens[i + 1]}`;
      if (lookups.tfidf_terms[bi]) counts[bi] = (counts[bi] || 0) + 1;
    }
  }
  // Sublinear TF * IDF with L2 normalization (matches sklearn TfidfVectorizer(sublinear_tf=True))
  let normSq = 0;
  const weighted: [string, number][] = [];
  for (const [term, cnt] of Object.entries(counts)) {
    const idf = lookups.tfidf_terms[term][0];
    const w = (1 + Math.log(cnt)) * idf;
    normSq += w * w;
    weighted.push([term, w]);
  }
  if (normSq === 0) return 1 / (1 + Math.exp(-lookups.tfidf_intercept));
  const norm = Math.sqrt(normSq);
  let logit = lookups.tfidf_intercept;
  for (const [term, w] of weighted) {
    logit += (w / norm) * lookups.tfidf_terms[term][1];
  }
  return 1 / (1 + Math.exp(-logit));
}

export function predictAdoptionRisk(
  model: AdoptionBrowserModel,
  input: PetListingInput
): RiskPrediction {
  const t0 = performance.now();
  const age = Math.max(0, Math.min(240, input.ageMonths));
  const ageLog = Math.log1p(age);
  const qty = Math.max(1, Math.min(20, input.quantity));
  const fee = Math.max(0, Math.min(1000, input.feeRm));
  const photoAmt = Math.max(0, Math.min(30, input.photoAmt));
  const desc = (input.description || "").trim();
  const descLow = desc.toLowerCase();
  const words = desc ? desc.split(/\s+/).length : 0;
  const exclam = Math.min(20, (desc.match(/!/g) || []).length);
  const digits = Math.min(50, (desc.match(/\d/g) || []).length);
  const upperCnt = (desc.match(/[A-Z]/g) || []).length;
  const upperRatio = upperCnt / Math.max(desc.length, 1);

  const cleanName = (input.name || "").trim();
  const hasName =
    cleanName.length > 0 && !["no name", "unnamed", "none"].includes(cleanName.toLowerCase()) ? 1 : 0;

  const kwUrgent = /urgent|rescue|abandoned|injured|stray|help|vet|medical|tolong|bantu|cedera/.test(descLow) ? 1 : 0;
  const kwFriendly = /friendly|playful|sweet|gentle|loving|cute|active|litter|manja|comel|jinak/.test(descLow) ? 1 : 0;
  const kwContact = /whatsapp|sms|call|contact|pm|hubungi|01/.test(descLow) ? 1 : 0;
  const kwMalay = /kucing|anjing|manja|comel|rumah|tolong|bantu|vaksin|kembiri|percuma/.test(descLow) ? 1 : 0;

  const medicalNeeds =
    (input.vaccinated === 2 ? 1 : 0) +
    (input.dewormed === 2 ? 1 : 0) +
    (input.sterilized === 2 ? 1 : 0) +
    (input.health >= 2 ? 1 : 0);
  const medicalDone =
    (input.vaccinated === 1 ? 1 : 0) +
    (input.dewormed === 1 ? 1 : 0) +
    (input.sterilized === 1 ? 1 : 0);

  const bKey = String(input.breed1);
  const sKey = String(input.stateId);
  const lk = model.lookups;
  const breed1Freq = lk.breed1_freq[bKey] ?? 0;
  const stateFreq = lk.state_freq[sKey] ?? 0;
  const breed1Te = lk.breed1_te[bKey] ?? lk.global_mean;
  const stateTe = lk.state_te[sKey] ?? lk.global_mean;
  const tfidfProb = computeBrowserTfidfProb(desc, lk);

  // Exact feature order matching ml/train_adoption_risk.py V2
  const feats = [
    input.type,
    age,
    ageLog,
    age <= 3 ? 1 : 0,
    age > 3 && age < 12 ? 1 : 0,
    age >= 12 && age < 36 ? 1 : 0,
    age >= 36 ? 1 : 0,
    input.gender,
    input.maturitySize,
    input.furLength,
    input.vaccinated,
    input.dewormed,
    input.sterilized,
    input.health,
    qty,
    fee,
    Math.log1p(fee),
    fee > 0 ? 1 : 0,
    Math.max(0, Math.min(10, input.videoAmt)),
    photoAmt,
    photoAmt === 0 ? 1 : 0,
    photoAmt / Math.max(qty, 1),
    ageLog * input.type,
    ageLog * (input.sterilized === 1 ? 1 : 0),
    input.breed1,
    input.breed2,
    input.breed1 === 307 || input.breed2 > 0 ? 1 : 0,
    input.breed1 !== 307 && input.breed2 === 0 ? 1 : 0,
    input.isBlackCoat ? 1 : 0,
    input.numColors,
    input.stateId,
    Math.min(3000, desc.length),
    Math.min(500, words),
    Math.min(3000, desc.length) / Math.max(words, 1),
    exclam,
    digits,
    upperRatio,
    hasName,
    Math.min(40, cleanName.length),
    kwUrgent,
    kwFriendly,
    kwContact,
    kwMalay,
    medicalNeeds,
    medicalDone,
    breed1Freq,
    stateFreq,
    breed1Te,
    stateTe,
    tfidfProb,
    // V3 Multimodal Browser ONNX Vision features
    input.visHasCover ?? (photoAmt > 0) ? 1 : 0,
    input.visPawpularity ?? 38.0,
    input.visBlur ?? 0.5,
    input.visOcclusion ?? 0.5,
    input.visEyes ?? 0.5,
    input.visFace ?? 0.5,
    input.visNear ?? 0.5,
    (input.visPawpularity ?? 38.0) * Math.log1p(photoAmt),
  ];

  let margin = 0;
  for (let i = 0; i < model.trees.length; i++) {
    margin += evalTree(model.trees[i], feats);
  }
  const rawProb = 1 / (1 + Math.exp(-margin));
  const calProb = interpolateIsotonic(rawProb, model.calibration.x, model.calibration.y);

  const c = model.cost_anchors_rm;
  const dailyFood = input.type === 1 ? c.daily_kibble_dog : c.daily_kibble_cat;
  const expectedDays = 15 + 85 * calProb;
  const estimatedFoodRm = dailyFood * expectedDays;
  const estimatedMedicalRm =
    (input.vaccinated === 2 ? c.vaccine : 0) +
    (input.dewormed === 2 ? c.deworm : 0) +
    (input.sterilized === 2 ? (input.type === 1 ? c.sterilize_dog : c.sterilize_cat) : 0) +
    (input.health === 2 ? c.minor_injury : 0) +
    (input.health === 3 ? c.serious_injury : 0);
  const totalBurden = estimatedFoodRm + estimatedMedicalRm;

  const urgencyScore = Math.min(
    100,
    Math.round(calProb * 65 + Math.min(totalBurden / 750, 1) * 35)
  );

  const riskTier: RiskPrediction["riskTier"] =
    calProb >= 0.45 ? "CRITICAL" : calProb >= 0.32 ? "HIGH" : calProb >= 0.2 ? "MODERATE" : "LOW";

  const drivers: string[] = [];
  if (photoAmt === 0) drivers.push("Zero photos (+38% historical >100-day stay risk on PetFinder.my)");
  else if (photoAmt < 3) drivers.push("Fewer than 3 photos — adding clear portraits meaningfully speeds adoption");
  if (age >= 36) drivers.push("Senior pet (36+ months) — significantly lower organic adoption rate");
  else if (age >= 12) drivers.push("Adult pet (12–36 months) — 2.3× slower adoption than puppies/kittens");
  if (input.health >= 2) drivers.push("Medical/injury care needed — high immediate vet bill risk");
  if (input.sterilized === 2) drivers.push("Not yet sterilized — RM 90–150 voucher needed");
  if (input.breed1 === 307) drivers.push("Mixed/local breed — high benefit from Shelter Twin & Photo Coach");
  if (drivers.length === 0) drivers.push("Healthy young profile — strong adoption outlook");

  return {
    rawProbability: rawProb,
    calibratedProbability: calProb,
    riskTier,
    expectedDaysInCare: Math.round(expectedDays),
    estimatedFoodRm: Math.round(estimatedFoodRm),
    estimatedMedicalRm: Math.round(estimatedMedicalRm),
    totalEstimatedBurdenRm: Math.round(totalBurden),
    urgencyScore,
    keyRiskDrivers: drivers,
    inferenceMs: Math.round((performance.now() - t0) * 100) / 100,
  };
}
