import React, { useEffect, useMemo, useState } from "react";
import {
  BarChart3,
  Calculator,
  CheckCircle2,
  Link2,
  ShieldAlert,
  ShieldCheck,
  Sliders,
  XCircle,
} from "lucide-react";
import { COPY, Lang } from "../i18n";
import {
  AntiFraudVerdict,
  evaluateAntiFraud,
  SubmittedRecord,
} from "../ml/antiFraudEngine";
import { LedgerEntry, verifyLedgerChain } from "../ml/hashChainLedger";

interface SimListing {
  id: string;
  r: string; // rescuer group
  sp: number;
  age: number;
  inj: number;
  p: number; // calibrated >100d risk
  b: number; // RM care burden
  y: number; // true historical >100d unadopted
  pw: number; // simulated popularity weight
}

interface Props {
  lang: Lang;
  latestDHash?: string;
  latestEmbedding?: number[];
  ledger: LedgerEntry[];
}

const INITIAL_REGISTRY: SubmittedRecord[] = [
  {
    id: "PF-9041",
    rescuerId: "rescuer_selangor_01",
    petName: "Historical Case 9041",
    dHashHex: "8f8e9c9c38706060",
    timestampMs: Date.now() - 3600 * 1000 * 5,
    urgencyScore: 78,
  },
];

function computeGini(values: number[]): number {
  const arr = [...values].sort((a, b) => a - b);
  const n = arr.length;
  const sum = arr.reduce((a, b) => a + b, 0);
  if (n === 0 || sum === 0) return 0;
  let num = 0;
  for (let i = 0; i < n; i++) num += (2 * (i + 1) - n - 1) * arr[i];
  return num / (n * sum);
}

export const AntiFraudImpactTab: React.FC<Props> = ({
  lang,
  latestDHash,
  latestEmbedding,
  ledger,
}) => {
  const t = COPY[lang];
  const [registry, setRegistry] = useState<SubmittedRecord[]>(INITIAL_REGISTRY);
  const [candidateHash, setCandidateHash] = useState(latestDHash || "8f8e9c9c38706060");
  const [useLatestEmb, setUseLatestEmb] = useState(false);
  const [rescuerId, setRescuerId] = useState("rescuer_kl_demo");
  const [velocity24h, setVelocity24h] = useState(2);
  const [verdict, setVerdict] = useState<AntiFraudVerdict | null>(null);
  const [chainValid, setChainValid] = useState<boolean | null>(null);

  // Live Interactive Fund-Allocation Simulator State (200 real anonymized listings!)
  const [simSample, setSimSample] = useState<SimListing[]>([]);
  const [budgetRm, setBudgetRm] = useState(10000);
  const [riskExponent, setRiskExponent] = useState(1.5);
  const [floorLambdaPct, setFloorLambdaPct] = useState(0);
  const [capPct, setCapPct] = useState(5);
  const [injectSpamRescuer, setInjectSpamRescuer] = useState(false);
  const [dupCosineThresh, setDupCosineThresh] = useState(0.6096);

  useEffect(() => {
    fetch(`${import.meta.env.BASE_URL}models/allocation_sim_sample.json`)
      .then((r) => (r.ok ? r.json() : []))
      .then((rows) => setSimSample(rows))
      .catch(() => {});
    fetch(`${import.meta.env.BASE_URL}models/shelter_twins_and_ood.json`)
      .then((r) => (r.ok ? r.json() : null))
      .then((b) => {
        if (b?.duplicate_cosine_threshold) setDupCosineThresh(b.duplicate_cosine_threshold);
      })
      .catch(() => {});
  }, []);

  const liveSim = useMemo(() => {
    if (simSample.length === 0) return null;
    const rows: SimListing[] = [...simSample];
    if (injectSpamRescuer) {
      // Inject 25 adversarial high-risk listings under ONE spam rescuer (y: 0 so spam NEVER inflates true rescue impact!)
      for (let i = 0; i < 25; i++) {
        rows.push({
          id: `SPAM-${i + 1}`,
          r: "SPAM_ATTACKER",
          sp: 1,
          age: 48,
          inj: 1,
          p: 0.72,
          b: 650,
          y: 0,
          pw: 0.5,
        });
      }
    }

    const n = rows.length;
    const popSum = rows.reduce((s, r) => s + r.pw, 0);
    const allocPop = rows.map((r) => (budgetRm * r.pw) / popSum);
    const allocUni = rows.map(() => budgetRm / n);

    const rawW = rows.map((r) => Math.pow(Math.max(r.p, 0.01), riskExponent) * Math.sqrt(Math.max(r.b, 1)));
    const wSum = rawW.reduce((a, b) => a + b, 0);
    const lam = floorLambdaPct / 100;
    const allocAiUncapped = rawW.map((w) => lam * (budgetRm / n) + (1 - lam) * ((budgetRm * w) / wSum));

    // Apply per-rescuer cap iteratively
    const allocAi = [...allocAiUncapped];
    const maxPer = (budgetRm * capPct) / 100;
    for (let iter = 0; iter < 8; iter++) {
      const totals: Record<string, number> = {};
      for (let i = 0; i < n; i++) totals[rows[i].r] = (totals[rows[i].r] || 0) + allocAi[i];
      let anyOver = false;
      const over = new Array(n).fill(false);
      for (let i = 0; i < n; i++) {
        if (totals[rows[i].r] > maxPer + 1e-4) {
          anyOver = true;
          over[i] = true;
          allocAi[i] *= maxPer / totals[rows[i].r];
        }
      }
      if (!anyOver) break;
      const used = allocAi.reduce((a, b) => a + b, 0);
      const deficit = budgetRm - used;
      let underW = 0;
      for (let i = 0; i < n; i++) if (!over[i]) underW += rawW[i];
      if (underW > 0 && deficit > 1e-4) {
        for (let i = 0; i < n; i++) if (!over[i]) allocAi[i] += (deficit * rawW[i]) / underW;
      }
    }

    const summarize = (alloc: number[]) => {
      let unadopted = 0;
      let seniors = 0;
      const byRescuer: Record<string, number> = {};
      const ratios: number[] = [];
      for (let i = 0; i < n; i++) {
        if (rows[i].y === 1) unadopted += alloc[i];
        if (rows[i].age >= 36) seniors += alloc[i];
        byRescuer[rows[i].r] = (byRescuer[rows[i].r] || 0) + alloc[i];
        ratios.push(alloc[i] / Math.max(rows[i].b, 1));
      }
      const maxR = Math.max(...Object.values(byRescuer));
      const spamShare = ((byRescuer["SPAM_ATTACKER"] || 0) / budgetRm) * 100;
      return {
        unadoptedPct: (unadopted / budgetRm) * 100,
        seniorsPct: (seniors / budgetRm) * 100,
        maxRescuerPct: (maxR / budgetRm) * 100,
        spamSharePct: spamShare,
        gini: computeGini(ratios),
      };
    };

    return {
      pop: summarize(allocPop),
      uni: summarize(allocUni),
      aiUncapped: summarize(allocAiUncapped),
      aiCapped: summarize(allocAi),
      nListings: n,
    };
  }, [simSample, budgetRm, riskExponent, floorLambdaPct, capPct, injectSpamRescuer]);

  const runFraudTest = () => {
    const hashToUse = candidateHash.trim() || "1234567890abcdef";
    const embToUse = useLatestEmb ? latestEmbedding : undefined;
    const v = evaluateAntiFraud(hashToUse, embToUse, rescuerId, velocity24h, registry, dupCosineThresh);
    setVerdict(v);
    if (v.status !== "BLOCKED_DUPLICATE") {
      setRegistry((prev) => [
        {
          id: `PF-${9043 + prev.length}`,
          rescuerId,
          petName: "Submitted Test Pet",
          dHashHex: hashToUse,
          embedding: embToUse,
          timestampMs: Date.now(),
          urgencyScore: 70,
        },
        ...prev,
      ]);
    }
  };

  return (
    <div className="space-y-6">
      {/* Section 1: LIVE Interactive Fund-Allocation Simulator (200 Real Listings) */}
      <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-lg font-bold text-slate-900 flex items-center gap-2">
              <Sliders className="w-5 h-5 text-emerald-600" />
              Live Interactive Fund-Allocation Simulator (200 Real Anonymized PetFinder.my Listings)
            </h2>
            <p className="text-xs text-slate-600 mt-0.5">
              Recalculates live in your browser on real nested-CV out-of-fold predictions. Toggle the
              adversarial spam rescuer to see the per-rescuer cap protect donor funds in real time.
            </p>
          </div>
          <label className="inline-flex items-center gap-2 text-xs font-bold px-3 py-2 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 cursor-pointer">
            <input
              type="checkbox"
              checked={injectSpamRescuer}
              onChange={(e) => setInjectSpamRescuer(e.target.checked)}
              className="accent-rose-600"
            />
            Inject Spam Rescuer (+25 High-Risk Listings)
          </label>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-4 gap-4 text-xs">
          <div>
            <label className="block font-semibold text-slate-700 mb-1">
              Total Pool Budget: <strong>RM {budgetRm.toLocaleString()}</strong>
            </label>
            <input
              type="range"
              min={2000}
              max={50000}
              step={1000}
              value={budgetRm}
              onChange={(e) => setBudgetRm(Number(e.target.value))}
              className="w-full accent-emerald-600"
            />
          </div>
          <div>
            <label className="block font-semibold text-slate-700 mb-1">
              Risk Priority Exponent (α): <strong>{riskExponent.toFixed(1)}</strong>
            </label>
            <input
              type="range"
              min={0}
              max={2.5}
              step={0.1}
              value={riskExponent}
              onChange={(e) => setRiskExponent(Number(e.target.value))}
              className="w-full accent-emerald-600"
            />
          </div>
          <div>
            <label className="block font-semibold text-slate-700 mb-1">
              Base Safety Floor (λ): <strong>{floorLambdaPct}%</strong>
            </label>
            <input
              type="range"
              min={0}
              max={100}
              step={5}
              value={floorLambdaPct}
              onChange={(e) => setFloorLambdaPct(Number(e.target.value))}
              className="w-full accent-emerald-600"
            />
          </div>
          <div>
            <label className="block font-semibold text-slate-700 mb-1">
              Per-Rescuer Cap: <strong>{capPct}%</strong> (RM {((budgetRm * capPct) / 100).toFixed(0)})
            </label>
            <input
              type="range"
              min={2}
              max={15}
              step={1}
              value={capPct}
              onChange={(e) => setCapPct(Number(e.target.value))}
              className="w-full accent-emerald-600"
            />
          </div>
        </div>

        {liveSim && (
          <div className="space-y-3">
            {injectSpamRescuer && (
              <div className="rounded-xl bg-amber-50 border border-amber-300 p-3 text-xs text-amber-950 font-medium">
                <strong>Adversarial Cap Proof:</strong> Without cap, SPAM_ATTACKER captures{" "}
                <strong>{liveSim.aiUncapped.spamSharePct.toFixed(1)}%</strong> (RM{" "}
                {((budgetRm * liveSim.aiUncapped.spamSharePct) / 100).toFixed(0)}). With our {capPct}% cap,
                attacker is throttled to <strong>{liveSim.aiCapped.spamSharePct.toFixed(1)}%</strong> — protecting{" "}
                <strong>
                  RM {((budgetRm * (liveSim.aiUncapped.spamSharePct - liveSim.aiCapped.spamSharePct)) / 100).toFixed(0)}
                </strong>{" "}
                for legitimate rescues!
              </div>
            )}
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left border-collapse">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-2 pr-3">Allocation Policy ({liveSim.nListings} Listings)</th>
                    <th className="py-2 pr-3">Budget to True &gt;100d Unadopted</th>
                    <th className="py-2 pr-3">Budget to Seniors (36m+)</th>
                    <th className="py-2 pr-3">Max Single Rescuer Share</th>
                    <th className="py-2 pr-3">Need-Weighted Gini</th>
                  </tr>
                </thead>
                <tbody>
                  {[
                    { name: "Simulated Popularity Baseline", d: liveSim.pop, hi: false },
                    { name: "Uniform Split (Primary Control)", d: liveSim.uni, hi: false },
                    { name: `PawsForward AI (α=${riskExponent.toFixed(1)}, ${capPct}% Cap)`, d: liveSim.aiCapped, hi: true },
                  ].map((r) => (
                    <tr
                      key={r.name}
                      className={`border-b border-slate-100 ${r.hi ? "bg-emerald-50/70 font-bold text-emerald-950" : "text-slate-700"}`}
                    >
                      <td className="py-2.5 pr-3">{r.name}</td>
                      <td className="py-2.5 pr-3">{r.d.unadoptedPct.toFixed(1)}%</td>
                      <td className="py-2.5 pr-3">{r.d.seniorsPct.toFixed(1)}%</td>
                      <td className="py-2.5 pr-3">{r.d.maxRescuerPct.toFixed(1)}%</td>
                      <td className="py-2.5 pr-3">{r.d.gini.toFixed(3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>

      {/* Section 2: Dual-Layer Anti-Fraud Sandbox */}
      <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm space-y-4">
        <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-2">
          <div>
            <h2 className="text-lg font-bold text-slate-900 flex items-center gap-2">
              <ShieldCheck className="w-5 h-5 text-emerald-600" />
              Dual-Layer Anti-Fraud Sandbox (64-bit dHash + Trained 960-d Backbone Embedding)
            </h2>
            <p className="text-xs text-slate-600 mt-0.5">
              Catches exact duplicates via dHash, cropped/rotated re-uploads via trained 960-d cosine similarity, and burst spam via velocity limits.
            </p>
          </div>
          {latestDHash && (
            <button
              type="button"
              onClick={() => {
                setCandidateHash(latestDHash);
                setUseLatestEmb(true);
              }}
              className="text-xs font-semibold px-3 py-1.5 rounded-lg bg-amber-100 text-amber-900 hover:bg-amber-200"
            >
              Load Uploaded Photo Fingerprint
            </button>
          )}
        </div>

        <div className="grid grid-cols-1 md:grid-cols-4 gap-3 text-sm items-end">
          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">Photo dHash (64-bit Hex)</label>
            <input
              type="text"
              value={candidateHash}
              onChange={(e) => {
                setCandidateHash(e.target.value);
                setUseLatestEmb(false);
              }}
              className="w-full font-mono text-xs border border-slate-300 rounded-lg px-3 py-2"
            />
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">Rescuer ID</label>
            <input
              type="text"
              value={rescuerId}
              onChange={(e) => setRescuerId(e.target.value)}
              className="w-full text-xs border border-slate-300 rounded-lg px-3 py-2"
            />
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">
              Listings in 24h: <strong>{velocity24h}</strong>
            </label>
            <input
              type="range"
              min={1}
              max={20}
              value={velocity24h}
              onChange={(e) => setVelocity24h(Number(e.target.value))}
              className="w-full accent-slate-900"
            />
          </div>
          <button
            type="button"
            onClick={runFraudTest}
            className="bg-slate-900 hover:bg-slate-800 text-white font-semibold py-2 px-4 rounded-xl text-xs transition"
          >
            Submit Listing &amp; Test Guard
          </button>
        </div>

        <div className="flex flex-wrap gap-2 text-xs">
          <button
            type="button"
            onClick={() => {
              setCandidateHash("8f8e9c9c38706060");
              setUseLatestEmb(false);
              setVelocity24h(1);
            }}
            className="px-2.5 py-1 rounded-lg bg-rose-50 text-rose-700 border border-rose-200 hover:bg-rose-100"
          >
            Preset: Duplicate Photo Attack
          </button>
          <button
            type="button"
            onClick={() => {
              setCandidateHash(Math.floor(Math.random() * 1e15).toString(16).padStart(16, "a").slice(0, 16));
              setUseLatestEmb(false);
              setVelocity24h(14);
            }}
            className="px-2.5 py-1 rounded-lg bg-amber-50 text-amber-800 border border-amber-200 hover:bg-amber-100"
          >
            Preset: Bot Velocity Burst (14/24h)
          </button>
        </div>

        {verdict && (
          <div
            className={`rounded-xl border p-4 text-sm flex items-start gap-3 ${
              verdict.status === "BLOCKED_DUPLICATE"
                ? "bg-rose-50 border-rose-300 text-rose-900"
                : verdict.status === "REVIEW_QUEUE"
                ? "bg-amber-50 border-amber-300 text-amber-900"
                : "bg-emerald-50 border-emerald-300 text-emerald-900"
            }`}
          >
            {verdict.status === "BLOCKED_DUPLICATE" ? (
              <XCircle className="w-5 h-5 shrink-0 mt-0.5 text-rose-600" />
            ) : verdict.status === "REVIEW_QUEUE" ? (
              <ShieldAlert className="w-5 h-5 shrink-0 mt-0.5 text-amber-600" />
            ) : (
              <CheckCircle2 className="w-5 h-5 shrink-0 mt-0.5 text-emerald-600" />
            )}
            <div className="space-y-1">
              <div className="font-bold">
                Verdict: {verdict.status} • Fraud Risk: {verdict.riskScore}/100 • Fund Multiplier:{" "}
                {verdict.allocationMultiplier * 100}%
              </div>
              {verdict.flags.map((f, i) => (
                <p key={i} className="text-xs">{f}</p>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Section 3: Session SHA-256 Ledger */}
      <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-lg font-bold text-slate-900 flex items-center gap-2">
            <Link2 className="w-5 h-5 text-sky-600" />
            {t.ledgerTitle}
          </h2>
          <button
            type="button"
            onClick={async () => setChainValid(await verifyLedgerChain(ledger))}
            className="text-xs font-semibold px-3 py-1.5 rounded-lg bg-sky-600 hover:bg-sky-700 text-white transition"
          >
            {t.verifyLedger}
          </button>
        </div>

        {chainValid !== null && (
          <div
            className={`text-xs font-semibold px-3 py-2 rounded-lg ${
              chainValid
                ? "bg-emerald-50 text-emerald-800 border border-emerald-200"
                : "bg-rose-50 text-rose-800 border border-rose-200"
            }`}
          >
            {chainValid ? `✓ ${t.ledgerVerified}` : "✗ Ledger integrity check failed!"}
          </div>
        )}

        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 pr-3">#</th>
                <th className="py-2 pr-3">Action (Simulated)</th>
                <th className="py-2 pr-3">Target Historical Case</th>
                <th className="py-2 pr-3">Gross / Net (RM)</th>
                <th className="py-2 pr-3">SHA-256 Block Hash</th>
              </tr>
            </thead>
            <tbody>
              {ledger.map((e) => (
                <tr key={e.index} className="border-b border-slate-100">
                  <td className="py-2 pr-3 font-mono font-bold text-slate-700">{e.index}</td>
                  <td className="py-2 pr-3 text-slate-800">{e.donorAction}</td>
                  <td className="py-2 pr-3 text-slate-700">{e.targetPet}</td>
                  <td className="py-2 pr-3 font-semibold text-emerald-700">
                    RM {e.amountRm} → RM {e.netToAnimalRm.toFixed(2)}
                  </td>
                  <td className="py-2 pr-3 font-mono text-[11px] text-slate-500">{e.hash.slice(0, 18)}…</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Section 4: Honest 3-Stage Deployment Cost & Operations Breakdown */}
      <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm space-y-3">
        <h2 className="text-lg font-bold text-slate-900 flex items-center gap-2">
          <Calculator className="w-5 h-5 text-indigo-600" />
          Honest 3-Stage Cost Breakdown: Zero Server-Side AI Inference Cost
        </h2>
        <p className="text-xs text-slate-600">
          AI vision and risk inference always run in the user&apos;s browser (<strong>$0.00/mo AI server bills</strong>).
          Below we transparently separate AI inference from non-AI hosting, payment rail, and database costs per 1,000 MAU:
        </p>
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 pr-3">Deployment Stage</th>
                <th className="py-2 pr-3">Server AI Inference</th>
                <th className="py-2 pr-3">Hosting &amp; DB / 1k MAU</th>
                <th className="py-2 pr-3">Payment &amp; Security Scope</th>
              </tr>
            </thead>
            <tbody>
              <tr className="border-b border-slate-100 bg-emerald-50/50">
                <td className="py-2.5 pr-3 font-bold">1. Hackathon Prototype (Live Now)</td>
                <td className="py-2.5 pr-3 font-bold text-emerald-700">$0.00 / mo</td>
                <td className="py-2.5 pr-3">$0.00 (GitHub Pages CDN)</td>
                <td className="py-2.5 pr-3">Simulated checkout + browser session SHA-256 ledger</td>
              </tr>
              <tr className="border-b border-slate-100">
                <td className="py-2.5 pr-3 font-bold">2. Small Shelter Pilot (1k–5k MAU)</td>
                <td className="py-2.5 pr-3 font-bold text-emerald-700">$0.00 / mo</td>
                <td className="py-2.5 pr-3">$0–$5 / mo (Cloudflare Workers + D1)</td>
                <td className="py-2.5 pr-3">Real FPX/DuitNow webhook (~1.5% fee) + server-signed ledger + rescuer ID verification</td>
              </tr>
              <tr>
                <td className="py-2.5 pr-3 font-bold">3. Full PetFinder.my Production (50k+ MAU)</td>
                <td className="py-2.5 pr-3 font-bold text-emerald-700">$0.00 / mo</td>
                <td className="py-2.5 pr-3">~$20–$50 / mo (Managed Postgres + CDN)</td>
                <td className="py-2.5 pr-3">Automated payout reconciliation, vet-clinic voucher verification &amp; human abuse review</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
