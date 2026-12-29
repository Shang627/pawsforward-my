import React, { useEffect, useState } from "react";
import {
  Activity,
  AlertCircle,
  Code2,
  ExternalLink,
  HeartHandshake,
  RefreshCw,
  ShieldAlert,
  Sparkles,
  Stethoscope,
} from "lucide-react";
import { COPY, Lang } from "../i18n";
import {
  AdoptionBrowserModel,
  loadAdoptionModel,
  PetListingInput,
  predictAdoptionRisk,
  RiskPrediction,
} from "../ml/adoptionRiskEngine";
import { VisionAnalysisResult } from "../ml/pawpularityOnnxEngine";

interface Props {
  lang: Lang;
  latestVision?: VisionAnalysisResult | null;
  onSimulatedDonate?: (amountRm: number, donorAction: string, targetPet: string) => void;
}

const DEFAULT_INPUT: PetListingInput = {
  type: 1,
  ageMonths: 28,
  gender: 1,
  maturitySize: 3,
  furLength: 1,
  vaccinated: 2,
  dewormed: 2,
  sterilized: 2,
  health: 2,
  quantity: 1,
  feeRm: 0,
  videoAmt: 0,
  photoAmt: 1,
  breed1: 307, // Mixed Breed
  breed2: 0,
  isBlackCoat: true,
  numColors: 1,
  stateId: 41326, // Selangor
  name: "Kopi",
  description:
    "Rescued stray adult dog with minor paw injury, gentle and shy. Tolong bantu kos makanan, vaksin dan kembiri di Selangor.",
};

export const RescueRiskTab: React.FC<Props> = ({ lang, latestVision, onSimulatedDonate }) => {
  const t = COPY[lang];
  const [model, setModel] = useState<AdoptionBrowserModel | null>(null);
  const [input, setInput] = useState<PetListingInput>({ ...DEFAULT_INPUT, visPawpularity: 30 });
  const [pred, setPred] = useState<RiskPrediction | null>(null);
  const [donatedAmount, setDonatedAmount] = useState<number | null>(null);
  const [copiedEmbed, setCopiedEmbed] = useState(false);

  useEffect(() => {
    loadAdoptionModel().then((m) => setModel(m));
  }, []);

  // Live V3 cross-modal link: auto-inject Tab 1's ONNX vision score when a valid pet photo is analyzed
  useEffect(() => {
    if (latestVision && !latestVision.isLikelyNonPet) {
      const getP = (k: string) => latestVision.attributes.find((a) => a.key === k)?.prob ?? 0.5;
      setInput((prev) => ({
        ...prev,
        visHasCover: true,
        visPawpularity: latestVision.pawpularityScore,
        visBlur: getP("Blur"),
        visOcclusion: getP("Occlusion"),
        visEyes: getP("Eyes"),
        visFace: getP("Face"),
        visNear: getP("Near"),
      }));
    }
  }, [latestVision]);

  useEffect(() => {
    if (!model) return;
    setPred(predictAdoptionRisk(model, input));
  }, [model, input]);

  const update = <K extends keyof PetListingInput>(k: K, v: PetListingInput[K]) => {
    setInput((prev) => ({ ...prev, [k]: v }));
    setDonatedAmount(null);
  };

  const applyPreset = (preset: "high_risk" | "young_kitten") => {
    if (preset === "high_risk") {
      setInput(DEFAULT_INPUT);
    } else {
      setInput({
        type: 2,
        ageMonths: 2,
        gender: 2,
        maturitySize: 1,
        furLength: 2,
        vaccinated: 1,
        dewormed: 1,
        sterilized: 2,
        health: 1,
        quantity: 1,
        feeRm: 0,
        videoAmt: 1,
        photoAmt: 5,
        breed1: 266, // Domestic Short Hair
        breed2: 0,
        isBlackCoat: false,
        numColors: 2,
        stateId: 41401, // KL
        name: "Luna",
        description:
          "Playful sweet 2-month-old kitten, litter trained, manja dan comel, super friendly with kids!",
      });
    }
    setDonatedAmount(null);
  };

  const tierColors: Record<RiskPrediction["riskTier"], string> = {
    CRITICAL: "bg-rose-100 text-rose-800 border-rose-300",
    HIGH: "bg-amber-100 text-amber-900 border-amber-300",
    MODERATE: "bg-sky-100 text-sky-900 border-sky-300",
    LOW: "bg-emerald-100 text-emerald-900 border-emerald-300",
  };

  return (
    <div className="space-y-6">
      <div className="rounded-2xl bg-gradient-to-r from-emerald-50 via-teal-50 to-cyan-50 border border-emerald-200/80 p-5 flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <div className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-emerald-800 bg-emerald-200/70 px-2.5 py-1 rounded-full mb-2">
            <Activity className="w-3.5 h-3.5" /> {t.hero2Badge}
          </div>
          <h2 className="text-xl font-bold text-slate-900">{t.hero2Title}</h2>
          <p className="text-sm text-slate-600 mt-1 max-w-2xl">{t.hero2Desc}</p>
        </div>
        <div className="flex gap-2 shrink-0">
          <button
            type="button"
            onClick={() => applyPreset("high_risk")}
            className="text-xs font-semibold px-3 py-2 rounded-xl bg-rose-600 hover:bg-rose-700 text-white transition"
          >
            Load High-Risk Stray
          </button>
          <button
            type="button"
            onClick={() => applyPreset("young_kitten")}
            className="text-xs font-semibold px-3 py-2 rounded-xl bg-white hover:bg-slate-100 text-slate-800 border border-slate-300 transition"
          >
            Load Easy-Adopt Kitten
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-6 bg-white rounded-2xl border border-slate-200 p-5 shadow-sm space-y-4">
          <h3 className="text-sm font-bold text-slate-900">
            New Rescue Listing Input (Zero External APIs • EN / BM TF-IDF)
          </h3>

          <div className="grid grid-cols-2 gap-3 text-sm">
            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1">Pet Name</label>
              <input
                type="text"
                value={input.name}
                onChange={(e) => update("name", e.target.value)}
                className="w-full border border-slate-300 rounded-lg px-3 py-1.5"
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1">Species</label>
              <select
                value={input.type}
                onChange={(e) => update("type", Number(e.target.value) as 1 | 2)}
                className="w-full border border-slate-300 rounded-lg px-3 py-1.5"
              >
                <option value={1}>Dog (Anjing)</option>
                <option value={2}>Cat (Kucing)</option>
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1">Primary Breed</label>
              <select
                value={input.breed1}
                onChange={(e) => update("breed1", Number(e.target.value))}
                className="w-full border border-slate-300 rounded-lg px-3 py-1.5"
              >
                {model?.breed_map ? (
                  Object.entries(model.breed_map).map(([id, name]) => (
                    <option key={id} value={Number(id)}>
                      {name}
                    </option>
                  ))
                ) : (
                  <option value={307}>Mixed Breed</option>
                )}
              </select>
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1">Malaysian State</label>
              <select
                value={input.stateId}
                onChange={(e) => update("stateId", Number(e.target.value))}
                className="w-full border border-slate-300 rounded-lg px-3 py-1.5"
              >
                {model
                  ? Object.entries(model.state_map).map(([id, name]) => (
                      <option key={id} value={Number(id)}>
                        {name}
                      </option>
                    ))
                  : <option value={41326}>Selangor</option>}
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1">
                Age (months): <strong>{input.ageMonths}m</strong>
              </label>
              <input
                type="range"
                min={1}
                max={120}
                value={input.ageMonths}
                onChange={(e) => update("ageMonths", Number(e.target.value))}
                className="w-full accent-emerald-600"
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1">
                Number of Photos: <strong>{input.photoAmt}</strong>
              </label>
              <input
                type="range"
                min={0}
                max={10}
                value={input.photoAmt}
                onChange={(e) => update("photoAmt", Number(e.target.value))}
                className="w-full accent-emerald-600"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1">Health Condition</label>
              <select
                value={input.health}
                onChange={(e) => update("health", Number(e.target.value) as 1 | 2 | 3)}
                className="w-full border border-slate-300 rounded-lg px-3 py-1.5"
              >
                <option value={1}>Healthy</option>
                <option value={2}>Minor Injury (+RM 120 vet)</option>
                <option value={3}>Serious Injury (+RM 450 vet)</option>
              </select>
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1">Sterilized</label>
              <select
                value={input.sterilized}
                onChange={(e) => update("sterilized", Number(e.target.value) as 1 | 2 | 3)}
                className="w-full border border-slate-300 rounded-lg px-3 py-1.5"
              >
                <option value={1}>Yes</option>
                <option value={2}>No (Needs Voucher)</option>
                <option value={3}>Not Sure</option>
              </select>
            </div>
            <div className="col-span-2">
              <label className="block text-xs font-medium text-slate-600 mb-1">
                Cover Photo Pawpularity (V3 Multimodal ONNX Link):{" "}
                <strong className="text-amber-700">{(input.visPawpularity ?? 38).toFixed(1)} / 100</strong>
                {latestVision && !latestVision.isLikelyNonPet && (
                  <span className="ml-2 text-[10px] bg-emerald-100 text-emerald-800 px-1.5 py-0.5 rounded">
                    Synced from Tab 1 ONNX
                  </span>
                )}
              </label>
              <input
                type="range"
                min={10}
                max={95}
                step={1}
                value={Math.round(input.visPawpularity ?? 38)}
                onChange={(e) => update("visPawpularity", Number(e.target.value))}
                className="w-full accent-amber-500"
              />
            </div>
          </div>

          <div className="flex flex-wrap gap-4 text-xs font-medium text-slate-700 pt-1">
            <label className="inline-flex items-center gap-1.5 cursor-pointer">
              <input
                type="checkbox"
                checked={input.isBlackCoat}
                onChange={(e) => update("isBlackCoat", e.target.checked)}
                className="accent-emerald-600"
              />
              Dark / Black Primary Coat
            </label>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">
              Listing Description (English / Bahasa Melayu — Scored by Browser TF-IDF)
            </label>
            <textarea
              rows={3}
              value={input.description}
              onChange={(e) => update("description", e.target.value)}
              className="w-full border border-slate-300 rounded-lg px-3 py-2 text-sm"
            />
          </div>
        </div>

        <div className="lg:col-span-6 space-y-4">
          {pred && (
            <>
              <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm space-y-4">
                <div className="flex items-center justify-between">
                  <div>
                    <div className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                      Calibrated &gt;100-Day Unadopted Risk
                    </div>
                    <div className="flex items-baseline gap-3 mt-1">
                      <span className="text-4xl font-extrabold text-slate-900">
                        {(pred.calibratedProbability * 100).toFixed(1)}%
                      </span>
                      <span
                        className={`text-xs font-bold px-2.5 py-0.5 rounded-full border ${
                          tierColors[pred.riskTier]
                        }`}
                      >
                        {pred.riskTier} PRIORITY
                      </span>
                    </div>
                  </div>
                  <div className="text-right">
                    <div className="text-xs text-slate-500">Urgency Score</div>
                    <div className="text-3xl font-extrabold text-emerald-700">
                      {pred.urgencyScore}
                      <span className="text-sm font-medium text-slate-400">/100</span>
                    </div>
                    <div className="text-[11px] text-slate-400">
                      Client JS: {pred.inferenceMs} ms
                    </div>
                  </div>
                </div>

                <div className="grid grid-cols-3 gap-3 pt-2 border-t border-slate-100">
                  <div className="rounded-xl bg-slate-50 p-3">
                    <div className="text-[11px] text-slate-500">Est. Food ({pred.expectedDaysInCare}d)</div>
                    <div className="text-lg font-bold text-slate-900">RM {pred.estimatedFoodRm}</div>
                  </div>
                  <div className="rounded-xl bg-slate-50 p-3">
                    <div className="text-[11px] text-slate-500">Est. Vet &amp; Sterilize</div>
                    <div className="text-lg font-bold text-slate-900">RM {pred.estimatedMedicalRm}</div>
                  </div>
                  <div className="rounded-xl bg-amber-50 border border-amber-200 p-3">
                    <div className="text-[11px] text-amber-800 font-medium">Total Care Burden</div>
                    <div className="text-lg font-extrabold text-amber-900">
                      RM {pred.totalEstimatedBurdenRm}
                    </div>
                  </div>
                </div>

                <div className="space-y-1.5">
                  <div className="text-xs font-semibold text-slate-700 flex items-center gap-1">
                    <AlertCircle className="w-3.5 h-3.5 text-amber-600" /> Key Model Risk Drivers
                  </div>
                  {pred.keyRiskDrivers.map((d, i) => (
                    <div key={i} className="text-xs text-slate-600 flex items-start gap-1.5">
                      <span>•</span>
                      <span>{d}</span>
                    </div>
                  ))}
                </div>
              </div>

              <div className="rounded-2xl border-2 border-dashed border-emerald-400 bg-white p-5 shadow-sm space-y-3">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold uppercase tracking-wider text-emerald-700 flex items-center gap-1.5">
                    <HeartHandshake className="w-4 h-4" /> PetFinder.my Embeddable Micro-Sponsor Widget
                  </span>
                  <span className="text-[11px] bg-slate-100 text-slate-600 px-2 py-0.5 rounded">
                    Simulated DuitNow QR / FPX
                  </span>
                </div>
                <p className="text-sm text-slate-700">
                  <strong>{input.name || "This rescue"}</strong> has{" "}
                  {[8, 11, 18].includes(Math.round(pred.calibratedProbability * 100)) ||
                  (Math.round(pred.calibratedProbability * 100) >= 80 &&
                    Math.round(pred.calibratedProbability * 100) <= 89)
                    ? "an"
                    : "a"}{" "}
                  <strong>{(pred.calibratedProbability * 100).toFixed(0)}%</strong> calibrated risk of waiting
                  &gt;100 days (est. care gap <strong>RM {pred.totalEstimatedBurdenRm}</strong>). Sponsor a milestone:
                </p>
                <div className="grid grid-cols-3 gap-2">
                  {[
                    { rm: 5, label: "2 Days Kibble", icon: Sparkles },
                    { rm: 15, label: "Deworming", icon: Stethoscope },
                    { rm: input.type === 1 ? 150 : 90, label: "Sterilize Voucher", icon: ShieldAlert },
                  ].map((item) => (
                    <button
                      key={item.label}
                      type="button"
                      onClick={() => {
                        setDonatedAmount(item.rm);
                        onSimulatedDonate?.(item.rm, item.label, input.name || "Rescue Pet");
                      }}
                      className="rounded-xl border border-emerald-200 hover:border-emerald-500 hover:bg-emerald-50 p-2.5 text-center transition"
                    >
                      <div className="text-base font-extrabold text-emerald-700">RM {item.rm}</div>
                      <div className="text-[11px] text-slate-600 mt-0.5">{item.label}</div>
                    </button>
                  ))}
                </div>
                <div className="rounded-xl bg-slate-50 border border-slate-200 p-2.5 text-[11px] text-slate-600 flex items-start gap-2">
                  <RefreshCw className="w-3.5 h-3.5 text-emerald-600 shrink-0 mt-0.5" />
                  <span>{t.rolloverNote}</span>
                </div>
                <div className="flex flex-wrap items-center justify-between gap-2 pt-1 border-t border-slate-100">
                  <button
                    type="button"
                    onClick={() => {
                      const baseHref = window.location.href.split("?")[0];
                      const iframeCode = `<iframe src="${baseHref}?embed=1&name=${encodeURIComponent(input.name || "Kopi")}&risk=${Math.round(pred.calibratedProbability * 100)}&burden=${pred.totalEstimatedBurdenRm}" width="100%" height="260" style="border:0;border-radius:16px;"></iframe>`;
                      navigator.clipboard?.writeText(iframeCode);
                      setCopiedEmbed(true);
                      setTimeout(() => setCopiedEmbed(false), 2500);
                    }}
                    className="inline-flex items-center gap-1.5 text-[11px] font-semibold px-3 py-1.5 rounded-lg bg-slate-100 hover:bg-slate-200 text-slate-800 transition"
                  >
                    <Code2 className="w-3.5 h-3.5" />
                    {copiedEmbed ? "Copied 1-Line PetFinder.my <iframe>!" : "Copy 1-Line PetFinder.my <iframe>"}
                  </button>
                  <a
                    href={`?embed=1&name=${encodeURIComponent(input.name || "Kopi")}&risk=${Math.round(pred.calibratedProbability * 100)}&burden=${pred.totalEstimatedBurdenRm}`}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 text-[11px] font-semibold text-emerald-700 hover:underline"
                  >
                    Open Live ?embed=1 Widget <ExternalLink className="w-3 h-3" />
                  </a>
                </div>
                {donatedAmount !== null && (
                  <div className="rounded-xl bg-emerald-600 text-white text-xs p-3 font-medium">
                    ✓ Simulated RM {donatedAmount} recorded on SHA-256 ledger for {input.name || "this pet"}!
                    Net after 1.5% FPX fee: RM {(donatedAmount * 0.985).toFixed(2)} (AI cost: RM 0.00).
                  </div>
                )}
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
};
