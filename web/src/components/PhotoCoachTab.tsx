import React, { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Award,
  Camera,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Circle,
  Download,
  Eye,
  Heart,
  ShieldAlert,
  Sparkles,
  Upload,
} from "lucide-react";
import { COPY, Lang } from "../i18n";
import {
  analyzePetPhoto,
  cosineSim,
  loadTwinsAndOodBundle,
  ShelterTwinProfile,
  VisionAnalysisResult,
} from "../ml/pawpularityOnnxEngine";

interface Props {
  lang: Lang;
  results: VisionAnalysisResult[];
  setResults: React.Dispatch<React.SetStateAction<VisionAnalysisResult[]>>;
  selectedIdx: number;
  setSelectedIdx: React.Dispatch<React.SetStateAction<number>>;
  unlockedHd: boolean;
  setUnlockedHd: React.Dispatch<React.SetStateAction<boolean>>;
  twinSpeciesFilter: "All" | "Dog" | "Cat";
  setTwinSpeciesFilter: React.Dispatch<React.SetStateAction<"All" | "Dog" | "Cat">>;
  fundedMilestones: Record<string, boolean>;
  onFundMilestone: (milestoneKey: string, amountRm: number, label: string, targetPet: string) => void;
  onAnalysisComplete?: (result: VisionAnalysisResult) => void;
  onSimulatedDonate?: (amountRm: number, donorAction: string, targetPet: string) => void;
}

export const PhotoCoachTab: React.FC<Props> = ({
  lang,
  results,
  setResults,
  selectedIdx,
  setSelectedIdx,
  unlockedHd,
  setUnlockedHd,
  twinSpeciesFilter,
  setTwinSpeciesFilter,
  fundedMilestones,
  onFundMilestone,
  onAnalysisComplete,
  onSimulatedDonate,
}) => {
  const t = COPY[lang];
  const [petName, setPetName] = useState("Mochi");
  const [cardMessage, setCardMessage] = useState("Sending warm meals across Malaysia!");
  const [analyzing, setAnalyzing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showHeatmap, setShowHeatmap] = useState(true);
  const [showDiagnostics, setShowDiagnostics] = useState(false);
  const [checkoutOpen, setCheckoutOpen] = useState(false);
  const [allTwins, setAllTwins] = useState<ShelterTwinProfile[]>([]);

  const imgMapRef = useRef<Map<string, HTMLImageElement>>(new Map());
  const camCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const cardCanvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    loadTwinsAndOodBundle().then((b) => {
      if (b?.shelter_twins) setAllTwins(b.shelter_twins);
    });
  }, []);

  const activeResult = results[selectedIdx] ?? null;

  // Single authoritative displayedTwin used by UI, Milestones, Card, AND Payment/Ledger!
  const displayedTwin = (() => {
    if (!activeResult || activeResult.isLikelyNonPet) return null;
    if (twinSpeciesFilter === "All" || allTwins.length === 0 || activeResult.embedding.length === 0) {
      return activeResult.matchedTwin;
    }
    const pool = allTwins.filter((tw) => tw.species === twinSpeciesFilter);
    if (pool.length === 0) return activeResult.matchedTwin;
    let best = pool[0];
    let bestSim = -1;
    for (const tw of pool) {
      const s = cosineSim(activeResult.embedding, tw.embedding);
      if (s > bestSim) {
        bestSim = s;
        best = tw;
      }
    }
    return { ...best, similarityPct: Math.max(52, Math.min(99, Math.round(((bestSim + 1) / 2) * 100))) };
  })();

  const decodeImg = (url: string, name: string): Promise<HTMLImageElement> => {
    const cached = imgMapRef.current.get(url);
    if (cached) return Promise.resolve(cached);
    return new Promise((resolve, reject) => {
      const el = new Image();
      el.crossOrigin = "anonymous";
      el.onload = () => {
        imgMapRef.current.set(url, el);
        resolve(el);
      };
      el.onerror = () => reject(new Error(`Failed to load ${name}`));
      el.src = url;
    });
  };

  const handleFiles = async (fileList: FileList) => {
    const files = Array.from(fileList)
      .filter((f) => f.type.startsWith("image/"))
      .slice(0, 4);
    if (files.length === 0) {
      setError("Please upload 1–4 valid JPG, PNG, or WebP pet photos.");
      return;
    }
    setError(null);
    setUnlockedHd(false);
    setAnalyzing(true);
    try {
      const analyzed: VisionAnalysisResult[] = [];
      for (const file of files) {
        const url = URL.createObjectURL(file);
        const img = await decodeImg(url, file.name);
        analyzed.push(await analyzePetPhoto(img, file.name, url));
      }
      analyzed.sort((a, b) => b.pawpularityScore - a.pawpularityScore);
      setResults(analyzed);
      setSelectedIdx(0);
      if (analyzed[0]) onAnalysisComplete?.(analyzed[0]);
    } catch (err) {
      setError(`Model inference failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setAnalyzing(false);
    }
  };

  const runDemoUrls = async (items: { url: string; name: string }[]) => {
    setError(null);
    setUnlockedHd(false);
    setAnalyzing(true);
    try {
      const analyzed: VisionAnalysisResult[] = [];
      for (const item of items) {
        const img = await decodeImg(item.url, item.name);
        analyzed.push(await analyzePetPhoto(img, item.name, item.url));
      }
      analyzed.sort((a, b) => b.pawpularityScore - a.pawpularityScore);
      setResults(analyzed);
      setSelectedIdx(0);
      if (analyzed[0]) onAnalysisComplete?.(analyzed[0]);
    } catch (err) {
      setError(`Demo load failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setAnalyzing(false);
    }
  };

  // Draw CAM canvas when diagnostics expanded
  useEffect(() => {
    const canvas = camCanvasRef.current;
    if (!canvas || !activeResult || !activeResult.imageUrl) return;
    decodeImg(activeResult.imageUrl, activeResult.fileName || "pet")
      .then((img) => {
        const w = 340;
        const h = 340;
        canvas.width = w;
        canvas.height = h;
        const ctx = canvas.getContext("2d")!;
        ctx.clearRect(0, 0, w, h);
        const scale = Math.max(w / img.width, h / img.height);
        const sw = img.width * scale;
        const sh = img.height * scale;
        ctx.drawImage(img, (w - sw) / 2, (h - sh) / 2, sw, sh);

        if (showHeatmap && activeResult.camGrid.length > 0) {
          const gh = activeResult.camGrid.length;
          const gw = activeResult.camGrid[0].length;
          const small = document.createElement("canvas");
          small.width = gw;
          small.height = gh;
          const sctx = small.getContext("2d")!;
          const idata = sctx.createImageData(gw, gh);
          for (let y = 0; y < gh; y++) {
            for (let x = 0; x < gw; x++) {
              const v = activeResult.camGrid[y][x];
              const idx = (y * gw + x) * 4;
              idata.data[idx] = Math.round(255 * Math.min(1, v * 1.5));
              idata.data[idx + 1] = Math.round(255 * Math.max(0, 1 - Math.abs(v - 0.5) * 2));
              idata.data[idx + 2] = Math.round(255 * Math.max(0, 1 - v * 1.5));
              idata.data[idx + 3] = Math.round(135 * v);
            }
          }
          sctx.putImageData(idata, 0, 0);
          ctx.save();
          ctx.imageSmoothingEnabled = true;
          ctx.drawImage(small, 0, 0, w, h);
          ctx.restore();
        }
      })
      .catch(() => {});
  }, [activeResult, showHeatmap, showDiagnostics]);

  // Draw 1080x1350 HD Instagram/Social Share Impact Card
  useEffect(() => {
    const canvas = cardCanvasRef.current;
    if (!canvas || !activeResult || !activeResult.imageUrl || activeResult.isLikelyNonPet) return;
    decodeImg(activeResult.imageUrl, activeResult.fileName || "pet")
      .then((img) => {
        canvas.width = 1080;
        canvas.height = 1350;
        const ctx = canvas.getContext("2d")!;

        // Warm gradient background
        const grad = ctx.createLinearGradient(0, 0, 0, 1350);
        grad.addColorStop(0, "#fffbeb");
        grad.addColorStop(1, "#fef3c7");
        ctx.fillStyle = grad;
        ctx.fillRect(0, 0, 1080, 1350);

        // Top dark header
        ctx.fillStyle = "#0f172a";
        ctx.fillRect(0, 0, 1080, 150);
        ctx.fillStyle = "#fbbf24";
        ctx.font = "bold 40px Inter, sans-serif";
        ctx.fillText("PAWSFORWARD MY  ❤  PETFINDER.MY", 52, 74);
        ctx.fillStyle = "#cbd5e1";
        ctx.font = "24px Inter, sans-serif";
        ctx.fillText("Every Pet Can Help a Malaysian Shelter Twin", 52, 118);

        // Rounded hero pet photo
        const pw = 976;
        const ph = 700;
        const scale = Math.max(pw / img.width, ph / img.height);
        const sw = img.width * scale;
        const sh = img.height * scale;
        ctx.save();
        ctx.beginPath();
        ctx.roundRect(52, 188, pw, ph, 28);
        ctx.clip();
        ctx.drawImage(img, 52 + (pw - sw) / 2, 188 + (ph - sh) / 2, sw, sh);
        if (!unlockedHd) {
          ctx.fillStyle = "rgba(15, 23, 42, 0.42)";
          ctx.fillRect(52, 480, pw, 92);
          ctx.fillStyle = "#ffffff";
          ctx.font = "bold 36px Inter, sans-serif";
          ctx.fillText("PREVIEW • UNLOCK 1080×1350 HD FOR RM 5 (SIMULATED)", 74, 538);
        }
        ctx.restore();

        // Twin match pill
        const twinLabel = displayedTwin
          ? `${petName || "My Pet"} ❤ ${displayedTwin.id} (${displayedTwin.species}, ${displayedTwin.state})`
          : `${petName || "My Pet"} • PawsForward Supporter`;
        ctx.fillStyle = "#0f172a";
        ctx.font = "bold 42px Inter, sans-serif";
        ctx.fillText(twinLabel, 52, 962);

        ctx.fillStyle = "#334155";
        ctx.font = "italic 30px Inter, sans-serif";
        ctx.fillText(`"${cardMessage || "Sending warm meals across Malaysia!"}"`, 52, 1020);

        // Impact box
        ctx.fillStyle = unlockedHd ? "#ecfdf5" : "#ffffff";
        ctx.strokeStyle = unlockedHd ? "#10b981" : "#cbd5e1";
        ctx.lineWidth = 4;
        ctx.beginPath();
        ctx.roundRect(52, 1068, 976, 155, 20);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = "#065f46";
        ctx.font = "bold 30px Inter, sans-serif";
        ctx.fillText(
          unlockedHd
            ? `✓ Simulated RM 5 Contribution Logged for ${displayedTwin?.id ?? "Rescue Pool"}`
            : `Support ${displayedTwin?.id ?? "a High-Risk Rescue"} • ${displayedTwin?.risk_pct ?? 50}% >100d Wait Risk`,
          84,
          1132
        );
        ctx.fillStyle = "#475569";
        ctx.font = "24px Inter, sans-serif";
        ctx.fillText(
          `Est. Care Gap: RM ${displayedTwin?.burden_rm ?? 400} • ${displayedTwin?.need ?? "Food & Vet Care"} • Zero Server AI Cost`,
          84,
          1186
        );

        ctx.fillStyle = "#64748b";
        ctx.font = "22px Inter, sans-serif";
        ctx.fillText("pawsforward-my • Historical PetFinder.my case & simulated checkout", 52, 1296);
      })
      .catch(() => {});
  }, [activeResult, displayedTwin, petName, cardMessage, unlockedHd]);

  const downloadCard = () => {
    const canvas = cardCanvasRef.current;
    if (!canvas) return;
    const a = document.createElement("a");
    a.download = `${(petName || "pet").toLowerCase()}-${displayedTwin?.id?.toLowerCase() || "twin"}-1080x1350.png`;
    a.href = canvas.toDataURL("image/png");
    a.click();
  };

  const twinTargetLabel = displayedTwin
    ? `${displayedTwin.id} (${displayedTwin.species}, ${displayedTwin.state})`
    : "High-Risk Malaysian Rescue Pool";

  const milestones = displayedTwin
    ? [
        { key: `${displayedTwin.id}-food`, label: "7 Days Kibble", rm: 28, done: !!fundedMilestones[`${displayedTwin.id}-food`] },
        { key: `${displayedTwin.id}-deworm`, label: "Deworming", rm: 15, done: !!displayedTwin.dewormed_done || !!fundedMilestones[`${displayedTwin.id}-deworm`] },
        { key: `${displayedTwin.id}-vax`, label: "Vaccination", rm: 45, done: !!displayedTwin.vaccinated_done || !!fundedMilestones[`${displayedTwin.id}-vax`] },
        { key: `${displayedTwin.id}-sterilize`, label: "Sterilization", rm: displayedTwin.species === "Dog" ? 150 : 90, done: !!displayedTwin.sterilized_done || !!fundedMilestones[`${displayedTwin.id}-sterilize`] },
      ]
    : [];

  return (
    <div className="space-y-6">
      {/* Emotional Consumer-First Hero */}
      <div className="rounded-3xl bg-gradient-to-br from-amber-50 via-orange-50 to-rose-50 border border-amber-200/80 p-6 md:p-8 flex flex-col md:flex-row md:items-center md:justify-between gap-6 shadow-sm">
        <div className="space-y-2 max-w-2xl">
          <div className="inline-flex items-center gap-1.5 text-xs font-semibold text-amber-900 bg-amber-200/70 px-3 py-1 rounded-full">
            <Heart className="w-3.5 h-3.5 fill-rose-500 text-rose-500" /> {t.hero1Badge}
          </div>
          <h2 className="text-2xl md:text-3xl font-extrabold tracking-tight text-slate-900">
            {t.hero1Title}
          </h2>
          <p className="text-sm text-slate-600 leading-relaxed">{t.hero1Desc}</p>
        </div>
        <label className="shrink-0 cursor-pointer inline-flex items-center justify-center gap-2 bg-slate-900 hover:bg-slate-800 text-white font-bold px-6 py-3.5 rounded-2xl shadow-md transition">
          <Upload className="w-4 h-4" />
          {t.uploadBtn}
          <input
            type="file"
            accept="image/*"
            multiple
            className="hidden"
            onChange={(e) => {
              if (e.target.files?.length) handleFiles(e.target.files);
            }}
          />
        </label>
      </div>

      {error && (
        <div className="rounded-xl bg-rose-50 border border-rose-200 p-4 text-sm text-rose-800 flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Upload Dropzone + 1-Click Same-Pet Before/After & OOD Demo */}
      {results.length === 0 && !analyzing && (
        <div className="rounded-3xl border-2 border-dashed border-slate-300 bg-white p-10 text-center space-y-5">
          <label className="block cursor-pointer group">
            <Camera className="w-12 h-12 text-amber-500 mx-auto mb-3 group-hover:scale-105 transition" />
            <p className="text-base font-bold text-slate-800">
              Upload a photo of your pet → Meet their Malaysian Shelter Twin → Help fund a meal
            </p>
            <p className="text-xs text-slate-500 mt-1">
              Runs 100% privately in your browser • Photos never leave your device • Upload 2+ photos to compare cover shots
            </p>
            <input
              type="file"
              accept="image/*"
              multiple
              className="hidden"
              onChange={(e) => {
                if (e.target.files?.length) handleFiles(e.target.files);
              }}
            />
          </label>
          <div className="pt-4 border-t border-slate-100 flex flex-wrap items-center justify-center gap-2.5">
            <span className="text-xs font-medium text-slate-500">1-Click Demo:</span>
            <button
              type="button"
              onClick={() =>
                runDemoUrls([
                  { url: `${import.meta.env.BASE_URL}demo/demo_dog.jpg`, name: "same_dog_sharp.jpg" },
                  { url: `${import.meta.env.BASE_URL}demo/demo_dog_blurry.jpg`, name: "same_dog_blurry.jpg" },
                ])
              }
              className="text-xs font-semibold px-3.5 py-2 rounded-xl bg-amber-100 hover:bg-amber-200 text-amber-950 transition"
            >
              Same-Pet Before/After (Sharp vs Blurry)
            </button>
            <button
              type="button"
              onClick={() =>
                runDemoUrls([{ url: `${import.meta.env.BASE_URL}demo/demo_cat.jpg`, name: "demo_cat.jpg" }])
              }
              className="text-xs font-semibold px-3.5 py-2 rounded-xl bg-emerald-100 hover:bg-emerald-200 text-emerald-950 transition"
            >
              Try Cat Photo (Find Cat Twin)
            </button>
            <button
              type="button"
              onClick={() =>
                runDemoUrls([{ url: `${import.meta.env.BASE_URL}demo/demo_non_pet.png`, name: "demo_non_pet.png" }])
              }
              className="text-xs font-semibold px-3.5 py-2 rounded-xl bg-rose-100 hover:bg-rose-200 text-rose-900 transition"
            >
              Try Non-Pet Chart (OOD Guard)
            </button>
          </div>
        </div>
      )}

      {analyzing && (
        <div className="rounded-2xl bg-white border border-slate-200 p-12 flex flex-col items-center justify-center text-slate-600 gap-3">
          <div className="w-9 h-9 border-4 border-amber-500 border-t-transparent rounded-full animate-spin" />
          <p className="text-sm font-semibold">Finding your pet&apos;s Malaysian Shelter Twin locally in your browser...</p>
        </div>
      )}

      {/* Multi-Photo Before/After Cover Comparison */}
      {results.length > 1 && (
        <div className="bg-white rounded-2xl border border-slate-200 p-4 shadow-sm">
          <div className="flex items-center justify-between mb-3">
            <span className="text-xs font-bold uppercase tracking-wider text-slate-600 flex items-center gap-1.5">
              <Award className="w-4 h-4 text-amber-500" /> Photo Comparison (Real Model Scores — Ranked Best → Lowest)
            </span>
            {results.length >= 2 && (
              <span className="text-xs font-bold text-emerald-700 bg-emerald-100 px-2.5 py-0.5 rounded-full">
                Real Score Gain: +{(results[0].pawpularityScore - results[results.length - 1].pawpularityScore).toFixed(1)} pts
              </span>
            )}
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            {results.map((r, idx) => (
              <button
                key={r.imageUrl || idx}
                type="button"
                onClick={() => {
                  setSelectedIdx(idx);
                  setUnlockedHd(false);
                }}
                className={`text-left rounded-xl border p-2 transition ${
                  idx === selectedIdx
                    ? "border-amber-500 ring-2 ring-amber-200 bg-amber-50/40"
                    : "border-slate-200 hover:border-slate-300"
                }`}
              >
                <div className="relative h-24 rounded-lg overflow-hidden bg-slate-100 mb-2">
                  <img src={r.imageUrl} alt="" className="w-full h-full object-cover" />
                  <span
                    className={`absolute top-1.5 left-1.5 text-[10px] font-bold px-2 py-0.5 rounded-full ${
                      idx === 0 ? "bg-emerald-600 text-white" : "bg-slate-900/75 text-white"
                    }`}
                  >
                    {idx === 0 ? "#1 Best Cover" : `#${idx + 1}`}
                  </span>
                </div>
                <div className="flex items-center justify-between text-xs font-bold">
                  <span className="truncate max-w-[110px] text-slate-700">{r.fileName}</span>
                  <span className="text-amber-700">{r.pawpularityScore}</span>
                </div>
              </button>
            ))}
          </div>
        </div>
      )}

      {activeResult && (
        <>
          {activeResult.isLikelyNonPet ? (
            <div className="rounded-2xl bg-rose-50 border-2 border-rose-300 p-6 flex items-start gap-4">
              <ShieldAlert className="w-7 h-7 text-rose-600 shrink-0 mt-0.5" />
              <div className="space-y-1">
                <h3 className="text-base font-bold text-rose-900">{t.oodWarningTitle}</h3>
                <p className="text-sm text-rose-800">{t.oodWarningDesc}</p>
                <p className="text-xs font-mono text-rose-700">
                  Trained 960-d backbone cosine similarity to pet manifold: {(activeResult.oodScore * 100).toFixed(1)}%
                </p>
              </div>
            </div>
          ) : (
            <>
              {/* CENTERPIECE: Side-by-Side Shelter Twin Match + Care Journey Milestones */}
              {displayedTwin && (
                <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                  <div className="lg:col-span-7 bg-white rounded-3xl border border-slate-200 p-6 shadow-sm space-y-5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="inline-flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-emerald-700">
                        <Sparkles className="w-4 h-4" /> {t.twinTitle} • {displayedTwin.similarityPct}% Visual Match
                      </span>
                      <div className="flex items-center gap-1 text-xs">
                        <span className="text-slate-400 mr-1">Filter:</span>
                        {(["All", "Dog", "Cat"] as const).map((sp) => (
                          <button
                            key={sp}
                            type="button"
                            onClick={() => setTwinSpeciesFilter(sp)}
                            className={`px-2.5 py-1 rounded-lg font-semibold transition ${
                              twinSpeciesFilter === sp
                                ? "bg-slate-900 text-white"
                                : "bg-slate-100 text-slate-600 hover:bg-slate-200"
                            }`}
                          >
                            {sp}
                          </button>
                        ))}
                      </div>
                    </div>

                    {/* Side-by-Side Pet & Twin Header */}
                    <div className="flex items-center gap-4 p-4 rounded-2xl bg-gradient-to-r from-amber-50 to-emerald-50 border border-emerald-200/70">
                      <img
                        src={activeResult.imageUrl}
                        alt="Your Pet"
                        className="w-20 h-20 rounded-2xl object-cover border-2 border-white shadow"
                      />
                      <div className="text-rose-500 font-extrabold text-xl">❤</div>
                      <div className="flex-1 min-w-0">
                        <div className="flex flex-wrap items-center gap-2">
                          <h3 className="text-lg font-extrabold text-slate-900">
                            {displayedTwin.id} ({displayedTwin.species}, {displayedTwin.age_m}m • {displayedTwin.state})
                          </h3>
                          <span className="text-[11px] font-bold bg-rose-100 text-rose-800 px-2 py-0.5 rounded-full">
                            {displayedTwin.risk_pct}% &gt;100d Wait Risk
                          </span>
                        </div>
                        <p className="text-xs text-slate-600 mt-1">{displayedTwin.story}</p>
                        <p className="text-[11px] text-slate-400 mt-1">{t.twinDisclaimer}</p>
                      </div>
                    </div>

                    {/* Care Journey Milestones */}
                    <div className="space-y-2.5">
                      <div className="flex items-center justify-between">
                        <h4 className="text-sm font-bold text-slate-900">
                          {displayedTwin.id}&apos;s Care Journey Milestones (Est. Gap: RM {displayedTwin.burden_rm})
                        </h4>
                        <span className="text-xs text-emerald-700 font-semibold">
                          {milestones.filter((m) => m.done).length} / {milestones.length} Covered
                        </span>
                      </div>
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                        {milestones.map((m) => (
                          <div
                            key={m.key}
                            className={`rounded-xl border p-3 flex items-center justify-between gap-2 ${
                              m.done ? "bg-emerald-50/70 border-emerald-200" : "bg-slate-50 border-slate-200"
                            }`}
                          >
                            <div className="flex items-center gap-2">
                              {m.done ? (
                                <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" />
                              ) : (
                                <Circle className="w-4 h-4 text-slate-400 shrink-0" />
                              )}
                              <div>
                                <div className="text-xs font-bold text-slate-800">{m.label}</div>
                                <div className="text-[11px] text-slate-500">
                                  {m.done ? "Covered" : `Needs RM ${m.rm}`}
                                </div>
                              </div>
                            </div>
                            {!m.done && (
                              <button
                                type="button"
                                onClick={() => onFundMilestone(m.key, m.rm, m.label, twinTargetLabel)}
                                className="text-[11px] font-bold px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-700 text-white transition"
                              >
                                Fund RM {m.rm}
                              </button>
                            )}
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>

                  {/* Right: 1080x1350 HD Social Share Card */}
                  <div className="lg:col-span-5 bg-white rounded-3xl border border-slate-200 p-5 shadow-sm space-y-3">
                    <div className="flex items-center justify-between">
                      <h3 className="text-sm font-bold text-slate-900 flex items-center gap-1.5">
                        <Heart className="w-4 h-4 text-rose-500" /> 1080×1350 Social Impact Card
                      </h3>
                      <input
                        type="text"
                        value={petName}
                        onChange={(e) => setPetName(e.target.value)}
                        placeholder="Pet Name"
                        className="text-xs border border-slate-300 rounded-lg px-2 py-1 w-24"
                      />
                    </div>
                    <input
                      type="text"
                      value={cardMessage}
                      onChange={(e) => setCardMessage(e.target.value)}
                      placeholder="Custom blessing message..."
                      className="w-full text-xs border border-slate-200 rounded-lg px-3 py-1.5"
                    />
                    <canvas
                      ref={cardCanvasRef}
                      className="w-full rounded-2xl border border-slate-200 shadow-inner"
                    />
                    {!unlockedHd ? (
                      <button
                        type="button"
                        onClick={() => setCheckoutOpen(true)}
                        className="w-full inline-flex items-center justify-center gap-2 bg-emerald-600 hover:bg-emerald-700 text-white text-sm font-bold py-2.5 px-4 rounded-xl transition"
                      >
                        <Sparkles className="w-4 h-4" /> Unlock 1080×1350 HD Card — RM 5 (Simulated)
                      </button>
                    ) : (
                      <button
                        type="button"
                        onClick={downloadCard}
                        className="w-full inline-flex items-center justify-center gap-2 bg-slate-900 hover:bg-slate-800 text-white text-sm font-bold py-2.5 px-4 rounded-xl transition"
                      >
                        <Download className="w-4 h-4" /> Download 1080×1350 HD PNG
                      </button>
                    )}
                    {checkoutOpen && !unlockedHd && (
                      <div className="rounded-xl bg-emerald-50 border border-emerald-200 p-3 text-xs space-y-2">
                        <p className="font-semibold text-emerald-900">
                          Simulated Checkout for {twinTargetLabel} (No Real Charge)
                        </p>
                        <p className="text-emerald-800">
                          RM 5.00 (~$1.10 USD) • FPX rail ~1.5% • Server AI inference: RM 0.00 •{" "}
                          <strong>RM 4.93 recorded on session SHA-256 ledger for {displayedTwin.id}</strong>.
                        </p>
                        <button
                          type="button"
                          onClick={() => {
                            setUnlockedHd(true);
                            setCheckoutOpen(false);
                            // FIXED P0 BUG: Always uses displayedTwin (matches what the user sees!)
                            onSimulatedDonate?.(5, `HD 1080×1350 Card (${petName || "Pet"})`, twinTargetLabel);
                          }}
                          className="w-full bg-emerald-600 hover:bg-emerald-700 text-white font-semibold py-2 rounded-lg"
                        >
                          Confirm Simulated RM 5 for {displayedTwin.id}
                        </button>
                      </div>
                    )}
                  </div>
                </div>
              )}

              {/* Collapsible Technical AI Photo Coach & CAM Diagnostics (keeps consumer view clean!) */}
              <div className="bg-white rounded-2xl border border-slate-200 shadow-sm overflow-hidden">
                <button
                  type="button"
                  onClick={() => setShowDiagnostics((v) => !v)}
                  className="w-full px-5 py-4 flex items-center justify-between text-left hover:bg-slate-50 transition"
                >
                  <div className="flex items-center gap-3">
                    <Eye className="w-5 h-5 text-amber-600" />
                    <div>
                      <div className="text-sm font-bold text-slate-900">
                        AI Photo Coach &amp; Technical Diagnostics (Score: {activeResult.pawpularityScore}/100 • {activeResult.inferenceMs} ms local)
                      </div>
                      <div className="text-xs text-slate-500">
                        Expand to inspect visual attention map (CAM), 12 composition attributes, and reshoot coaching
                      </div>
                    </div>
                  </div>
                  {showDiagnostics ? <ChevronUp className="w-5 h-5 text-slate-400" /> : <ChevronDown className="w-5 h-5 text-slate-400" />}
                </button>

                {showDiagnostics && (
                  <div className="p-5 border-t border-slate-100 grid grid-cols-1 lg:grid-cols-12 gap-6">
                    <div className="lg:col-span-5 space-y-3">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-bold text-slate-700">{t.camTitle}</span>
                        <button
                          type="button"
                          onClick={() => setShowHeatmap((v) => !v)}
                          className="text-xs font-semibold px-2.5 py-1 rounded-lg bg-amber-100 text-amber-900"
                        >
                          {showHeatmap ? "Heatmap: ON" : "Heatmap: OFF"}
                        </button>
                      </div>
                      <canvas ref={camCanvasRef} className="w-full max-w-[340px] mx-auto rounded-xl border border-slate-200" />
                      <div className="text-[11px] text-slate-500 flex justify-between">
                        <span>{activeResult.backend} ({activeResult.inferenceMs} ms)</span>
                        <code>dHash: {activeResult.dHashHex}</code>
                      </div>
                    </div>
                    <div className="lg:col-span-7 space-y-4">
                      <div className="rounded-xl bg-slate-50 p-4 space-y-2">
                        <div className="text-xs font-bold text-slate-700">{t.coachingTitle}</div>
                        <ul className="space-y-1.5 text-xs text-slate-700">
                          {activeResult.coachingTips.map((tip, i) => (
                            <li key={i} className="flex items-start gap-2">
                              <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" />
                              <span>{tip}</span>
                            </li>
                          ))}
                        </ul>
                      </div>
                      <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5">
                        {activeResult.attributes.map((attr) => {
                          const pct = Math.round(attr.prob * 100);
                          return (
                            <div key={attr.key} className="rounded-xl border border-slate-200 p-2.5">
                              <div className="flex justify-between text-[11px] font-semibold mb-1">
                                <span className="truncate">{attr.label}</span>
                                <span>{pct}%</span>
                              </div>
                              <div className="h-1.5 bg-slate-200 rounded-full overflow-hidden">
                                <div
                                  className={`h-full rounded-full ${attr.flagged ? "bg-amber-500" : "bg-emerald-500"}`}
                                  style={{ width: `${pct}%` }}
                                />
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  </div>
                )}
              </div>
            </>
          )}
        </>
      )}
    </div>
  );
};
