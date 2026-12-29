import React, { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Award,
  Camera,
  CheckCircle2,
  Download,
  Eye,
  Heart,
  ShieldAlert,
  Sparkles,
  Upload,
  Zap,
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
  onAnalysisComplete?: (result: VisionAnalysisResult) => void;
  onSimulatedDonate?: (amountRm: number, donorAction: string, targetPet: string) => void;
}

export const PhotoCoachTab: React.FC<Props> = ({
  lang,
  onAnalysisComplete,
  onSimulatedDonate,
}) => {
  const t = COPY[lang];
  const [results, setResults] = useState<VisionAnalysisResult[]>([]);
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [petName, setPetName] = useState("Mochi");
  const [analyzing, setAnalyzing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showHeatmap, setShowHeatmap] = useState(true);
  const [unlockedHd, setUnlockedHd] = useState(false);
  const [checkoutOpen, setCheckoutOpen] = useState(false);
  const [twinSpeciesFilter, setTwinSpeciesFilter] = useState<"All" | "Dog" | "Cat">("All");
  const [allTwins, setAllTwins] = useState<ShelterTwinProfile[]>([]);

  useEffect(() => {
    loadTwinsAndOodBundle().then((b) => {
      if (b?.shelter_twins) setAllTwins(b.shelter_twins);
    });
  }, []);

  const imgMapRef = useRef<Map<string, HTMLImageElement>>(new Map());
  const camCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const cardCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const activeResult = results[selectedIdx] ?? null;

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

  const runDemoUrls = async (items: { url: string; name: string }[]) => {
    setError(null);
    setUnlockedHd(false);
    setAnalyzing(true);
    try {
      const analyzed: VisionAnalysisResult[] = [];
      for (const item of items) {
        const img = await new Promise<HTMLImageElement>((resolve, reject) => {
          const el = new Image();
          el.crossOrigin = "anonymous";
          el.onload = () => resolve(el);
          el.onerror = () => reject(new Error(`Failed to load ${item.name}`));
          el.src = item.url;
        });
        imgMapRef.current.set(item.url, img);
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
        const img = await new Promise<HTMLImageElement>((resolve, reject) => {
          const el = new Image();
          el.crossOrigin = "anonymous";
          el.onload = () => resolve(el);
          el.onerror = () => reject(new Error(`Failed to decode ${file.name}`));
          el.src = url;
        });
        imgMapRef.current.set(url, img);
        const res = await analyzePetPhoto(img, file.name, url);
        analyzed.push(res);
      }
      // Rank by Pawpularity descending (Multi-Photo A/B Cover Ranker!)
      analyzed.sort((a, b) => b.pawpularityScore - a.pawpularityScore);
      setResults(analyzed);
      setSelectedIdx(0);
      if (analyzed[0]) onAnalysisComplete?.(analyzed[0]);
    } catch (err) {
      setError(
        `Model inference failed: ${
          err instanceof Error ? err.message : String(err)
        }. Ensure ONNX model is in /models/.`
      );
    } finally {
      setAnalyzing(false);
    }
  };

  useEffect(() => {
    const canvas = camCanvasRef.current;
    if (!canvas || !activeResult || !activeResult.imageUrl) return;
    const img = imgMapRef.current.get(activeResult.imageUrl);
    if (!img) return;

    const w = 360;
    const h = 360;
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
  }, [activeResult, showHeatmap]);

  useEffect(() => {
    const canvas = cardCanvasRef.current;
    if (!canvas || !activeResult || !activeResult.imageUrl) return;
    const img = imgMapRef.current.get(activeResult.imageUrl);
    if (!img) return;

    canvas.width = 600;
    canvas.height = 760;
    const ctx = canvas.getContext("2d")!;
    ctx.fillStyle = "#fffbeb";
    ctx.fillRect(0, 0, 600, 760);

    ctx.fillStyle = "#0f172a";
    ctx.fillRect(0, 0, 600, 88);
    ctx.fillStyle = "#fbbf24";
    ctx.font = "bold 24px Inter, sans-serif";
    ctx.fillText("PAWSFORWARD MY • PETFINDER.MY", 28, 42);
    ctx.fillStyle = "#cbd5e1";
    ctx.font = "14px Inter, sans-serif";
    ctx.fillText("AI-Verified Portrait & Malaysian Rescue Twin Impact Card", 28, 68);

    const pw = 544;
    const ph = 420;
    const scale = Math.max(pw / img.width, ph / img.height);
    const sw = img.width * scale;
    const sh = img.height * scale;
    ctx.save();
    ctx.beginPath();
    ctx.roundRect(28, 108, pw, ph, 16);
    ctx.clip();
    ctx.drawImage(img, 28 + (pw - sw) / 2, 108 + (ph - sh) / 2, sw, sh);
    if (!unlockedHd) {
      ctx.fillStyle = "rgba(15, 23, 42, 0.38)";
      ctx.font = "bold 26px Inter, sans-serif";
      ctx.fillText("PREVIEW • UNLOCK RM 5 FOR SHELTER TWIN", 38, 330);
    }
    ctx.restore();

    ctx.fillStyle = "#f59e0b";
    ctx.beginPath();
    ctx.roundRect(430, 456, 128, 56, 12);
    ctx.fill();
    ctx.fillStyle = "#0f172a";
    ctx.font = "bold 26px Inter, sans-serif";
    ctx.fillText(`${activeResult.pawpularityScore}`, 456, 492);
    ctx.font = "bold 12px Inter, sans-serif";
    ctx.fillText("/ 100", 514, 492);

    ctx.fillStyle = "#0f172a";
    ctx.font = "bold 30px Inter, sans-serif";
    ctx.fillText(petName || "My Pet", 28, 582);

    const twinLine = activeResult.matchedTwin
      ? `Shelter Twin: ${activeResult.matchedTwin.name} (${activeResult.matchedTwin.state}, ${activeResult.matchedTwin.risk_pct}% >100d risk)`
      : `Pawpularity: ${activeResult.pawpularityScore}/100`;
    ctx.fillStyle = "#475569";
    ctx.font = "15px Inter, sans-serif";
    ctx.fillText(twinLine, 28, 618);

    ctx.fillStyle = "#059669";
    ctx.font = "bold 16px Inter, sans-serif";
    ctx.fillText(
      unlockedHd
        ? "✓ Verified SHA-256 Ledger: RM 5 funded 2 days kibble for high-risk twin!"
        : "Unlock HD card for RM 5 (Simulated DuitNow/FPX) → 98.5% to rescues",
      28,
      662
    );
    ctx.fillStyle = "#64748b";
    ctx.font = "13px Inter, sans-serif";
    ctx.fillText(
      "100% browser Distilled ONNX ($0.00 server cost) • PawsForward MY",
      28,
      726
    );
  }, [activeResult, petName, unlockedHd]);

  const downloadCard = () => {
    const canvas = cardCanvasRef.current;
    if (!canvas) return;
    const a = document.createElement("a");
    a.download = `${(petName || "pet").toLowerCase()}-pawsforward-card.png`;
    a.href = canvas.toDataURL("image/png");
    a.click();
  };

  return (
    <div className="space-y-6">
      <div className="rounded-2xl bg-gradient-to-r from-amber-50 via-orange-50 to-rose-50 border border-amber-200/80 p-5 flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <div className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-amber-800 bg-amber-200/70 px-2.5 py-1 rounded-full mb-2">
            <Zap className="w-3.5 h-3.5" /> {t.hero1Badge}
          </div>
          <h2 className="text-xl font-bold text-slate-900">{t.hero1Title}</h2>
          <p className="text-sm text-slate-600 mt-1 max-w-2xl">{t.hero1Desc}</p>
        </div>
        <label className="shrink-0 cursor-pointer inline-flex items-center gap-2 bg-slate-900 hover:bg-slate-800 text-white font-semibold px-5 py-3 rounded-xl shadow-sm transition">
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

      {results.length === 0 && !analyzing && (
        <div className="rounded-2xl border-2 border-dashed border-slate-300 bg-white p-10 text-center space-y-5">
          <label className="block cursor-pointer group">
            <Camera className="w-12 h-12 text-amber-500 mx-auto mb-3 group-hover:scale-105 transition" />
            <p className="text-base font-semibold text-slate-800">
              Drop 1 to 4 pet photos here for instant A/B Cover Ranking &amp; Shelter Twin Matching
            </p>
            <p className="text-sm text-slate-500 mt-1">
              Private (never leaves your browser) • Distilled MobileNetV3-Large ONNX (12.4 MB) + OOD Non-Pet Guard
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
            <span className="text-xs font-medium text-slate-500">Or 1-Click Judge Demo:</span>
            <button
              type="button"
              onClick={() =>
                runDemoUrls([
                  { url: `${import.meta.env.BASE_URL}demo/demo_dog.jpg`, name: "demo_dog.jpg" },
                  { url: `${import.meta.env.BASE_URL}demo/demo_cat.jpg`, name: "demo_cat.jpg" },
                ])
              }
              className="text-xs font-semibold px-3.5 py-2 rounded-xl bg-amber-100 hover:bg-amber-200 text-amber-950 transition"
            >
              Try 2 Pet Photos (A/B + Shelter Twin)
            </button>
            <button
              type="button"
              onClick={() =>
                runDemoUrls([{ url: `${import.meta.env.BASE_URL}demo/demo_non_pet.png`, name: "demo_non_pet.png" }])
              }
              className="text-xs font-semibold px-3.5 py-2 rounded-xl bg-rose-100 hover:bg-rose-200 text-rose-900 transition"
            >
              Try Non-Pet Chart (OOD Guard Test)
            </button>
          </div>
        </div>
      )}

      {analyzing && (
        <div className="rounded-2xl bg-white border border-slate-200 p-12 flex flex-col items-center justify-center text-slate-600 gap-3">
          <div className="w-9 h-9 border-4 border-amber-500 border-t-transparent rounded-full animate-spin" />
          <p className="text-sm font-semibold">Running distilled ONNX model locally in browser...</p>
        </div>
      )}

      {/* Multi-Photo A/B Cover Ranker Strip */}
      {results.length > 1 && (
        <div className="bg-white rounded-2xl border border-slate-200 p-4 shadow-sm">
          <div className="text-xs font-bold uppercase tracking-wider text-slate-600 mb-3 flex items-center gap-1.5">
            <Award className="w-4 h-4 text-amber-500" /> Multi-Photo A/B Cover Ranker (Ranked Best → Lowest)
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
                  <span className="truncate max-w-[100px] text-slate-700">{r.fileName}</span>
                  <span className="text-amber-700">{r.pawpularityScore}</span>
                </div>
              </button>
            ))}
          </div>
        </div>
      )}

      {activeResult && (
        <>
          {/* OOD Non-Pet Guard Alert */}
          {activeResult.isLikelyNonPet && (
            <div className="rounded-2xl bg-rose-50 border-2 border-rose-300 p-4 flex items-start gap-3">
              <ShieldAlert className="w-6 h-6 text-rose-600 shrink-0 mt-0.5" />
              <div>
                <h3 className="text-sm font-bold text-rose-900">{t.oodWarningTitle}</h3>
                <p className="text-xs text-rose-800 mt-0.5">{t.oodWarningDesc}</p>
                <p className="text-[11px] font-mono text-rose-700 mt-1">
                  Pet-manifold cosine similarity: {(activeResult.oodScore * 100).toFixed(1)}%
                </p>
              </div>
            </div>
          )}

          {/* Malaysian Shelter Twin Match Banner (with Species Filter + 2x Sponsor Match) */}
          {displayedTwin && !activeResult.isLikelyNonPet && (
            <div className="rounded-2xl bg-gradient-to-r from-emerald-900 to-slate-900 text-white p-5 shadow-md flex flex-col md:flex-row md:items-center md:justify-between gap-4">
              <div className="space-y-1.5">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="inline-flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-wider text-emerald-300">
                    <Sparkles className="w-3.5 h-3.5" /> {t.twinTitle} • {displayedTwin.similarityPct}% Visual Match
                  </span>
                  <span className="text-[10px] font-bold bg-amber-400/20 text-amber-300 border border-amber-400/40 px-2 py-0.5 rounded-full">
                    2× Brand Sponsor Match Active (Simulated)
                  </span>
                </div>
                <h3 className="text-lg font-extrabold">
                  Meet {displayedTwin.name} ({displayedTwin.species}, {displayedTwin.age_m}m • {displayedTwin.state})
                </h3>
                <p className="text-xs text-slate-300 max-w-2xl">
                  {displayedTwin.story} — Calibrated &gt;100-day stay risk:{" "}
                  <strong className="text-amber-300">{displayedTwin.risk_pct}%</strong> • Est. care gap:{" "}
                  <strong className="text-emerald-300">RM {displayedTwin.burden_rm}</strong> ({displayedTwin.need}).
                </p>
                <div className="flex items-center gap-1.5 pt-1 text-[11px]">
                  <span className="text-slate-400">Twin Species:</span>
                  {(["All", "Dog", "Cat"] as const).map((sp) => (
                    <button
                      key={sp}
                      type="button"
                      onClick={() => setTwinSpeciesFilter(sp)}
                      className={`px-2 py-0.5 rounded-md font-semibold transition ${
                        twinSpeciesFilter === sp
                          ? "bg-emerald-500 text-slate-950"
                          : "bg-slate-800 text-slate-300 hover:bg-slate-700"
                      }`}
                    >
                      {sp}
                    </button>
                  ))}
                </div>
              </div>
              <div className="flex gap-2 shrink-0">
                <button
                  type="button"
                  onClick={() =>
                    onSimulatedDonate?.(
                      5,
                      "Shelter Twin 2-Day Kibble (2x Matched)",
                      `${displayedTwin.name} (${displayedTwin.state})`
                    )
                  }
                  className="bg-amber-400 hover:bg-amber-300 text-slate-900 font-bold text-xs px-4 py-2.5 rounded-xl transition"
                >
                  Sponsor Twin RM 5
                </button>
                <button
                  type="button"
                  onClick={() =>
                    onSimulatedDonate?.(
                      15,
                      "Shelter Twin Deworming (2x Matched)",
                      `${displayedTwin.name} (${displayedTwin.state})`
                    )
                  }
                  className="bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-bold text-xs px-4 py-2.5 rounded-xl transition"
                >
                  Sponsor RM 15
                </button>
              </div>
            </div>
          )}

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            {/* Left: CAM + FurCard */}
            <div className="lg:col-span-5 space-y-4">
              <div className="bg-white rounded-2xl border border-slate-200 p-4 shadow-sm">
                <div className="flex items-center justify-between mb-3">
                  <span className="text-sm font-semibold text-slate-800 flex items-center gap-1.5">
                    <Eye className="w-4 h-4 text-amber-600" /> {t.camTitle}
                  </span>
                  <button
                    type="button"
                    onClick={() => setShowHeatmap((v) => !v)}
                    className={`text-xs font-medium px-2.5 py-1 rounded-lg border transition ${
                      showHeatmap
                        ? "bg-amber-100 border-amber-300 text-amber-900"
                        : "bg-slate-100 border-slate-200 text-slate-600"
                    }`}
                  >
                    {showHeatmap ? "Heatmap: ON" : "Heatmap: OFF"}
                  </button>
                </div>
                <div className="flex justify-center bg-slate-100 rounded-xl overflow-hidden">
                  <canvas ref={camCanvasRef} className="w-full max-w-[360px] h-auto rounded-xl" />
                </div>
                <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
                  <span>
                    Latency: <strong className="text-slate-700">{activeResult.inferenceMs} ms</strong> ({activeResult.backend})
                  </span>
                  <span>
                    dHash: <code className="bg-slate-100 px-1.5 py-0.5 rounded">{activeResult.dHashHex}</code>
                  </span>
                </div>
              </div>

              {!activeResult.isLikelyNonPet && (
                <div className="bg-white rounded-2xl border border-slate-200 p-4 shadow-sm space-y-3">
                  <div className="flex items-center justify-between">
                    <h3 className="text-sm font-bold text-slate-900 flex items-center gap-1.5">
                      <Heart className="w-4 h-4 text-rose-500" /> Shareable Impact Card
                    </h3>
                    <input
                      type="text"
                      value={petName}
                      onChange={(e) => setPetName(e.target.value)}
                      placeholder="Pet Name"
                      className="text-xs border border-slate-300 rounded-lg px-2 py-1 w-28"
                    />
                  </div>
                  <canvas
                    ref={cardCanvasRef}
                    className="w-full rounded-xl border border-slate-200 shadow-inner"
                  />
                  <div className="flex gap-2">
                    {!unlockedHd ? (
                      <button
                        type="button"
                        onClick={() => setCheckoutOpen(true)}
                        className="flex-1 inline-flex items-center justify-center gap-2 bg-emerald-600 hover:bg-emerald-700 text-white text-sm font-semibold py-2.5 px-4 rounded-xl transition"
                      >
                        <Sparkles className="w-4 h-4" /> Unlock HD Card — RM 5 (Simulated)
                      </button>
                    ) : (
                      <button
                        type="button"
                        onClick={downloadCard}
                        className="flex-1 inline-flex items-center justify-center gap-2 bg-slate-900 hover:bg-slate-800 text-white text-sm font-semibold py-2.5 px-4 rounded-xl transition"
                      >
                        <Download className="w-4 h-4" /> Download HD Card PNG
                      </button>
                    )}
                  </div>
                  {checkoutOpen && !unlockedHd && (
                    <div className="rounded-xl bg-emerald-50 border border-emerald-200 p-3 text-xs space-y-2">
                      <p className="font-semibold text-emerald-900">
                        Simulated Malaysian Checkout (DuitNow QR / FPX — No Real Charge)
                      </p>
                      <p className="text-emerald-800">
                        RM 5.00 (~$1.10 USD) • FPX fee ~RM 0.08 • AI cost RM 0.00 •{" "}
                        <strong>RM 4.92 (98.5%) routed to Shelter Twin &amp; logged on SHA-256 ledger</strong>.
                      </p>
                      <button
                        type="button"
                        onClick={() => {
                          setUnlockedHd(true);
                          setCheckoutOpen(false);
                          onSimulatedDonate?.(
                            5,
                            `HD Impact Card (${petName || "Pet"})`,
                            activeResult.matchedTwin
                              ? `${activeResult.matchedTwin.name} (${activeResult.matchedTwin.state})`
                              : "High-Risk Malaysian Rescue Pool"
                          );
                        }}
                        className="w-full bg-emerald-600 hover:bg-emerald-700 text-white font-semibold py-2 rounded-lg"
                      >
                        Confirm Simulated RM 5 Contribution
                      </button>
                    </div>
                  )}
                </div>
              )}
            </div>

            {/* Right: Score + 12 Composition Attributes (suppressed when OOD non-pet image is blocked) */}
            <div className="lg:col-span-7 space-y-4">
              {activeResult.isLikelyNonPet ? (
                <div className="bg-white rounded-2xl border border-rose-200 p-8 text-center space-y-2 shadow-sm">
                  <ShieldAlert className="w-10 h-10 text-rose-500 mx-auto" />
                  <h3 className="text-base font-bold text-slate-900">
                    Pawpularity &amp; Fundraising Diagnostics Skipped
                  </h3>
                  <p className="text-xs text-slate-600 max-w-md mx-auto">
                    Because our 128-d ONNX OOD guard flagged this upload as a non-pet image (similarity{" "}
                    {(activeResult.oodScore * 100).toFixed(1)}%), scoring, Shelter Twin matching, and
                    Impact Card minting are paused. Upload a real dog or cat photo to continue.
                  </p>
                </div>
              ) : (
                <>
              <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm grid grid-cols-1 sm:grid-cols-3 gap-4 items-center">
                <div className="text-center sm:border-r border-slate-200 pr-2">
                  <div className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                    {t.predictedPaw}
                  </div>
                  <div className="text-5xl font-extrabold text-amber-600 mt-1">
                    {activeResult.pawpularityScore}
                  </div>
                  <div className="text-xs text-slate-500 mt-1">
                    Dataset avg: 38.0 (std 20.6)
                  </div>
                </div>
                <div className="sm:col-span-2 space-y-2">
                  <div className="flex items-center justify-between text-xs font-semibold text-slate-700">
                    <span>{t.coachingTitle}</span>
                    {activeResult.estimatedLiftIfImproved > 0 && (
                      <span className="text-emerald-700 bg-emerald-100 px-2 py-0.5 rounded-full">
                        Est. +{activeResult.estimatedLiftIfImproved} pts if improved
                      </span>
                    )}
                  </div>
                  <ul className="space-y-1.5 text-sm text-slate-700">
                    {activeResult.coachingTips.map((tip, i) => (
                      <li key={i} className="flex items-start gap-2">
                        <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0 mt-0.5" />
                        <span>{tip}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              </div>

              <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm">
                <h3 className="text-sm font-bold text-slate-900 mb-3">
                  {t.attrTitle}
                </h3>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  {activeResult.attributes.map((attr) => {
                    const pct = Math.round(attr.prob * 100);
                    return (
                      <div
                        key={attr.key}
                        className={`rounded-xl border p-3 ${
                          attr.flagged
                            ? "border-amber-300 bg-amber-50/60"
                            : "border-slate-200 bg-slate-50/40"
                        }`}
                      >
                        <div className="flex items-center justify-between text-xs font-semibold mb-1.5">
                          <span className="text-slate-800">{attr.label}</span>
                          <span className={attr.flagged ? "text-amber-700" : "text-slate-600"}>
                            {pct}%
                          </span>
                        </div>
                        <div className="w-full h-2 bg-slate-200 rounded-full overflow-hidden">
                          <div
                            className={`h-full rounded-full ${
                              attr.flagged
                                ? "bg-amber-500"
                                : attr.ideal
                                ? "bg-emerald-500"
                                : "bg-slate-400"
                            }`}
                            style={{ width: `${pct}%` }}
                          />
                        </div>
                        {attr.flagged && (
                          <p className="text-[11px] text-amber-800 mt-1.5">{attr.tip}</p>
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>
                </>
              )}
            </div>
          </div>
        </>
      )}
    </div>
  );
};
