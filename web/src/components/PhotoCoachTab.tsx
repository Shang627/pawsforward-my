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

export interface CardUnlock {
  transactionId: string;
  photoId: string;
  twinId: string;
  amountRm: number;
  createdAt: string;
}

type CardTemplate = "twin_hearts" | "rescue_hero" | "pet_magazine";

interface Props {
  lang: Lang;
  studyGroup: "A" | "B" | "C";
  results: VisionAnalysisResult[];
  setResults: React.Dispatch<React.SetStateAction<VisionAnalysisResult[]>>;
  selectedIdx: number;
  setSelectedIdx: React.Dispatch<React.SetStateAction<number>>;
  unlockedCards: Record<string, CardUnlock>;
  onUnlockCard: (unlockKey: string, photoId: string, twinId: string, amountRm: number, donorAction: string, targetPet: string) => void;
  twinSpeciesFilter: "All" | "Dog" | "Cat";
  setTwinSpeciesFilter: React.Dispatch<React.SetStateAction<"All" | "Dog" | "Cat">>;
  fundedMilestones: Record<string, boolean>;
  onFundMilestone: (milestoneKey: string, amountRm: number, label: string, targetPet: string) => void;
  onPhotoSourceUsed: (source: "own" | "demo") => void;
  onAnalysisComplete?: (result: VisionAnalysisResult) => void;
  onSimulatedDonate?: (amountRm: number, donorAction: string, targetPet: string) => void;
}

export const PhotoCoachTab: React.FC<Props> = ({
  lang,
  studyGroup,
  results,
  setResults,
  selectedIdx,
  setSelectedIdx,
  unlockedCards,
  onUnlockCard,
  twinSpeciesFilter,
  setTwinSpeciesFilter,
  fundedMilestones,
  onFundMilestone,
  onPhotoSourceUsed,
  onAnalysisComplete,
  onSimulatedDonate,
}) => {
  const t = COPY[lang];
  const [petName, setPetName] = useState("Mochi");
  const [cardMessage, setCardMessage] = useState("Two little faces. Two different stories.");
  const [cardTemplate, setCardTemplate] = useState<CardTemplate>("twin_hearts");
  const [analyzing, setAnalyzing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showHeatmap, setShowHeatmap] = useState(true);
  const [showDiagnostics, setShowDiagnostics] = useState(false);
  const [checkoutOpen, setCheckoutOpen] = useState(false);
  const [allTwins, setAllTwins] = useState<ShelterTwinProfile[]>([]);
  const [groupADonated, setGroupADonated] = useState<number | null>(null);

  const imgMapRef = useRef<Map<string, HTMLImageElement>>(new Map());
  const camCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const cardCanvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    loadTwinsAndOodBundle().then((b) => {
      if (b?.shelter_twins) setAllTwins(b.shelter_twins);
    });
  }, []);

  // TRUE GROUP A CONTROL: Standard Malaysian Rescue Donation Page (NO AI, NO Shelter Twin, NO Card)
  if (studyGroup === "A") {
    return (
      <div className="max-w-2xl mx-auto space-y-6">
        <div className="rounded-3xl bg-white border border-slate-200 p-8 shadow-sm space-y-5 text-center">
          <span className="inline-block text-xs font-bold uppercase tracking-wider bg-slate-100 text-slate-600 px-3 py-1 rounded-full">
            Group A Control • Standard Donation Experience
          </span>
          <h2 className="text-2xl font-extrabold text-slate-900">
            Support Malaysian Animal Shelters &amp; Rescuers
          </h2>
          <p className="text-sm text-slate-600 leading-relaxed">
            Thousands of rescued dogs and cats in Malaysia wait over 100 days for adoption, requiring
            daily food, deworming, vaccinations, and sterilization. Choose a simulated contribution below:
          </p>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-2">
            {[
              { rm: 5, label: "2 Days Kibble" },
              { rm: 15, label: "Deworming" },
              { rm: 28, label: "7 Days Kibble" },
              { rm: 90, label: "Sterilization" },
            ].map((opt) => (
              <button
                key={opt.rm}
                type="button"
                onClick={() => {
                  setGroupADonated(opt.rm);
                  onSimulatedDonate?.(opt.rm, `Standard Donate (${opt.label})`, "General Malaysian Rescue Pool");
                }}
                className="rounded-2xl border-2 border-slate-200 hover:border-emerald-500 hover:bg-emerald-50 p-4 transition"
              >
                <div className="text-xl font-extrabold text-emerald-700">RM {opt.rm}</div>
                <div className="text-xs text-slate-600 mt-1">{opt.label}</div>
              </button>
            ))}
          </div>
          {groupADonated !== null && (
            <div className="rounded-xl bg-emerald-600 text-white text-sm font-semibold p-3.5">
              ✓ Simulated RM {groupADonated} contribution recorded (no real charge). Thank you!
            </div>
          )}
        </div>
      </div>
    );
  }

  const activeResult = results[selectedIdx] ?? null;

  const displayedTwin = (() => {
    if (studyGroup === "B" || !activeResult || activeResult.isLikelyNonPet) return null;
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

  const twinIdForUnlock = displayedTwin ? displayedTwin.id : "PHOTO-COACH";
  const unlockKey = activeResult ? `${activeResult.dHashHex}::${twinIdForUnlock}` : "";
  const activeUnlock = unlockKey ? unlockedCards[unlockKey] : undefined;
  const twinPhotoUrl = displayedTwin?.photo_rel ? `${import.meta.env.BASE_URL}${displayedTwin.photo_rel}` : null;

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
    onPhotoSourceUsed("own");
    setError(null);
    setCheckoutOpen(false);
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
    onPhotoSourceUsed("demo");
    setError(null);
    setCheckoutOpen(false);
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

  // Draw 3 Distinct 1080x1350 Social Card Templates (bound strictly to activeUnlock!)
  useEffect(() => {
    const canvas = cardCanvasRef.current;
    if (!canvas || !activeResult || !activeResult.imageUrl || activeResult.isLikelyNonPet) return;
    Promise.all([
      decodeImg(activeResult.imageUrl, activeResult.fileName || "pet"),
      twinPhotoUrl ? decodeImg(twinPhotoUrl, "twin").catch(() => null) : Promise.resolve(null),
    ])
      .then(([petImg, twinImg]) => {
        canvas.width = 1080;
        canvas.height = 1350;
        const ctx = canvas.getContext("2d")!;

        const drawCover = (im: HTMLImageElement, x: number, y: number, w: number, h: number, r: number) => {
          const s = Math.max(w / im.width, h / im.height);
          const sw = im.width * s;
          const sh = im.height * s;
          ctx.save();
          ctx.beginPath();
          ctx.roundRect(x, y, w, h, r);
          ctx.clip();
          ctx.drawImage(im, x + (w - sw) / 2, y + (h - sh) / 2, sw, sh);
          ctx.restore();
        };

        if (cardTemplate === "pet_magazine") {
          ctx.fillStyle = "#0f172a";
          ctx.fillRect(0, 0, 1080, 1350);
          drawCover(petImg, 40, 180, 1000, 820, 24);
          ctx.fillStyle = "#fbbf24";
          ctx.font = "900 84px Georgia, serif";
          ctx.fillText("PAWSFORWARD", 56, 128);
          ctx.fillStyle = "#ffffff";
          ctx.font = "bold 36px Inter, sans-serif";
          ctx.fillText(`${(petName || "MY PET").toUpperCase()}  •  SCORE ${activeResult.pawpularityScore}/100`, 56, 1070);
          ctx.fillStyle = "#cbd5e1";
          ctx.font = "italic 28px Inter, sans-serif";
          ctx.fillText(`"${cardMessage}"`, 56, 1126);
        } else if (cardTemplate === "rescue_hero") {
          ctx.fillStyle = "#f0fdf4";
          ctx.fillRect(0, 0, 1080, 1350);
          ctx.strokeStyle = "#059669";
          ctx.lineWidth = 14;
          ctx.strokeRect(28, 28, 1024, 1294);
          ctx.fillStyle = "#065f46";
          ctx.font = "bold 46px Inter, sans-serif";
          ctx.fillText("OFFICIAL RESCUE HERO CERTIFICATE", 96, 118);
          drawCover(petImg, 140, 168, 800, 580, 24);
          ctx.fillStyle = "#0f172a";
          ctx.font = "bold 40px Inter, sans-serif";
          ctx.fillText(
            displayedTwin ? `${petName} supported ${displayedTwin.id} (${displayedTwin.state})` : `${petName} • Rescue Supporter`,
            72,
            830
          );
          ctx.fillStyle = "#334155";
          ctx.font = "28px Inter, sans-serif";
          ctx.fillText(`"${cardMessage}"`, 72, 892);
        } else {
          // Twin Hearts (Side-by-Side Dual-Pet Collage!)
          const grad = ctx.createLinearGradient(0, 0, 0, 1350);
          grad.addColorStop(0, "#fffbeb");
          grad.addColorStop(1, "#ffe4e6");
          ctx.fillStyle = grad;
          ctx.fillRect(0, 0, 1080, 1350);
          ctx.fillStyle = "#0f172a";
          ctx.fillRect(0, 0, 1080, 140);
          ctx.fillStyle = "#fbbf24";
          ctx.font = "bold 40px Inter, sans-serif";
          ctx.fillText("PAWSFORWARD MY  ❤  SHELTER TWIN", 52, 74);
          ctx.fillStyle = "#cbd5e1";
          ctx.font = "22px Inter, sans-serif";
          ctx.fillText("Every Pet Can Help a Shelter Twin • PetFinder.my AI Fur Good", 52, 114);

          if (twinImg) {
            drawCover(petImg, 48, 190, 470, 560, 24);
            drawCover(twinImg, 562, 190, 470, 560, 24);
            ctx.fillStyle = "#e11d48";
            ctx.beginPath();
            ctx.arc(540, 470, 42, 0, Math.PI * 2);
            ctx.fill();
            ctx.fillStyle = "#ffffff";
            ctx.font = "bold 40px Inter, sans-serif";
            ctx.fillText("❤", 520, 485);
          } else {
            drawCover(petImg, 52, 190, 976, 560, 24);
          }

          ctx.fillStyle = "#0f172a";
          ctx.font = "bold 42px Inter, sans-serif";
          ctx.fillText(
            displayedTwin ? `${petName} ❤ ${displayedTwin.id} (${displayedTwin.state})` : `${petName} • Score ${activeResult.pawpularityScore}/100`,
            52,
            835
          );
          ctx.fillStyle = "#334155";
          ctx.font = "italic 30px Inter, sans-serif";
          ctx.fillText(`"${cardMessage}"`, 52, 895);
        }

        // Proof / Watermark footer bound to exact activeUnlock transaction!
        if (!activeUnlock) {
          ctx.fillStyle = "rgba(15, 23, 42, 0.72)";
          ctx.fillRect(48, 1170, 984, 90);
          ctx.fillStyle = "#ffffff";
          ctx.font = "bold 30px Inter, sans-serif";
          ctx.fillText(`PREVIEW • UNLOCK RM 5 FOR ${twinIdForUnlock} (SIMULATED)`, 84, 1226);
        } else {
          ctx.fillStyle = "#065f46";
          ctx.fillRect(48, 1170, 984, 96);
          ctx.fillStyle = "#ffffff";
          ctx.font = "bold 28px Inter, sans-serif";
          ctx.fillText(`✓ VERIFIED SIMULATED RECEIPT ${activeUnlock.transactionId} • RM ${activeUnlock.amountRm} → ${activeUnlock.twinId}`, 72, 1228);
        }

        ctx.fillStyle = "#64748b";
        ctx.font = "20px Inter, sans-serif";
        ctx.fillText("shang627.github.io/pawsforward-my • Historical case & simulated checkout", 52, 1312);
      })
      .catch(() => {});
  }, [activeResult, displayedTwin, twinPhotoUrl, petName, cardMessage, cardTemplate, activeUnlock, twinIdForUnlock]);

  const downloadCard = () => {
    const canvas = cardCanvasRef.current;
    if (!canvas) return;
    const a = document.createElement("a");
    a.download = `${(petName || "pet").toLowerCase()}-${twinIdForUnlock.toLowerCase()}-${cardTemplate}.png`;
    a.href = canvas.toDataURL("image/png");
    a.click();
  };

  const twinTargetLabel = displayedTwin
    ? `${displayedTwin.id} (${displayedTwin.species}, ${displayedTwin.state})`
    : "General Malaysian Rescue Pool";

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
      {/* Hero */}
      <div className="rounded-3xl bg-gradient-to-br from-amber-50 via-orange-50 to-rose-50 border border-amber-200/80 p-6 md:p-8 flex flex-col md:flex-row md:items-center md:justify-between gap-6 shadow-sm">
        <div className="space-y-2 max-w-2xl">
          <div className="inline-flex items-center gap-1.5 text-xs font-semibold text-amber-900 bg-amber-200/70 px-3 py-1 rounded-full">
            <Heart className="w-3.5 h-3.5 fill-rose-500 text-rose-500" /> {t.hero1Badge}
            {studyGroup !== "C" && <span className="ml-1 font-bold">(Study Group {studyGroup})</span>}
          </div>
          <h2 className="text-2xl md:text-3xl font-extrabold tracking-tight text-slate-900">
            {studyGroup === "B" ? "Score your pet's photo & create a fundraising card." : t.hero1Title}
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
          <p className="text-sm font-semibold">Running private browser AI...</p>
        </div>
      )}

      {results.length > 1 && (
        <div className="bg-white rounded-2xl border border-slate-200 p-4 shadow-sm">
          <div className="flex items-center justify-between mb-3">
            <span className="text-xs font-bold uppercase tracking-wider text-slate-600 flex items-center gap-1.5">
              <Award className="w-4 h-4 text-amber-500" /> Photo Comparison (Real Model Scores)
            </span>
            <span className="text-xs font-bold text-emerald-700 bg-emerald-100 px-2.5 py-0.5 rounded-full">
              Real Score Difference: +{(results[0].pawpularityScore - results[results.length - 1].pawpularityScore).toFixed(1)} pts
            </span>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            {results.map((r, idx) => (
              <button
                key={r.imageUrl || idx}
                type="button"
                onClick={() => {
                  setSelectedIdx(idx);
                  setCheckoutOpen(false);
                }}
                className={`text-left rounded-xl border p-2 transition ${
                  idx === selectedIdx
                    ? "border-amber-500 ring-2 ring-amber-200 bg-amber-50/40"
                    : "border-slate-200 hover:border-slate-300"
                }`}
              >
                <div className="relative h-24 rounded-lg overflow-hidden bg-slate-100 mb-2">
                  <img src={r.imageUrl} alt="" className="w-full h-full object-cover" />
                  <span className={`absolute top-1.5 left-1.5 text-[10px] font-bold px-2 py-0.5 rounded-full ${idx === 0 ? "bg-emerald-600 text-white" : "bg-slate-900/75 text-white"}`}>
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
                  Trained 960-d backbone cosine similarity: {(activeResult.oodScore * 100).toFixed(1)}%
                </p>
              </div>
            </div>
          ) : (
            <>
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                {/* Left Column: Group C gets Dual-Photo Shelter Twin + Milestones; Group B gets Photo Score Summary */}
                <div className="lg:col-span-7 bg-white rounded-3xl border border-slate-200 p-6 shadow-sm space-y-5">
                  {studyGroup === "C" && displayedTwin ? (
                    <>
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
                              onClick={() => {
                                setTwinSpeciesFilter(sp);
                                setCheckoutOpen(false);
                              }}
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

                      {/* SIDE-BY-SIDE DUAL-PET VISUAL MATCH CARD */}
                      <div className="p-4 rounded-2xl bg-gradient-to-r from-amber-50 via-rose-50/40 to-emerald-50 border border-emerald-200/70 space-y-3">
                        <div className="grid grid-cols-11 items-center gap-2">
                          <div className="col-span-5 text-center space-y-1">
                            <img
                              src={activeResult.imageUrl}
                              alt="Your Pet"
                              className="w-full h-40 object-cover rounded-2xl border-2 border-white shadow"
                            />
                            <div className="text-xs font-bold text-slate-800">{petName || "Your Pet"} (Safe at Home)</div>
                          </div>
                          <div className="col-span-1 text-center text-rose-500 font-extrabold text-2xl">❤</div>
                          <div className="col-span-5 text-center space-y-1">
                            {twinPhotoUrl ? (
                              <img
                                src={twinPhotoUrl}
                                alt={displayedTwin.id}
                                className="w-full h-40 object-cover rounded-2xl border-2 border-emerald-300 shadow"
                              />
                            ) : (
                              <div className="w-full h-40 rounded-2xl bg-emerald-100 flex items-center justify-center text-xs font-bold text-emerald-800">
                                {displayedTwin.id}
                              </div>
                            )}
                            <div className="text-xs font-bold text-emerald-900">
                              {displayedTwin.id} ({displayedTwin.state})
                            </div>
                          </div>
                        </div>

                        <div className="flex flex-wrap items-center gap-2 pt-1">
                          <span className="text-xs font-extrabold text-slate-900">
                            {displayedTwin.species}, {displayedTwin.age_m}m • {displayedTwin.state}
                          </span>
                          <span className="text-[11px] font-bold bg-rose-100 text-rose-800 px-2 py-0.5 rounded-full">
                            {displayedTwin.risk_tier || "HIGH"} RISK ({displayedTwin.risk_pct}% &gt;100d)
                          </span>
                        </div>
                        <p className="text-xs text-slate-600">{displayedTwin.story}</p>
                        <p className="text-[10px] text-slate-400">
                          Representative public-domain portrait paired with real anonymized PetFinder.my historical &gt;100-day case • Simulated donation.
                        </p>
                      </div>

                      {/* Care Journey Milestones */}
                      <div className="space-y-2.5">
                        <div className="flex items-center justify-between">
                          <h4 className="text-sm font-bold text-slate-900">
                            {displayedTwin.id}&apos;s Care Milestones (Est. Gap: RM {displayedTwin.burden_rm})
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
                                {m.done ? <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" /> : <Circle className="w-4 h-4 text-slate-400 shrink-0" />}
                                <div>
                                  <div className="text-xs font-bold text-slate-800">{m.label}</div>
                                  <div className="text-[11px] text-slate-500">{m.done ? "Covered" : `Needs RM ${m.rm}`}</div>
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
                    </>
                  ) : (
                    /* Group B View: Photo Score & Coaching without Shelter Twin */
                    <div className="space-y-4">
                      <span className="inline-block text-xs font-bold uppercase tracking-wider bg-amber-100 text-amber-900 px-3 py-1 rounded-full">
                        Group B • AI Photo Coach &amp; Share Card
                      </span>
                      <div className="flex items-center gap-4">
                        <img src={activeResult.imageUrl} alt="" className="w-28 h-28 rounded-2xl object-cover shadow" />
                        <div>
                          <div className="text-xs text-slate-500 font-semibold">Photo Engagement Score</div>
                          <div className="text-4xl font-extrabold text-amber-600">{activeResult.pawpularityScore} / 100</div>
                        </div>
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
                  )}
                </div>

                {/* Right Column: 3-Template 1080x1350 HD Social Card (strictly bound to activeUnlock!) */}
                <div className="lg:col-span-5 bg-white rounded-3xl border border-slate-200 p-5 shadow-sm space-y-3">
                  <div className="flex items-center justify-between">
                    <h3 className="text-sm font-bold text-slate-900 flex items-center gap-1.5">
                      <Heart className="w-4 h-4 text-rose-500" /> 1080×1350 Social Card
                    </h3>
                    <input
                      type="text"
                      value={petName}
                      onChange={(e) => setPetName(e.target.value)}
                      placeholder="Pet Name"
                      className="text-xs border border-slate-300 rounded-lg px-2 py-1 w-24"
                    />
                  </div>
                  <div className="grid grid-cols-3 gap-1.5 text-[11px]">
                    {[
                      { id: "twin_hearts" as CardTemplate, label: "Twin Hearts" },
                      { id: "rescue_hero" as CardTemplate, label: "Rescue Hero" },
                      { id: "pet_magazine" as CardTemplate, label: "Pet Magazine" },
                    ].map((tpl) => (
                      <button
                        key={tpl.id}
                        type="button"
                        onClick={() => setCardTemplate(tpl.id)}
                        className={`py-1.5 rounded-lg font-semibold border transition ${
                          cardTemplate === tpl.id
                            ? "bg-slate-900 text-white border-slate-900"
                            : "bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100"
                        }`}
                      >
                        {tpl.label}
                      </button>
                    ))}
                  </div>
                  <input
                    type="text"
                    value={cardMessage}
                    onChange={(e) => setCardMessage(e.target.value)}
                    placeholder="Custom blessing message..."
                    className="w-full text-xs border border-slate-200 rounded-lg px-3 py-1.5"
                  />
                  <canvas ref={cardCanvasRef} className="w-full rounded-2xl border border-slate-200 shadow-inner" />
                  {!activeUnlock ? (
                    <button
                      type="button"
                      onClick={() => setCheckoutOpen(true)}
                      className="w-full inline-flex items-center justify-center gap-2 bg-emerald-600 hover:bg-emerald-700 text-white text-sm font-bold py-2.5 px-4 rounded-xl transition"
                    >
                      <Sparkles className="w-4 h-4" /> Unlock HD Card for {twinIdForUnlock} — RM 5 (Simulated)
                    </button>
                  ) : (
                    <div className="space-y-1.5">
                      <button
                        type="button"
                        onClick={downloadCard}
                        className="w-full inline-flex items-center justify-center gap-2 bg-slate-900 hover:bg-slate-800 text-white text-sm font-bold py-2.5 px-4 rounded-xl transition"
                      >
                        <Download className="w-4 h-4" /> Download 1080×1350 HD PNG
                      </button>
                      <div className="text-[11px] text-center text-emerald-700 font-medium">
                        Receipt {activeUnlock.transactionId} • Bound to {activeUnlock.twinId}
                      </div>
                    </div>
                  )}
                  {checkoutOpen && !activeUnlock && (
                    <div className="rounded-xl bg-emerald-50 border border-emerald-200 p-3 text-xs space-y-2">
                      <p className="font-semibold text-emerald-900">
                        Simulated Checkout for {twinTargetLabel} (No Real Charge)
                      </p>
                      <p className="text-emerald-800">
                        RM 5.00 (~$1.10 USD) • FPX ~1.5% • Server AI inference: RM 0.00 • Bound to exact receipt ID for {twinIdForUnlock}.
                      </p>
                      <button
                        type="button"
                        onClick={() => {
                          setCheckoutOpen(false);
                          onUnlockCard(
                            unlockKey,
                            activeResult.dHashHex,
                            twinIdForUnlock,
                            5,
                            `HD 1080×1350 Card (${petName || "Pet"}, ${cardTemplate})`,
                            twinTargetLabel
                          );
                        }}
                        className="w-full bg-emerald-600 hover:bg-emerald-700 text-white font-semibold py-2 rounded-lg"
                      >
                        Confirm Simulated RM 5 for {twinIdForUnlock}
                      </button>
                    </div>
                  )}
                </div>
              </div>

              {/* Collapsible Technical AI Photo Coach & CAM Diagnostics */}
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
                                <div className={`h-full rounded-full ${attr.flagged ? "bg-amber-500" : "bg-emerald-500"}`} style={{ width: `${pct}%` }} />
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
