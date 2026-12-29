import React, { useEffect, useRef, useState } from "react";
import {
  Activity,
  Camera,
  ClipboardList,
  Globe,
  Heart,
  PawPrint,
  ShieldCheck,
} from "lucide-react";
import { COPY, Lang } from "./i18n";
import { CardUnlock, PhotoCoachTab } from "./components/PhotoCoachTab";
import { RescueRiskTab } from "./components/RescueRiskTab";
import { AntiFraudImpactTab } from "./components/AntiFraudImpactTab";
import { UserStudyModal } from "./components/UserStudyModal";
import { createLedgerEntry, LedgerEntry } from "./ml/hashChainLedger";
import { loadPawpularitySession, VisionAnalysisResult } from "./ml/pawpularityOnnxEngine";

type TabId = "photo" | "risk" | "impact";

function EmbeddedWidgetMode() {
  const params = new URLSearchParams(window.location.search);
  const name = params.get("name") || "Kopi";
  const risk = Number(params.get("risk") || "53");
  const burden = Number(params.get("burden") || "570");
  const [donated, setDonated] = useState<number | null>(null);
  return (
    <div className="min-h-screen bg-transparent p-3 flex items-center justify-center">
      <div className="max-w-md w-full rounded-2xl border-2 border-emerald-400 bg-white p-4 shadow-md space-y-3">
        <div className="flex items-center justify-between">
          <span className="text-xs font-extrabold text-emerald-800 flex items-center gap-1.5">
            <PawPrint className="w-4 h-4 text-amber-500" /> PawsForward MY • PetFinder.my Widget
          </span>
          <span className="text-[10px] font-semibold bg-emerald-100 text-emerald-800 px-2 py-0.5 rounded-full">
            $0 Server AI
          </span>
        </div>
        <p className="text-xs text-slate-700">
          <strong>{name}</strong> has a <strong>{risk}%</strong> calibrated risk of waiting &gt;100 days
          (est. care gap <strong>RM {burden}</strong>). Sponsor a milestone (Prototype Embed):
        </p>
        <div className="grid grid-cols-3 gap-2">
          {[
            { rm: 5, label: "2d Kibble" },
            { rm: 15, label: "Deworming" },
            { rm: 90, label: "Sterilize" },
          ].map((b) => (
            <button
              key={b.label}
              type="button"
              onClick={() => setDonated(b.rm)}
              className="rounded-xl border border-emerald-200 hover:bg-emerald-50 py-2 text-center transition"
            >
              <div className="text-sm font-extrabold text-emerald-700">RM {b.rm}</div>
              <div className="text-[10px] text-slate-600">{b.label}</div>
            </button>
          ))}
        </div>
        {donated !== null && (
          <div className="rounded-lg bg-emerald-600 text-white text-[11px] p-2 font-medium">
            ✓ Simulated RM {donated} DuitNow/FPX pledge recorded for {name} (98.5% net to care)!
          </div>
        )}
      </div>
    </div>
  );
}

export default function App() {
  if (typeof window !== "undefined" && new URLSearchParams(window.location.search).get("embed") === "1") {
    return <EmbeddedWidgetMode />;
  }

  const [lang, setLang] = useState<Lang>("en");
  const [activeTab, setActiveTab] = useState<TabId>("photo");

  // Lifted state so switching tabs NEVER loses uploaded photos, filter, unlocked cards, or funded milestones!
  const [photoResults, setPhotoResults] = useState<VisionAnalysisResult[]>([]);
  const [selectedPhotoIdx, setSelectedPhotoIdx] = useState(0);
  const [unlockedCards, setUnlockedCards] = useState<Record<string, CardUnlock>>({});
  const [twinSpeciesFilter, setTwinSpeciesFilter] = useState<"All" | "Dog" | "Cat">("All");
  const [fundedMilestones, setFundedMilestones] = useState<Record<string, boolean>>({});
  const [studyOpen, setStudyOpen] = useState(false);
  const [sessionDonatedRm, setSessionDonatedRm] = useState(0);
  const [usedOwnPhoto, setUsedOwnPhoto] = useState(false);
  const [usedDemoPhoto, setUsedDemoPhoto] = useState(false);
  const [studyGroup] = useState<"A" | "B" | "C">(() => {
    const params = new URLSearchParams(window.location.search);
    const p = params.get("group")?.toUpperCase();
    if (p === "A" || p === "B" || p === "C") {
      try { localStorage.setItem("pf_study_group", p); } catch {}
      return p;
    }
    if (params.get("experiment") === "1") {
      try {
        const saved = localStorage.getItem("pf_study_group");
        if (saved === "A" || saved === "B" || saved === "C") return saved;
        const pick = (["A", "C"] as const)[Math.floor(Math.random() * 2)];
        localStorage.setItem("pf_study_group", pick);
        return pick;
      } catch {}
    }
    return "C";
  });

  const [latestDHash, setLatestDHash] = useState<string | undefined>(undefined);
  const [latestEmbedding, setLatestEmbedding] = useState<number[] | undefined>(undefined);
  const [latestVision, setLatestVision] = useState<VisionAnalysisResult | null>(null);
  const [poolTotalRm, setPoolTotalRm] = useState<number>(1240);
  const [recentTx, setRecentTx] = useState<string | null>(null);
  const [ledger, setLedger] = useState<LedgerEntry[]>([]);

  const ledgerRef = useRef<LedgerEntry[]>([]);
  const initStartedRef = useRef(false);
  const appendQueueRef = useRef<Promise<void>>(Promise.resolve());

  const t = COPY[lang];

  useEffect(() => {
    loadPawpularitySession().catch(() => {});
    if (initStartedRef.current) return;
    initStartedRef.current = true;
    appendQueueRef.current = appendQueueRef.current.then(async () => {
      const b1 = await createLedgerEntry(null, "Genesis Simulated Seed", "Historical PetFinder.my Pool", 5);
      ledgerRef.current = [b1];
      setLedger([b1]);
    });
  }, []);

  const handleSimulatedDonate = (amountRm: number, donorAction: string, targetPet: string) => {
    setPoolTotalRm((prev) => prev + amountRm);
    setSessionDonatedRm((prev) => prev + amountRm);
    setRecentTx(`+RM ${amountRm} (${donorAction} → ${targetPet})`);
    appendQueueRef.current = appendQueueRef.current.then(async () => {
      const cur = ledgerRef.current;
      const last = cur.length > 0 ? cur[cur.length - 1] : null;
      const entry = await createLedgerEntry(last, donorAction, targetPet, amountRm);
      const next = [...cur, entry];
      ledgerRef.current = next;
      setLedger(next);
    });
  };

  const handleFundMilestone = (key: string, amountRm: number, label: string, targetPet: string) => {
    setFundedMilestones((prev) => ({ ...prev, [key]: true }));
    handleSimulatedDonate(amountRm, `Milestone: ${label}`, targetPet);
  };

  const handleUnlockCard = (
    unlockKey: string,
    photoId: string,
    twinId: string,
    amountRm: number,
    donorAction: string,
    targetPet: string
  ) => {
    const txId = `TX-${Math.random().toString(36).slice(2, 8).toUpperCase()}`;
    setUnlockedCards((prev) => ({
      ...prev,
      [unlockKey]: {
        transactionId: txId,
        photoId,
        twinId,
        amountRm,
        createdAt: new Date().toISOString(),
      },
    }));
    handleSimulatedDonate(amountRm, `${donorAction} [${txId}]`, targetPet);
  };

  return (
    <div className="min-h-screen bg-slate-50 flex flex-col">
      <header className="bg-slate-900 text-white border-b border-slate-800 sticky top-0 z-20">
        <div className="max-w-6xl mx-auto px-4 py-3.5 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <div className="w-9 h-9 rounded-xl bg-amber-400 text-slate-900 flex items-center justify-center shadow">
              <PawPrint className="w-5 h-5" />
            </div>
            <div>
              <h1 className="text-base font-extrabold tracking-tight leading-tight">{t.brand}</h1>
              <p className="text-[11px] text-slate-400">{t.tagline}</p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setStudyOpen(true)}
              className="inline-flex items-center gap-1.5 text-xs font-semibold bg-amber-400/15 hover:bg-amber-400/25 border border-amber-400/40 text-amber-300 px-3 py-1.5 rounded-xl transition"
            >
              <ClipboardList className="w-3.5 h-3.5" />
              Study Survey (30s)
            </button>
            <button
              type="button"
              onClick={() => setLang((l) => (l === "en" ? "ms" : "en"))}
              className="inline-flex items-center gap-1.5 text-xs font-semibold bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-200 px-3 py-1.5 rounded-xl transition"
            >
              <Globe className="w-3.5 h-3.5 text-amber-400" />
              {lang === "en" ? "EN / BM" : "BM / EN"}
            </button>
            <div className="rounded-xl bg-emerald-500/15 border border-emerald-400/30 px-3 py-1.5 text-xs flex items-center gap-2">
              <Heart className="w-3.5 h-3.5 text-emerald-400 fill-emerald-400" />
              <span className="text-slate-300">{t.poolLabel}:</span>
              <strong className="text-emerald-300 font-bold">RM {poolTotalRm}</strong>
            </div>
          </div>
        </div>

        <div className="max-w-6xl mx-auto px-4 flex gap-1 overflow-x-auto">
          {[
            { id: "photo" as TabId, label: t.tab1, icon: Camera },
            { id: "risk" as TabId, label: t.tab2, icon: Activity },
            { id: "impact" as TabId, label: t.tab3, icon: ShieldCheck },
          ].map((tab) => {
            const Icon = tab.icon;
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveTab(tab.id)}
                className={`inline-flex items-center gap-1.5 px-4 py-2.5 text-xs font-semibold border-b-2 transition whitespace-nowrap ${
                  active
                    ? "border-amber-400 text-amber-300"
                    : "border-transparent text-slate-400 hover:text-white"
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                {tab.label}
              </button>
            );
          })}
        </div>
      </header>

      {recentTx && (
        <div className="bg-emerald-600 text-white text-xs text-center py-1.5 px-4 font-medium">
          Session SHA-256 Ledger Appended: {recentTx} (Simulated — no real charge).
        </div>
      )}

      <main className="max-w-6xl w-full mx-auto px-4 py-6 flex-1">
        {activeTab === "photo" && (
          <PhotoCoachTab
            lang={lang}
            studyGroup={studyGroup}
            results={photoResults}
            setResults={setPhotoResults}
            selectedIdx={selectedPhotoIdx}
            setSelectedIdx={setSelectedPhotoIdx}
            unlockedCards={unlockedCards}
            onUnlockCard={handleUnlockCard}
            twinSpeciesFilter={twinSpeciesFilter}
            setTwinSpeciesFilter={setTwinSpeciesFilter}
            fundedMilestones={fundedMilestones}
            onFundMilestone={handleFundMilestone}
            onPhotoSourceUsed={(src) => {
              if (src === "own") setUsedOwnPhoto(true);
              else setUsedDemoPhoto(true);
            }}
            onAnalysisComplete={(res) => {
              setLatestDHash(res.dHashHex);
              setLatestEmbedding(res.embedding);
              setLatestVision(res);
            }}
            onSimulatedDonate={handleSimulatedDonate}
          />
        )}
        {activeTab === "risk" && (
          <RescueRiskTab
            lang={lang}
            latestVision={latestVision}
            onSimulatedDonate={handleSimulatedDonate}
          />
        )}
        {activeTab === "impact" && (
          <AntiFraudImpactTab
            lang={lang}
            latestDHash={latestDHash}
            latestEmbedding={latestEmbedding}
            ledger={ledger}
          />
        )}
      </main>

      <footer className="border-t border-slate-200 bg-white py-4 px-4 text-center text-xs text-slate-500">
        {t.footerText}
      </footer>

      <UserStudyModal
        open={studyOpen}
        onClose={() => setStudyOpen(false)}
        lang={lang}
        studyGroup={studyGroup}
        usedOwnPhoto={usedOwnPhoto}
        usedDemoPhoto={usedDemoPhoto}
        sessionDonatedRm={sessionDonatedRm}
      />
    </div>
  );
}
