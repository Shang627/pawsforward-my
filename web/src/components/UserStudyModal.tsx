import React, { useState } from "react";
import { CheckCircle2, ClipboardCheck, Copy, Download, X } from "lucide-react";
import { Lang } from "../i18n";

export interface StudyResponse {
  id: string;
  timestamp: string;
  lang: Lang;
  group: "A" | "B" | "C";
  usedOwnPhoto: boolean;
  usedDemoPhoto: boolean;
  simulatedDonateRm: number;
  completedSimulatedPayment: boolean;
  wouldPay: "yes" | "maybe" | "no";
  maxWtpRm: number;
  wouldShare: boolean;
  wouldReturn: boolean;
  feedback: string;
}

interface Props {
  open: boolean;
  onClose: () => void;
  lang: Lang;
  studyGroup: "A" | "B" | "C";
  usedOwnPhoto: boolean;
  usedDemoPhoto: boolean;
  sessionDonatedRm: number;
}

const STORAGE_KEY = "pawsforward_wtp_study_v2";

export function loadSavedResponses(): StudyResponse[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    return raw ? (JSON.parse(raw) as StudyResponse[]) : [];
  } catch {
    return [];
  }
}

export const UserStudyModal: React.FC<Props> = ({
  open,
  onClose,
  lang,
  studyGroup,
  usedOwnPhoto,
  usedDemoPhoto,
  sessionDonatedRm,
}) => {
  // Strictly NO pre-selected default answers (prevents response bias!)
  const [wouldPay, setWouldPay] = useState<"yes" | "maybe" | "no" | null>(null);
  const [maxWtpRm, setMaxWtpRm] = useState<number | null>(null);
  const [wouldShare, setWouldShare] = useState<boolean | null>(null);
  const [wouldReturn, setWouldReturn] = useState<boolean | null>(null);
  const [feedback, setFeedback] = useState("");
  const [submitted, setSubmitted] = useState<StudyResponse | null>(null);
  const [copied, setCopied] = useState(false);

  if (!open) return null;

  const isMs = lang === "ms";
  const canSubmit =
    wouldPay !== null &&
    (wouldPay === "no" || maxWtpRm !== null) &&
    wouldShare !== null &&
    wouldReturn !== null;

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!canSubmit || !wouldPay || wouldShare === null || wouldReturn === null) return;
    const entry: StudyResponse = {
      id: `U-${Math.random().toString(36).slice(2, 8).toUpperCase()}`,
      timestamp: new Date().toISOString(),
      lang,
      group: studyGroup,
      usedOwnPhoto,
      usedDemoPhoto,
      simulatedDonateRm: sessionDonatedRm,
      completedSimulatedPayment: sessionDonatedRm > 0,
      wouldPay,
      maxWtpRm: wouldPay === "no" ? 0 : (maxWtpRm ?? 0),
      wouldShare,
      wouldReturn,
      feedback: feedback.trim().slice(0, 240),
    };
    const prev = loadSavedResponses();
    localStorage.setItem(STORAGE_KEY, JSON.stringify([...prev, entry]));
    setSubmitted(entry);
  };

  const exportCsv = () => {
    const rows = loadSavedResponses();
    const header =
      "id,timestamp,lang,group,usedOwnPhoto,usedDemoPhoto,simulatedDonateRm,completedSimulatedPayment,wouldPay,maxWtpRm,wouldShare,wouldReturn,feedback";
    const lines = rows.map(
      (r) =>
        `${r.id},${r.timestamp},${r.lang},${r.group},${r.usedOwnPhoto},${r.usedDemoPhoto},${r.simulatedDonateRm},${r.completedSimulatedPayment},${r.wouldPay},${r.maxWtpRm},${r.wouldShare},${r.wouldReturn},"${(r.feedback || "").replace(/"/g, '""')}"`
    );
    const blob = new Blob([[header, ...lines].join("\n")], { type: "text/csv" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "pawsforward_user_study_responses.csv";
    a.click();
  };

  return (
    <div className="fixed inset-0 z-50 bg-slate-900/60 backdrop-blur-xs flex items-center justify-center p-4">
      <div className="bg-white rounded-3xl max-w-md w-full p-6 shadow-xl border border-slate-200 space-y-4">
        <div className="flex items-start justify-between gap-2">
          <div>
            <span className="text-[11px] font-bold uppercase tracking-wider text-emerald-700 bg-emerald-100 px-2.5 py-0.5 rounded-full">
              {isMs ? `Kajian Pengguna • Kumpulan ${studyGroup}` : `Exploratory User Study • Group ${studyGroup}`}
            </span>
            <h3 className="text-lg font-extrabold text-slate-900 mt-1.5">
              {isMs ? "Maklum Balas 30 Saat (Tanpa Nama)" : "30-Second Anonymous Feedback"}
            </h3>
            <p className="text-xs text-slate-500">
              {isMs
                ? "Semua soalan tiada pilihan lalai — sila pilih jawapan jujur anda."
                : "No pre-selected defaults — please select your honest answers."}
            </p>
          </div>
          <button type="button" onClick={onClose} className="p-1.5 rounded-lg hover:bg-slate-100 text-slate-500">
            <X className="w-4 h-4" />
          </button>
        </div>

        {!submitted ? (
          <form onSubmit={handleSubmit} className="space-y-3.5 text-xs">
            <div>
              <label className="block font-bold text-slate-800 mb-1.5">
                {isMs
                  ? "1. Adakah anda sanggup menderma RM 5–15 melalui pengalaman ini?"
                  : "1. Would you realistically donate RM 5–15 through this experience?"}
              </label>
              <div className="grid grid-cols-3 gap-2">
                {[
                  { v: "yes" as const, l: isMs ? "Ya" : "Yes, likely" },
                  { v: "maybe" as const, l: isMs ? "Mungkin" : "Maybe" },
                  { v: "no" as const, l: isMs ? "Tidak" : "No" },
                ].map((opt) => (
                  <button
                    key={opt.v}
                    type="button"
                    onClick={() => {
                      setWouldPay(opt.v);
                      if (opt.v === "no") setMaxWtpRm(0);
                    }}
                    className={`py-2 rounded-xl font-semibold border transition ${
                      wouldPay === opt.v
                        ? "bg-emerald-600 text-white border-emerald-600"
                        : "bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100"
                    }`}
                  >
                    {opt.l}
                  </button>
                ))}
              </div>
            </div>

            {wouldPay !== null && wouldPay !== "no" && (
              <div>
                <label className="block font-bold text-slate-800 mb-1">
                  {isMs ? "2. Jumlah derma mikro yang selesa (RM):" : "2. Comfortable micro-donation amount (RM):"}
                </label>
                <div className="flex gap-1.5">
                  {[0, 5, 10, 15, 25].map((amt) => (
                    <button
                      key={amt}
                      type="button"
                      onClick={() => setMaxWtpRm(amt)}
                      className={`flex-1 py-1.5 rounded-lg font-bold border ${
                        maxWtpRm === amt
                          ? "bg-amber-400 text-slate-900 border-amber-500"
                          : "bg-white text-slate-700 border-slate-200"
                      }`}
                    >
                      RM {amt}
                    </button>
                  ))}
                </div>
              </div>
            )}

            <div className="grid grid-cols-2 gap-2.5">
              <div>
                <div className="font-bold text-slate-800 mb-1">
                  {isMs ? "3. Kongsi di media sosial?" : "3. Share on social media?"}
                </div>
                <div className="grid grid-cols-2 gap-1.5">
                  {[true, false].map((val) => (
                    <button
                      key={String(val)}
                      type="button"
                      onClick={() => setWouldShare(val)}
                      className={`py-1.5 rounded-lg font-semibold border ${
                        wouldShare === val
                          ? "bg-slate-900 text-white border-slate-900"
                          : "bg-slate-50 text-slate-700 border-slate-200"
                      }`}
                    >
                      {val ? (isMs ? "Ya" : "Yes") : (isMs ? "Tidak" : "No")}
                    </button>
                  ))}
                </div>
              </div>
              <div>
                <div className="font-bold text-slate-800 mb-1">
                  {isMs ? "4. Guna lagi nanti?" : "4. Use again later?"}
                </div>
                <div className="grid grid-cols-2 gap-1.5">
                  {[true, false].map((val) => (
                    <button
                      key={String(val)}
                      type="button"
                      onClick={() => setWouldReturn(val)}
                      className={`py-1.5 rounded-lg font-semibold border ${
                        wouldReturn === val
                          ? "bg-slate-900 text-white border-slate-900"
                          : "bg-slate-50 text-slate-700 border-slate-200"
                      }`}
                    >
                      {val ? (isMs ? "Ya" : "Yes") : (isMs ? "Tidak" : "No")}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <div>
              <label className="block font-bold text-slate-800 mb-1">
                {isMs ? "5. Cadangan tambahan (pilihan):" : "5. Optional feedback:"}
              </label>
              <input
                type="text"
                value={feedback}
                onChange={(e) => setFeedback(e.target.value)}
                placeholder={isMs ? "cth. resit klinik vet..." : "e.g., vet receipt proof..."}
                className="w-full border border-slate-300 rounded-xl px-3 py-2"
              />
            </div>

            <button
              type="submit"
              disabled={!canSubmit}
              className={`w-full font-bold py-2.5 rounded-xl transition ${
                canSubmit
                  ? "bg-slate-900 hover:bg-slate-800 text-white"
                  : "bg-slate-200 text-slate-400 cursor-not-allowed"
              }`}
            >
              {isMs ? "Hantar Jawapan Tanpa Nama" : "Submit Anonymous Response"}
            </button>
          </form>
        ) : (
          <div className="space-y-3 text-xs">
            <div className="rounded-xl bg-emerald-50 border border-emerald-200 p-3.5 text-emerald-900 flex items-start gap-2">
              <CheckCircle2 className="w-5 h-5 text-emerald-600 shrink-0" />
              <div>
                <div className="font-bold">Thank you! Response {submitted.id} recorded.</div>
                <p className="text-emerald-800 mt-0.5">
                  Copy the 1-line anonymous JSON below and send it back to the study organizer.
                </p>
              </div>
            </div>
            <div className="flex gap-2">
              <button
                type="button"
                onClick={() => {
                  navigator.clipboard?.writeText(JSON.stringify(submitted));
                  setCopied(true);
                  setTimeout(() => setCopied(false), 2500);
                }}
                className="flex-1 inline-flex items-center justify-center gap-1.5 bg-slate-900 hover:bg-slate-800 text-white font-semibold py-2 rounded-xl"
              >
                {copied ? <ClipboardCheck className="w-4 h-4" /> : <Copy className="w-4 h-4" />}
                {copied ? "Copied JSON!" : "Copy 1-Line JSON"}
              </button>
              <button
                type="button"
                onClick={exportCsv}
                className="inline-flex items-center justify-center gap-1.5 bg-slate-100 hover:bg-slate-200 text-slate-800 font-semibold px-3.5 py-2 rounded-xl"
              >
                <Download className="w-4 h-4" /> CSV
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
