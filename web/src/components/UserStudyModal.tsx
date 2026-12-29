import React, { useState } from "react";
import { CheckCircle2, ClipboardCheck, Copy, Download, X } from "lucide-react";

export interface StudyResponse {
  id: string;
  timestamp: string;
  group: "A" | "B" | "C";
  uploadedPhoto: boolean;
  simulatedDonateRm: number;
  wouldPay: "yes" | "maybe" | "no";
  maxWtpRm: number;
  wouldShare: boolean;
  wouldReturn: boolean;
  feedback: string;
}

interface Props {
  open: boolean;
  onClose: () => void;
  studyGroup: "A" | "B" | "C";
  hasUploadedPhoto: boolean;
  sessionDonatedRm: number;
}

const STORAGE_KEY = "pawsforward_wtp_study_v1";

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
  studyGroup,
  hasUploadedPhoto,
  sessionDonatedRm,
}) => {
  const [wouldPay, setWouldPay] = useState<"yes" | "maybe" | "no">("yes");
  const [maxWtpRm, setMaxWtpRm] = useState<number>(10);
  const [wouldShare, setWouldShare] = useState<boolean>(true);
  const [wouldReturn, setWouldReturn] = useState<boolean>(true);
  const [feedback, setFeedback] = useState("");
  const [submitted, setSubmitted] = useState<StudyResponse | null>(null);
  const [copied, setCopied] = useState(false);

  if (!open) return null;

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const entry: StudyResponse = {
      id: `U-${Math.random().toString(36).slice(2, 8).toUpperCase()}`,
      timestamp: new Date().toISOString(),
      group: studyGroup,
      uploadedPhoto: hasUploadedPhoto,
      simulatedDonateRm: sessionDonatedRm,
      wouldPay,
      maxWtpRm: wouldPay === "no" ? 0 : maxWtpRm,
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
    const header = "id,timestamp,group,uploadedPhoto,simulatedDonateRm,wouldPay,maxWtpRm,wouldShare,wouldReturn,feedback";
    const lines = rows.map(
      (r) =>
        `${r.id},${r.timestamp},${r.group},${r.uploadedPhoto},${r.simulatedDonateRm},${r.wouldPay},${r.maxWtpRm},${r.wouldShare},${r.wouldReturn},"${(r.feedback || "").replace(/"/g, '""')}"`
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
              Exploratory User Study • Group {studyGroup}
            </span>
            <h3 className="text-lg font-extrabold text-slate-900 mt-1.5">
              30-Second Pet Owner Feedback
            </h3>
            <p className="text-xs text-slate-500">
              Anonymous research for PetFinder.my AI Fur Good (no personal data collected).
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-1.5 rounded-lg hover:bg-slate-100 text-slate-500"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {!submitted ? (
          <form onSubmit={handleSubmit} className="space-y-3.5 text-xs">
            <div>
              <label className="block font-bold text-slate-800 mb-1.5">
                1. Would you realistically pay RM 5–15 to help your pet&apos;s Shelter Twin or unlock the HD card?
              </label>
              <div className="grid grid-cols-3 gap-2">
                {[
                  { v: "yes" as const, l: "Yes, likely" },
                  { v: "maybe" as const, l: "Maybe" },
                  { v: "no" as const, l: "No" },
                ].map((opt) => (
                  <button
                    key={opt.v}
                    type="button"
                    onClick={() => setWouldPay(opt.v)}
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

            {wouldPay !== "no" && (
              <div>
                <label className="block font-bold text-slate-800 mb-1">
                  2. Comfortable micro-donation amount: <strong>RM {maxWtpRm}</strong> (~${(maxWtpRm / 4.45).toFixed(2)} USD)
                </label>
                <div className="flex gap-1.5">
                  {[5, 10, 15, 25, 50].map((amt) => (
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

            <div className="grid grid-cols-2 gap-2.5 pt-1">
              <label className="flex items-center gap-2 p-2.5 rounded-xl bg-slate-50 border border-slate-200 cursor-pointer font-medium text-slate-700">
                <input
                  type="checkbox"
                  checked={wouldShare}
                  onChange={(e) => setWouldShare(e.target.checked)}
                  className="accent-emerald-600"
                />
                Would share card on social media
              </label>
              <label className="flex items-center gap-2 p-2.5 rounded-xl bg-slate-50 border border-slate-200 cursor-pointer font-medium text-slate-700">
                <input
                  type="checkbox"
                  checked={wouldReturn}
                  onChange={(e) => setWouldReturn(e.target.checked)}
                  className="accent-emerald-600"
                />
                Would use again / check twin updates
              </label>
            </div>

            <div>
              <label className="block font-bold text-slate-800 mb-1">
                3. One thing that would make you trust or donate more (optional):
              </label>
              <input
                type="text"
                value={feedback}
                onChange={(e) => setFeedback(e.target.value)}
                placeholder="e.g., vet receipt proof, monthly update photo..."
                className="w-full border border-slate-300 rounded-xl px-3 py-2"
              />
            </div>

            <button
              type="submit"
              className="w-full bg-slate-900 hover:bg-slate-800 text-white font-bold py-2.5 rounded-xl transition"
            >
              Submit Anonymous Response
            </button>
          </form>
        ) : (
          <div className="space-y-3 text-xs">
            <div className="rounded-xl bg-emerald-50 border border-emerald-200 p-3.5 text-emerald-900 flex items-start gap-2">
              <CheckCircle2 className="w-5 h-5 text-emerald-600 shrink-0" />
              <div>
                <div className="font-bold">Thank you! Response {submitted.id} recorded locally.</div>
                <p className="text-emerald-800 mt-0.5">
                  Copy your anonymous 1-line JSON below and send it back to the study organizer (or export CSV).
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
