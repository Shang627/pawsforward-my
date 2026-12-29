export type Lang = "en" | "ms";

export const COPY = {
  en: {
    brand: "PawsForward MY",
    tagline: "Zero-Cost Client-Side AI Fundraising & Fair Rescue Allocation for PetFinder.my",
    poolLabel: "Simulated Rescue Pool",
    tab1: "1. AI Photo Coach, A/B & Shelter Twin",
    tab2: "2. Stay-Risk & PetFinder Widget",
    tab3: "3. Anti-Fraud, Ledger & Unit Economics",
    hero1Badge: "100% Browser Distilled ONNX (12.4 MB • $0.00 Server Cost • OOD 0.988 AUC)",
    hero1Title: "AI Photo Coach, Multi-Photo A/B Ranker & Shelter Twin Studio",
    hero1Desc:
      "Upload 1 to 4 fresh pet photos. Our distilled multi-task ONNX model runs locally in your browser to reject non-pet spam (OOD), rank your best cover photo, diagnose 12 composition traits with a CAM heatmap, and match your pet to a high-risk Malaysian Shelter Twin.",
    uploadBtn: "Upload 1–4 Pet Photos",
    oodWarningTitle: "Non-Pet Image Detected (OOD Guard Triggered)",
    oodWarningDesc:
      "This upload looks like a screenshot, text graphic, or non-pet image (low cosine similarity to pet manifold). Fundraising cards & rescue pool submissions are paused to protect donors from spam.",
    twinTitle: "Your Pet's High-Risk Malaysian Shelter Twin",
    twinSubtitle: "Matched via 128-d in-browser ONNX cosine similarity — bond with & sponsor a real lookalike at >100-day stay risk",
    hero2Badge: "V3 Multimodal LightGBM + Bilingual TF-IDF + Browser ONNX (165 KB JS • GroupKFold AUC 0.770)",
    hero2Title: "Rescuer Stay-Risk Estimator & PetFinder.my Drop-In Widget",
    hero2Desc:
      "Enter any brand-new Malaysian rescue listing (English or Bahasa Melayu). Our zero-API browser model predicts calibrated >100-day stay risk, RM care burden, and renders an embeddable PetFinder.my micro-sponsor widget with automatic adoption rollover.",
    rolloverNote: "Auto-Rollover Guarantee: If this pet is adopted before funds are spent, 100% of remaining credit automatically rolls over to the next highest-urgency rescue (logged on the SHA-256 ledger).",
    ledgerTitle: "Tamper-Evident Public Donation Ledger (Browser SHA-256 Hash Chain)",
    verifyLedger: "Verify SHA-256 Chain",
    ledgerVerified: "Chain Verified: All entries cryptographically intact (0 tampered blocks).",
    camTitle: "Visual Attention Map (CAM)",
    predictedPaw: "Predicted Pawpularity",
    coachingTitle: "Actionable Reshoot Coaching",
    attrTitle: "Multi-Task 12-Attribute Photo Diagnostics (Live Distilled ONNX Head)",
    footerText:
      "Built for PetFinder.my - AI Fur Good • PawsForward MY • All ML models run locally in your browser (Distilled ONNX + Pure JS LightGBM + TF-IDF) at $0.00/mo inference cost • Payment & sponsor flows are simulated • MIT / Apache 2.0 Open Source.",
  },
  ms: {
    brand: "PawsForward MY",
    tagline: "Sistem Kutipan Dana AI Tanpa Kos Pelayan & Agihan Adil untuk PetFinder.my",
    poolLabel: "Dana Bantuan Simulasi",
    tab1: "1. Jurulatih Foto AI, A/B & Kembar Haiwan",
    tab2: "2. Risiko Menunggu & Widget PetFinder",
    tab3: "3. Anti-Penipuan, Lejar SHA-256 & Kos",
    hero1Badge: "100% ONNX Pelayar (12.4 MB • Kos Pelayan RM 0.00 • Kawalan OOD 0.988 AUC)",
    hero1Title: "Jurulatih Foto AI, Pilihan Foto Terbaik & Kembar Haiwan Terbiar",
    hero1Desc:
      "Muat naik 1 hingga 4 foto haiwan baharu. Model ONNX berjalan terus dalam pelayar anda untuk menapis gambar bukan haiwan (OOD), memilih gambar muka depan terbaik, menganalisis 12 ciri komposisi, dan memadankan haiwan anda dengan 'Kembar' di pusat perlindungan Malaysia yang berisiko tinggi.",
    uploadBtn: "Muat Naik 1–4 Foto Haiwan",
    oodWarningTitle: "Gambar Bukan Haiwan Dikesan (Kawalan OOD Aktif)",
    oodWarningDesc:
      "Muat naik ini kelihatan seperti tangkapan skrin atau bukan gambar haiwan peliharaan. Kad kutipan dana ditangguhkan untuk melindungi penderma daripada spam.",
    twinTitle: "Kembar Perlindungan Berisiko Tinggi di Malaysia",
    twinSubtitle: "Dipadankan melalui kesamaan vektor ONNX 128-d dalam pelayar — bantu haiwan seiras yang berisiko menunggu >100 hari",
    hero2Badge: "LightGBM V3 Multimod + TF-IDF Dwibahasa + ONNX (165 KB JS • GroupKFold AUC 0.770)",
    hero2Title: "Anggaran Risiko Menunggu & Widget Terbenam PetFinder.my",
    hero2Desc:
      "Masukkan profil haiwan penyelamatan baharu (Bahasa Melayu atau Inggeris). Model tanpa API ini mengira kebarangkalian menunggu >100 hari, anggaran kos makanan/vet (RM), dan memaparkan widget penajaan mikro PetFinder.my.",
    rolloverNote: "Jaminan Pindahan Automatik: Jika haiwan ini berjaya diambil angkat, baki dana akan dipindahkan secara automatik kepada haiwan paling kritikal seterusnya (direkod dalam lejar SHA-256).",
    ledgerTitle: "Lejar Derma Awam Kalis Gangguan (Rantaian Hash SHA-256)",
    verifyLedger: "Sahkan Rantaian SHA-256",
    ledgerVerified: "Rantaian Disahkan: Semua rekod derma sah dan tidak diubah suai.",
    camTitle: "Peta Perhatian Visual (CAM)",
    predictedPaw: "Ramalan Skor Pawpularity",
    coachingTitle: "Panduan Penambahbaikan Foto",
    attrTitle: "Diagnostik 12 Ciri Komposisi Foto (Model ONNX Langsung)",
    footerText:
      "Dibina untuk PetFinder.my - AI Fur Good • PawsForward MY • Semua model AI berjalan terus dalam pelayar (ONNX + LightGBM JS + TF-IDF) pada kos pelayan RM 0.00/bulan • Aliran pembayaran adalah simulasi • Sumber Terbuka MIT / Apache 2.0.",
  },
} as const;
