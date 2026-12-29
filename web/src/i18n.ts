export type Lang = "en" | "ms";

export const COPY = {
  en: {
    brand: "PawsForward MY",
    tagline: "Every Pet Can Help a Shelter Twin — Zero Server-Side AI Inference Cost",
    poolLabel: "Simulated Rescue Pool",
    tab1: "1. Find Shelter Twin & Photo Coach",
    tab2: "2. Stay-Risk & PetFinder Widget",
    tab3: "3. Live Allocator, Safeguards & Cost",
    hero1Badge: "Free · Private (Runs in Browser) · No Sign-Up",
    hero1Title: "Your pet has a twin who needs you.",
    hero1Desc:
      "Upload 1–4 photos of your pet. Our private browser AI matches them with a real anonymized historical Malaysian rescue facing >100-day shelter wait risk, lets you fund concrete care milestones, and coaches your best cover photo.",
    uploadBtn: "Find My Pet's Twin",
    oodWarningTitle: "Non-Pet Image Detected (OOD Guard Active)",
    oodWarningDesc:
      "This upload looks like a screenshot, chart, or non-pet image. Shelter Twin matching and fundraising cards are paused to protect donors from spam.",
    twinTitle: "Matched Historical Malaysian Shelter Twin",
    twinDisclaimer: "Anonymized historical PetFinder.my case • Simulated donation (no real charge)",
    hero2Badge: "Strict Nested GroupKFold Multimodal LightGBM (Zero External APIs • <1 ms in Browser)",
    hero2Title: "Rescuer Stay-Risk Estimator & PetFinder.my Drop-In Widget",
    hero2Desc:
      "Enter any new Malaysian rescue listing (English or Bahasa Melayu). Our calibrated browser model estimates >100-day stay risk and RM food/vet burden in <1 ms, powering a 1-line embeddable PetFinder.my micro-sponsor widget.",
    rolloverNote:
      "Auto-Rollover Policy (Prototype Spec): In pilot/production deployment, if a sponsored pet is adopted before funds are used, remaining balance rolls over to the next highest-urgency rescue.",
    ledgerTitle: "Session SHA-256 Donation Ledger (Prototype Demo — Server-Side DB in Pilot)",
    verifyLedger: "Verify SHA-256 Chain",
    ledgerVerified: "Chain Verified: All session blocks cryptographically intact (0 tampered blocks).",
    camTitle: "Visual Attention Map (CAM)",
    predictedPaw: "Photo Engagement Score",
    coachingTitle: "Photo Improvement Tips",
    attrTitle: "12-Attribute Photo Diagnostics (Trained Browser Vision Model)",
    footerText:
      "PawsForward MY • PetFinder.my - AI Fur Good • Zero Server-Side AI Inference Cost (100% browser ONNX + JS LightGBM) • Historical PetFinder.my cases & simulated payments • MIT / Apache 2.0.",
  },
  ms: {
    brand: "PawsForward MY",
    tagline: "Setiap Haiwan Boleh Membantu Kembar Perlindungan — Kos Pelayan AI RM 0",
    poolLabel: "Dana Simulasi",
    tab1: "1. Cari Kembar & Jurulatih Foto",
    tab2: "2. Risiko Menunggu & Widget PetFinder",
    tab3: "3. Simulator Agihan, Keselamatan & Kos",
    hero1Badge: "Percuma · Peribadi (Dalam Pelayar) · Tanpa Pendaftaran",
    hero1Title: "Haiwan kesayangan anda ada kembar yang perlukan bantuan.",
    hero1Desc:
      "Muat naik 1–4 foto haiwan anda. AI pelayar kami memadankannya dengan kes sejarah penyelamatan Malaysia yang berisiko menunggu >100 hari untuk dibantu mengikut keperluan makanan dan rawatan vet.",
    uploadBtn: "Cari Kembar Haiwan Saya",
    oodWarningTitle: "Gambar Bukan Haiwan Dikesan (Kawalan OOD Aktif)",
    oodWarningDesc:
      "Muat naik ini kelihatan seperti tangkapan skrin atau bukan haiwan peliharaan. Padanan kembar dan kad kutipan dana ditangguhkan untuk menapis spam.",
    twinTitle: "Padanan Kes Sejarah Kembar Perlindungan Malaysia",
    twinDisclaimer: "Kes sejarah PetFinder.my tanpa nama • Derma simulasi (tiada caj sebenar)",
    hero2Badge: "LightGBM Multimod Nested GroupKFold (Tanpa API Luar • <1 ms Dalam Pelayar)",
    hero2Title: "Anggaran Risiko Menunggu & Widget Terbenam PetFinder.my",
    hero2Desc:
      "Masukkan profil haiwan baharu (Bahasa Melayu atau Inggeris). Model pelayar kami mengira kebarangkalian menunggu >100 hari serta kos makanan/vet (RM) secara langsung.",
    rolloverNote:
      "Polisi Pindahan Automatik (Spesifikasi Prototaip): Dalam fasa perintis/produksi, baki dana haiwan yang telah diambil angkat akan dipindahkan kepada haiwan paling kritikal seterusnya.",
    ledgerTitle: "Lejar Derma Sesi SHA-256 (Prototaip — Pangkalan Data Pelayan di Fasa Perintis)",
    verifyLedger: "Sahkan Rantaian SHA-256",
    ledgerVerified: "Rantaian Disahkan: Semua blok sesi sah secara kriptografi (0 gangguan).",
    camTitle: "Peta Perhatian Visual (CAM)",
    predictedPaw: "Skor Tarikan Foto",
    coachingTitle: "Cadangan Penambahbaikan Foto",
    attrTitle: "Diagnostik 12 Ciri Komposisi Foto (Model Visi Pelayar)",
    footerText:
      "PawsForward MY • PetFinder.my - AI Fur Good • Kos Inferens AI Pelayan RM 0 (100% ONNX + LightGBM JS dalam pelayar) • Kes sejarah PetFinder.my & pembayaran simulasi • Sumber Terbuka MIT / Apache 2.0.",
  },
} as const;
