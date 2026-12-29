// Browser-native Web Crypto SHA-256 tamper-evident fundraising ledger (zero blockchain gas cost)

export interface LedgerEntry {
  index: number;
  timestamp: string;
  donorAction: string;
  targetPet: string;
  amountRm: number;
  netToAnimalRm: number;
  rolloverEnabled: boolean;
  prevHash: string;
  hash: string;
}

async function sha256Hex(message: string): Promise<string> {
  const msgUint8 = new TextEncoder().encode(message);
  const hashBuffer = await crypto.subtle.digest("SHA-256", msgUint8);
  const hashArray = Array.from(new Uint8Array(hashBuffer));
  return hashArray.map((b) => b.toString(16).padStart(2, "0")).join("");
}

export async function createLedgerEntry(
  prev: LedgerEntry | null,
  donorAction: string,
  targetPet: string,
  amountRm: number,
  feeRate = 0.015
): Promise<LedgerEntry> {
  const index = prev ? prev.index + 1 : 1;
  const timestamp = new Date().toISOString();
  const prevHash = prev ? prev.hash : "00000000000000000000000000000000";
  const netToAnimalRm = Math.round(amountRm * (1 - feeRate) * 100) / 100;
  const payload = `${index}|${timestamp}|${donorAction}|${targetPet}|${amountRm}|${netToAnimalRm}|${prevHash}`;
  const hash = await sha256Hex(payload);
  return {
    index,
    timestamp,
    donorAction,
    targetPet,
    amountRm,
    netToAnimalRm,
    rolloverEnabled: true,
    prevHash,
    hash,
  };
}

export async function verifyLedgerChain(entries: LedgerEntry[]): Promise<boolean> {
  for (let i = 0; i < entries.length; i++) {
    const e = entries[i];
    const expectedPrev = i === 0 ? "00000000000000000000000000000000" : entries[i - 1].hash;
    if (e.prevHash !== expectedPrev) return false;
    const payload = `${e.index}|${e.timestamp}|${e.donorAction}|${e.targetPet}|${e.amountRm}|${e.netToAnimalRm}|${e.prevHash}`;
    const expectedHash = await sha256Hex(payload);
    if (e.hash !== expectedHash) return false;
  }
  return true;
}
