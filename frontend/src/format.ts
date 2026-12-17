const compact = new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 });
const plain = new Intl.NumberFormat("en", { maximumFractionDigits: 2 });

export const num = (value: number | null | undefined) => (value == null ? "–" : plain.format(value));
export const short = (value: number | null | undefined) => (value == null ? "–" : compact.format(value));
export const pct = (value: number | null | undefined) => (value == null ? "–" : `${plain.format(value)}%`);

export function money(value: number | null | undefined, currency: string | null) {
  if (value == null || !currency) return "–";
  return new Intl.NumberFormat("en", {
    style: "currency",
    currency,
    maximumFractionDigits: Math.abs(value) >= 1000 ? 0 : 2,
  }).format(value);
}

export const shortDay = (iso: string) =>
  new Date(`${iso}T00:00:00`).toLocaleDateString("en", { day: "numeric", month: "short" });

export const when = (iso: string | null) =>
  iso ? new Date(iso).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" }) : "–";
