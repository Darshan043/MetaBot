export class ApiError extends Error {
  constructor(message: string, public status: number) {
    super(message);
  }
}

export const AUTH_EVENT = "metabot:unauthorised";

export async function api<T>(path: string, options: { method?: string; body?: unknown } = {}): Promise<T> {
  const { method = "GET", body } = options;
  const isForm = body instanceof FormData;
  const response = await fetch(`/api${path}`, {
    method,
    headers: body && !isForm ? { "Content-Type": "application/json" } : undefined,
    body: isForm ? body : body ? JSON.stringify(body) : undefined,
  });
  if (!response.ok) {
    if (response.status === 401 && path !== "/auth/login") window.dispatchEvent(new Event(AUTH_EVENT));
    const payload = await response.json().catch(() => null);
    const detail = typeof payload?.detail === "string" ? payload.detail
      : Array.isArray(payload?.detail) ? "Some values are not valid." : `Request failed (${response.status}).`;
    throw new ApiError(detail, response.status);
  }
  return response.json() as Promise<T>;
}

export const assetUrl = (id: number) => `/api/assets/${id}/file`;

export interface CreativeFolder {
  code: string;
  name: string;
  status: "empty" | "copying" | "ready" | "error" | "missing";
  error: string;
  ads: number;
  files: { asset_id: number; kind: string; analysis: string; detail: string; progress_at?: string }[];
}

export interface FolderUpload {
  added: { name: string; kind: string; asset_id: number | null }[];
  duplicates: { name: string; kind: string }[];
  rejected: { name: string; error: string }[];
}

export interface AssetAnalysis {
  asset_id: number;
  kind: string;
  ref_code: string | null;
  status: string;
  detail: string;
  model: string | null;
  data: Record<string, unknown> | null;
}

export interface Chat {
  id: number;
  title: string;
  kind: "chat" | "report";
  status: "idle" | "running" | "error";
  unread: boolean;
  updated_at: string;
}

export interface CreativeCard {
  asset_id: number;
  label: string;
  format: string;
}

export interface ChatMessage {
  id: number;
  role: "user" | "assistant" | "tool" | "notice";
  content: string;
  data: { creatives?: CreativeCard[]; is_error?: boolean } | null;
}

export interface ChatDetail extends Chat {
  messages: ChatMessage[];
}

export interface Alert {
  id: number;
  title: string;
  detail: string;
  read: boolean;
  is_sample: boolean;
}

export interface Overview {
  chats: Chat[];
  alerts: Alert[];
  unread: number;
  sample_data: boolean;
}

export interface Group {
  key: string;
  label: string;
  currency: string;
  asset_id?: number;
  format?: string;
  has_file?: boolean;
  ad_count: number;
  spend: number;
  impressions: number;
  clicks: number;
  conversions: number;
  revenue: number;
  ctr: number | null;
  cpc: number | null;
  cpm: number | null;
  cvr: number | null;
  cpl: number | null;
  roas: number | null;
  hook_rate: number | null;
  hold_rate: number | null;
}

export interface Ranking {
  rankings: { currency: string; top: Group[]; bottom: Group[] }[];
  excluded_low_data: number;
  minimums: { impressions: number; conversions: number | null };
}

export interface SyncRun {
  id: number;
  kind: string;
  status: "running" | "success" | "partial" | "failed";
  message: string;
  since: string;
  until: string;
  started_at: string;
  finished_at: string | null;
}

export interface PostedFile {
  asset_id: number;
  kind: string;
  /** Meta gave a still picture of a video, not the video itself. */
  thumbnail_only: boolean;
}

export interface PostedAd extends Group {
  ad_id: string;
  headline: string;
  body: string;
  files: PostedFile[];
}

export interface CreativeTextPerformance {
  spend: number;
  impressions: number;
  clicks: number;
  ctr: number | null;
  conversions: number;
  cpl: number | null;
}

export interface CreativeTextAsset {
  asset_id: number;
  kind: string;
  has_file: boolean;
  preview_only: boolean;
  headline: { present: boolean; characters: number; question: boolean };
  primary_text: { present: boolean; characters: number; question: boolean };
  cta: { present: boolean; type: string | null };
  missing: string[];
}

export interface CreativeTextAd {
  ad_id: string;
  ad_name: string;
  currency: string;
  attribution: "asset" | "ad";
  performance: CreativeTextPerformance;
  assets: CreativeTextAsset[];
}

export interface CtaComparisonGroup {
  currency: string;
  cta: string;
  ad_count: number;
  spend: number;
  impressions: number;
  clicks: number;
  ctr: number | null;
  conversions: number;
  cpl: number | null;
  comparable: { ctr: boolean; cpl: boolean };
}

/** One row inside insights.rank(). `top` is the best direction for that metric. */
export interface CtaRankedGroup {
  key: string;
  label: string;
  currency: string;
  ctr: number | null;
  cpl: number | null;
}

export interface CtaRanking {
  metric: string;
  rankings: { currency: string; top: CtaRankedGroup[]; bottom: CtaRankedGroup[] }[];
  eligible: number;
  excluded_low_data: number;
  minimums: { impressions: number; conversions: number | null };
}

export interface CreativeTextReport {
  since: string;
  until: string;
  ads: CreativeTextAd[];
  cta: {
    groups: CtaComparisonGroup[];
    ranked_ctr: CtaRanking;
    ranked_cpl: CtaRanking;
  };
}

export interface DashboardData {
  since: string;
  until: string;
  accounts: { id: string; name: string; currency: string }[];
  currencies: string[];
  currency: string | null;
  sample_data: boolean;
  totals: Group | null;
  previous_totals: Group | null;
  reach: number | null;
  trend: Group[];
  creatives: Group[];
  posted: PostedAd[];
  by_format: Group[];
  by_platform: Group[];
  ranked_ctr: Ranking;
  ranked_cpl: Ranking;
  fatigue: {
    key: string; label: string; ctr_drop_pct: number; ctr_recent: number; ctr_baseline: number;
    frequency_recent: number; frequency_baseline: number;
  }[];
  recommendations: { id: number; title: string; detail: string; category: string }[];
  creative_coverage: { ads: number; with_file: number };
  folders: CreativeFolder[];
  unmatched_ads: { id: string; name: string; status: string }[];
  last_sync: SyncRun | null;
}

export interface Settings {
  meta_app_id: string;
  meta_app_secret: string;
  meta_access_token: string;
  conversion_action_types: string[];
  revenue_action_types: string[];
  min_impressions: number;
  min_conversions: number;
  fatigue_ctr_drop_pct: number;
  backfill_days: number;
  sync_enabled: boolean;
  sync_hour: number;
  report_hour: number;
  report_daily: boolean;
  report_weekly: boolean;
  report_monthly: boolean;
  auto_report: boolean;
  whisper_model: string;
  ref_prefix: string;
  groq_model: string;
  groq_configured: boolean;
  twelvelabs_configured: boolean;
}

export interface ConfigState {
  settings: Settings;
  accounts: { id: string; name: string; currency: string; selected: boolean; is_sample: boolean }[];
  creatives_dir: string;
  folders: CreativeFolder[];
  sample_data: boolean;
  sync_runs: SyncRun[];
}

export interface MetaTest {
  ok: boolean;
  error?: string;
  user?: string | null;
  warnings?: string[];
  accounts?: { id: string; name: string }[];
}
