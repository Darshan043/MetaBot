import { keepPreviousData, useQuery, useQueryClient } from "@tanstack/react-query";
import { useMemo, useState } from "react";
import { api } from "../api";

type Value = string | number;
export interface Report {
  columns: string[]; rows: Record<string, Value>[]; notes: string[]; fetched_at: string | null;
}

const LEVELS = [["account", "Accounts"], ["campaign", "Campaigns"], ["adset", "Ad sets"], ["ad", "Ads"]];
const PERIODS = [[7, "Last 7 days"], [14, "Last 14 days"], [30, "Last 30 days"], [90, "Last 90 days"], [0, "All time"]] as const;
const BREAKDOWNS = [["none", "No breakdown"], ["day", "By day"], ["age_gender", "Age and gender"],
  ["placement", "Platform and placement"], ["device", "Device"], ["country", "Country"], ["region", "Region"]];

// Shown first, in this order; every other column follows.
const FIRST = ["ad_name", "adset_name", "campaign_name", "account_name", "date_start", "age", "gender",
  "publisher_platform", "platform_position", "impression_device", "country", "region", "effective_status",
  "currency", "spend", "impressions", "reach", "frequency", "clicks", "ctr", "cpc", "cpm"];

export const rank = (column: string) => {
  const index = FIRST.indexOf(column);
  if (index >= 0) return index;
  return FIRST.length + (column.includes(":") ? 2 : column.endsWith("_id") ? 3 : 1);
};

const words = (text: string) => text.replace(/[._]/g, " ").replace(/\b(cpc|cpm|cpp|ctr|roas|id)\b/g, (w) => w.toUpperCase());
export function title(column: string) {
  const [field, action] = column.split(":");
  const text = action ? `${words(field)} · ${words(action)}` : words(field);
  return text.charAt(0).toUpperCase() + text.slice(1);
}

const plain = new Intl.NumberFormat("en-IN", { maximumFractionDigits: 2 });
export const show = (column: string, value: Value | undefined) => {
  if (value === undefined || value === "") return "–";
  if (column === "preview_shareable_link" && String(value).startsWith("https://")) {
    return <a href={String(value)} target="_blank" rel="noreferrer">Preview</a>;
  }
  return typeof value === "number" && !column.endsWith("_id") ? plain.format(value) : String(value);
};

function download(columns: string[], rows: Report["rows"], name: string) {
  const cell = (value: Value | undefined) => {
    let text = String(value ?? "");
    // Stops a spreadsheet from running an ad name as a formula.
    if (typeof value === "string" && /^[=+\-@]/.test(text)) text = `'${text}`;
    return `"${text.replace(/"/g, '""')}"`;
  };
  const csv = [columns.map((c) => cell(title(c))), ...rows.map((r) => columns.map((c) => cell(r[c])))]
    .map((line) => line.join(",")).join("\r\n");
  const url = URL.createObjectURL(new Blob(["﻿" + csv], { type: "text/csv;charset=utf-8" }));
  const link = Object.assign(document.createElement("a"), { href: url, download: name });
  link.click();
  URL.revokeObjectURL(url);
}

/** One report from Meta, saved on the server and shared by every view that asks for the same thing. */
export function useReport(level: string, days: number, breakdown: string, accountId = "") {
  const query = new URLSearchParams({
    level, days: String(days), breakdown, ...(accountId && { account_id: accountId }),
  }).toString();
  const queryClient = useQueryClient();
  const result = useQuery({
    queryKey: ["meta-data", query],
    queryFn: () => api<Report>(`/meta/data?${query}`),
    placeholderData: keepPreviousData,
    staleTime: 5 * 60_000,
  });
  /** Ask Meta again instead of reading the saved report. */
  const refresh = () => queryClient.fetchQuery({
    queryKey: ["meta-data", query],
    queryFn: () => api<Report>(`/meta/data?${query}&refresh=true`),
    staleTime: 0,
  }).catch(() => result.refetch());
  return { ...result, refresh };
}

/** The full table. When a period is passed in, the page around it controls period and account. */
export default function MetaReport({ period, accountId }: { period?: number; accountId?: string }) {
  const [level, setLevel] = useState("ad");
  const [ownDays, setDays] = useState<number>(30);
  const days = period ?? ownDays;
  const [breakdown, setBreakdown] = useState("none");
  const [rowSearch, setRowSearch] = useState("");
  const [columnSearch, setColumnSearch] = useState("");
  const [sort, setSort] = useState<{ column: string; down: boolean }>({ column: "spend", down: true });

  const { data, error, isFetching, refresh } = useReport(level, days, breakdown, accountId);

  const columns = useMemo(() => {
    const wanted = columnSearch.trim().toLowerCase();
    return [...(data?.columns ?? [])].sort((a, b) => rank(a) - rank(b) || a.localeCompare(b))
      .filter((c) => !wanted || c.endsWith("_name") || title(c).toLowerCase().includes(wanted));
  }, [data, columnSearch]);

  const rows = useMemo(() => {
    const wanted = rowSearch.trim().toLowerCase();
    const found = (data?.rows ?? []).filter((r) => !wanted
      || Object.values(r).some((v) => String(v).toLowerCase().includes(wanted)));
    return found.sort((a, b) => {
      const x = a[sort.column] ?? "", y = b[sort.column] ?? "";
      const order = typeof x === "number" && typeof y === "number" ? x - y : String(x).localeCompare(String(y));
      return sort.down ? -order : order;
    });
  }, [data, rowSearch, sort]);

  return (
    <div className="meta-data">
      <div className="filters">
        <label>Level
          <select value={level} onChange={(e) => setLevel(e.target.value)}>
            {LEVELS.map(([value, text]) => <option key={value} value={value}>{text}</option>)}
          </select>
        </label>
        {period === undefined && (
          <label>Period
            <select value={days} onChange={(e) => setDays(Number(e.target.value))}>
              {PERIODS.map(([value, text]) => <option key={value} value={value}>{text}</option>)}
            </select>
          </label>
        )}
        <label>Breakdown
          <select value={breakdown} onChange={(e) => setBreakdown(e.target.value)}>
            {BREAKDOWNS.map(([value, text]) => <option key={value} value={value}>{text}</option>)}
          </select>
        </label>
        <label>Find rows<input value={rowSearch} onChange={(e) => setRowSearch(e.target.value)} placeholder="Name, status…" /></label>
        <label>Find columns<input value={columnSearch} onChange={(e) => setColumnSearch(e.target.value)} placeholder="lead, video, cost…" /></label>
        <div className="actions push">
          <button className="secondary" disabled={isFetching} onClick={() => refresh()}>Get fresh figures</button>
          <button disabled={!rows.length || isFetching}
            onClick={() => download(columns, rows, `meta-${level}-${breakdown}-${days || "all"}.csv`)}>
            Download CSV
          </button>
        </div>
      </div>

      {error && <p className="error" role="alert">{error.message}</p>}
      {isFetching && <p className="muted" role="status">Asking Meta… this can take up to a minute.</p>}
      {data?.notes.map((note) => <p key={note} className="warn small">{note}</p>)}

      {data && !error && (
        <section className="card" style={{ opacity: isFetching ? 0.5 : 1 }}>
          <p className="muted small">{rows.length} row(s) · {columns.length} column(s). Click a heading to sort.</p>
          {rows.length === 0 ? <p className="muted">Meta returned no data for this choice.</p> : (
            <div className="wide-table">
              <table>
                <thead>
                  <tr>
                    {columns.map((c) => (
                      <th key={c} aria-sort={sort.column !== c ? "none" : sort.down ? "descending" : "ascending"}>
                        <button className="link" onClick={() => setSort({ column: c, down: sort.column === c ? !sort.down : true })}>
                          {title(c)}{sort.column === c ? (sort.down ? " ↓" : " ↑") : ""}
                        </button>
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {rows.slice(0, 500).map((row, i) => (
                    <tr key={i}>
                      {columns.map((c) => (
                        <td key={c} className={typeof row[c] === "number" ? "number" : ""}>{show(c, row[c])}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          {rows.length > 500 && <p className="muted small">The first 500 rows are shown. The CSV has all of them.</p>}
        </section>
      )}
    </div>
  );
}
