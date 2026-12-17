import { keepPreviousData, useQuery, useQueryClient } from "@tanstack/react-query";
import { useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { api, type CreativeTextAd, type CreativeTextAsset, type CreativeTextReport, type CtaRanking, type DashboardData, type Group, type Ranking } from "../api";
import { Compare, Trend } from "../components/Charts";
import Folders from "../components/Folders";
import Gallery from "../components/Gallery";
import { Breakdown, Campaigns, Figures, Funnel } from "../components/MetaOverview";
import MetaReport from "../components/MetaReport";
import { money, num, pct, short, shortDay, when } from "../format";
import { Thumb } from "./Bot";

const iso = (date: Date) =>
  `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, "0")}-${String(date.getDate()).padStart(2, "0")}`;

/** Complete days only: the range ends yesterday. */
function lastDays(days: number) {
  const until = new Date();
  until.setDate(until.getDate() - 1);
  const since = new Date(until);
  since.setDate(since.getDate() - days + 1);
  return { since: iso(since), until: iso(until) };
}

/** The headline in words, built only from figures the server calculated. */
function summary({ totals, previous_totals: before, currency }: DashboardData, days: number) {
  if (!totals) return "There are no results for this period yet.";
  const spent = `In the last ${days} days you spent ${money(totals.spend, currency)}`;
  if (!totals.conversions || totals.cpl == null) return `${spent}, with no conversions recorded.`;
  const result = `${spent} for ${num(totals.conversions)} conversions, ${money(totals.cpl, currency)} each.`;
  if (!before?.cpl) return result;
  const change = ((totals.cpl - before.cpl) / before.cpl) * 100;
  if (Math.abs(change) < 0.5) return `${result} Cost per conversion is about the same as the ${days} days before.`;
  return `${result} That is ${Math.abs(change).toFixed(0)}% ${change < 0 ? "cheaper" : "more expensive"} per conversion than the ${days} days before.`;
}

const TABS: [string, string, boolean][] = [
  ["overview", "Overview", false], ["audience", "Audience", true], ["placements", "Placements and devices", true],
  ["funnel", "Funnel and video", true], ["creatives", "Creatives", false], ["data", "All data", true],
];

type Column = "spend" | "impressions" | "ctr" | "cpc" | "conversions" | "cpl" | "hook_rate";

export default function Dashboard() {
  const [days, setDays] = useState(30);
  const [account, setAccount] = useState("");
  const [currency, setCurrency] = useState("");
  const [sort, setSort] = useState<Column>("spend");
  const queryClient = useQueryClient();
  const [params, setParams] = useSearchParams();
  const range = useMemo(() => lastDays(days), [days]);
  const query = new URLSearchParams({
    ...range, ...(account && { account_id: account }), ...(currency && { currency }),
  }).toString();
  const textQuery = new URLSearchParams({
    ...range, ...(account && { account_id: account }),
  }).toString();
  const { data, error, isPlaceholderData } = useQuery({
    queryKey: ["dashboard", query],
    queryFn: () => api<DashboardData>(`/dashboard?${query}`),
    placeholderData: keepPreviousData,
  });
  const creativesTab = params.get("tab") === "creatives";
  const text = useQuery({
    queryKey: ["creatives-text", range.since, range.until, account],
    queryFn: () => api<CreativeTextReport>(`/creatives/text?${textQuery}`),
    enabled: creativesTab,
    placeholderData: keepPreviousData,
  });

  if (error) return <div className="page"><p className="error">{error.message}</p></div>;
  if (!data) return <div className="page"><p className="muted">Loading…</p></div>;

  const cur = data.currency;
  const asMoney = (v: number) => money(v, cur);
  const resolve = async (id: number, status: string) => {
    await api(`/recommendations/${id}/status`, { method: "POST", body: { status } });
    queryClient.invalidateQueries({ queryKey: ["dashboard"] });
  };
  const creatives = [...data.creatives].sort((a, b) => (b[sort] as number ?? -1) - (a[sort] as number ?? -1));
  const columns: [Column, string, (g: Group) => string][] = [
    ["spend", "Spend", (g) => money(g.spend, cur)],
    ["impressions", "Impressions", (g) => num(g.impressions)],
    ["ctr", "CTR", (g) => pct(g.ctr)],
    ["cpc", "CPC", (g) => money(g.cpc, cur)],
    ["conversions", "Conv.", (g) => num(g.conversions)],
    ["cpl", "Cost / conv.", (g) => money(g.cpl, cur)],
    ["hook_rate", "Hook rate", (g) => pct(g.hook_rate)],
  ];

  // An ad that ran several files has no single creative, so show the first of its files.
  const pictureOf = (g: Group & { ad_id?: string }) =>
    g.asset_id && g.has_file ? g.asset_id : data.posted.find((a) => a.ad_id === g.ad_id)?.files[0]?.asset_id;

  // Meta's own reports exist only for connected accounts, never for the invented sample.
  const live = data.accounts.length > 0 && !data.sample_data && !!cur;
  const tabs = TABS.filter(([, , needsMeta]) => live || !needsMeta);
  const tab = tabs.find(([key]) => key === params.get("tab"))?.[0] ?? "overview";
  const meta = { days, accountId: account, currency: cur ?? "" };
  const empty = (
    <div className="card empty">
      <h2>No performance data for this period</h2>
      <p className="muted">
        Connect Meta and sync, or load sample data to explore, on the <Link to="/config">Config page</Link>.
      </p>
    </div>
  );

  return (
    <div className="page" style={{ opacity: isPlaceholderData ? 0.6 : 1 }}>
      <header className="page-head">
        <h1>Performance</h1>
        <p className="lede">{summary(data, days)}</p>
      </header>

      <div className="filters">
        <label>Period
          <select value={days} onChange={(e) => setDays(Number(e.target.value))}>
            {[7, 14, 30, 90].map((d) => <option key={d} value={d}>Last {d} days</option>)}
          </select>
        </label>
        <label>Account
          <select value={account} onChange={(e) => { setAccount(e.target.value); setCurrency(""); }}>
            <option value="">All selected accounts</option>
            {data.accounts.map((a) => <option key={a.id} value={a.id}>{a.name}</option>)}
          </select>
        </label>
        {data.currencies.length > 1 && (
          <label>Currency
            <select value={cur ?? ""} onChange={(e) => setCurrency(e.target.value)}>
              {data.currencies.map((c) => <option key={c}>{c}</option>)}
            </select>
          </label>
        )}
        <span className="muted small push">
          {shortDay(data.since)} – {shortDay(data.until)} ·{" "}
          {data.last_sync ? `Last sync ${when(data.last_sync.finished_at)} (${data.last_sync.status})`
            : data.sample_data ? "Sample data" : "Never synced"}
        </span>
      </div>

      <div className="tabs" role="tablist" aria-label="Dashboard views">
        {tabs.map(([key, label]) => (
          <button key={key} role="tab" aria-selected={tab === key}
            onClick={() => setParams(key === "overview" ? {} : { tab: key }, { replace: true })}>{label}</button>
        ))}
      </div>

      {tab === "overview" && (!data.totals ? empty : (
        <>
          <div className="tiles ledger">
            <Tile label="Spend" value={money(data.totals.spend, cur)} now={data.totals.spend}
              before={data.previous_totals?.spend} good="neutral" />
            <Tile label="Impressions" value={short(data.totals.impressions)} now={data.totals.impressions}
              before={data.previous_totals?.impressions} />
            {data.reach != null && <Tile label="Reach" value={short(data.reach)} />}
            <Tile label="CTR" value={pct(data.totals.ctr)} now={data.totals.ctr} before={data.previous_totals?.ctr} />
            <Tile label="Conversions" value={num(data.totals.conversions)} now={data.totals.conversions}
              before={data.previous_totals?.conversions} />
            <Tile label="Cost per conversion" value={money(data.totals.cpl, cur)} now={data.totals.cpl}
              before={data.previous_totals?.cpl} good="down" />
            {data.totals.roas != null && <Tile label="ROAS" value={`${num(data.totals.roas)}×`}
              now={data.totals.roas} before={data.previous_totals?.roas} />}
          </div>

          <Gallery ads={data.posted} currency={cur} />

          <div className="grid two">
            <section className="card">
              <h2>Needs attention</h2>
              {data.fatigue.length === 0 && <p className="muted">No creative meets the fatigue rule.</p>}
              {data.fatigue.map((f) => (
                <div key={f.key} className="row-item">
                  <strong><span className="warn" aria-hidden>⚠</span> {f.label}</strong>
                  <span className="muted">
                    CTR down {f.ctr_drop_pct}% ({pct(f.ctr_baseline)} → {pct(f.ctr_recent)}), daily frequency{" "}
                    {num(f.frequency_baseline)} → {num(f.frequency_recent)}
                  </span>
                </div>
              ))}
            </section>
            <section className="card">
              <h2>Things to try</h2>
              {data.recommendations.length === 0 && (
                <p className="muted">None saved yet. In the <Link to="/">bot</Link>, type <code>save idea: …</code></p>
              )}
              {data.recommendations.map((r) => (
                <div key={r.id} className="row-item">
                  <strong><span className="tag">{r.category}</span> {r.title}</strong>
                  <span className="muted">{r.detail}</span>
                  <span>
                    <button className="link" onClick={() => resolve(r.id, "done")}>Done</button>{" "}
                    <button className="link" onClick={() => resolve(r.id, "dismissed")}>Dismiss</button>
                  </span>
                </div>
              ))}
            </section>
          </div>

          <div className="grid breakdowns">
            <Trend title="Spend per day" data={data.trend} metric="spend" format={asMoney} tick={short} />
            <Trend title="Conversions per day" data={data.trend} metric="conversions" format={num} tick={short} />
            <Trend title="Cost per conversion per day" data={data.trend} metric="cpl" format={asMoney} tick={short} />
            <Trend title="CTR per day" data={data.trend} metric="ctr" format={pct} tick={pct} />
          </div>

          {live && <Campaigns {...meta} />}
          {live && <Figures days={days} accountId={account} />}
        </>
      ))}

      {tab === "audience" && (
        <>
          <Breakdown {...meta} heading="Age and gender" name="age_gender" fields={["age", "gender"]} />
          <Breakdown {...meta} heading="Region" name="region" fields={["region"]} />
        </>
      )}

      {tab === "placements" && (
        <>
          <Breakdown {...meta} heading="Placement" name="placement" fields={["publisher_platform", "platform_position"]} />
          <Breakdown {...meta} heading="Device" name="device" fields={["impression_device"]} />
        </>
      )}

      {tab === "funnel" && <Funnel {...meta} />}

      {tab === "data" && (
        <section className="card">
          <h2>Every figure Meta reports</h2>
          <MetaReport period={days} accountId={account} />
        </section>
      )}

      {tab === "creatives" && (
        <>
          {!data.totals ? empty : (
            <>
          <div className="grid two">
            <Compare title="CTR by format" data={data.by_format} metric="ctr" format={pct} />
            <Compare title="Cost per conversion by format" data={data.by_format} metric="cpl" format={asMoney} />
            {data.by_platform.length > 1 && (
              <>
                <Compare title="CTR by platform" data={data.by_platform} metric="ctr" format={pct} />
                <Compare title="Cost per conversion by platform" data={data.by_platform} metric="cpl"
                  format={asMoney} />
              </>
            )}
          </div>

          <div className="grid two">
            <Rank title="Click-through rate" ranking={data.ranked_ctr} value={(g) => pct(g.ctr)} />
            <Rank title="Cost per conversion" ranking={data.ranked_cpl} value={(g) => money(g.cpl, cur)} />
          </div>

          <section className="card">
            <h2>Creative performance</h2>
            <p className="muted small">
              Files available for {data.creative_coverage.with_file} of {data.creative_coverage.ads} ads. Click a
              column to sort, highest first.
            </p>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Creative</th>
                    <th>Format</th>
                    {columns.map(([key, title]) => (
                      <th key={key} className="number" aria-sort={sort === key ? "descending" : "none"}>
                        <button className="link" onClick={() => setSort(key)}>{title}{sort === key ? " ↓" : ""}</button>
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {creatives.map((g) => (
                    <tr key={g.key}>
                      <td>
                        <div className="creative-cell">
                          {pictureOf(g) ? <Thumb id={pictureOf(g)!} /> : <span className="thumb none" />}
                          <span>{g.label}</span>
                        </div>
                      </td>
                      <td>{g.format ?? "–"}</td>
                      {columns.map(([key, , render]) => <td key={key} className="number">{render(g)}</td>)}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          {text.isLoading && <p className="muted">Loading creative text…</p>}
          {text.error && <p className="error" role="alert">{text.error.message}</p>}
          {text.data && cur && (
            <>
              <CtaComparison report={text.data} currency={cur} />
              <CreativeText report={text.data} currency={cur} />
            </>
          )}
            </>
          )}

      <section className="card">
        <h2>Creative folders</h2>
        <Folders folders={data.folders} />
        {data.unmatched_ads.length > 0 && data.folders.length > 0 && (
          <details>
            <summary className="muted">{data.unmatched_ads.length} ad(s) without a creative folder</summary>
            <ul className="small">
              {data.unmatched_ads.map((ad) => (
                <li key={ad.id}>{ad.name} <span className="muted">· ID {ad.id}</span></li>
              ))}
            </ul>
          </details>
        )}
      </section>
        </>
      )}
    </div>
  );
}

function Tile({ label, value, now, before, good = "up" }: {
  label: string; value: string; now?: number | null; before?: number | null; good?: "up" | "down" | "neutral";
}) {
  const change = now != null && before ? ((now - before) / before) * 100 : null;
  const tone = change === null || good === "neutral" || Math.abs(change) < 0.05 ? ""
    : (change > 0) === (good === "up") ? "better" : "worse";
  return (
    <div className="card tile">
      <span className="muted">{label}</span>
      <strong>{value}</strong>
      <span className={`delta ${tone}`}>
        {change === null ? " " : `${change > 0 ? "▲" : change < 0 ? "▼" : ""} ${Math.abs(change).toFixed(1)}% vs previous${tone ? ` · ${tone}` : ""}`}
      </span>
    </div>
  );
}

const MISSING_LABELS: Record<string, string> = {
  headline: "headline", primary_text: "primary text", cta: "call to action",
};

function shownRate(comparable: boolean, value: number | null, format: (v: number) => string) {
  return comparable && value != null ? format(value) : "—";
}

function CtaComparison({ report, currency }: { report: CreativeTextReport; currency: string }) {
  const groups = report.cta.groups.filter((group) => group.currency === currency);
  const ctrRank = report.cta.ranked_ctr.rankings.find((entry) => entry.currency === currency);
  const cplRank = report.cta.ranked_cpl.rankings.find((entry) => entry.currency === currency);
  const asMoney = (value: number) => money(value, currency);
  return (
    <section className="card">
      <h2>Call to action</h2>
      <p className="muted small">
        {currency} only. A rate is shown as — when the group does not meet the minimum for that rate.
        Ads with several creatives stay under “Multiple assets”.
      </p>
      {groups.length === 0 ? <p className="muted">No call-to-action comparison for this period.</p> : (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>CTA</th><th className="number">Ads</th><th className="number">Spend</th>
                <th className="number">Impressions</th><th className="number">Clicks</th>
                <th className="number">CTR</th><th className="number">Conversions</th>
                <th className="number">Cost per conversion</th>
              </tr>
            </thead>
            <tbody>
              {groups.map((group) => (
                <tr key={`${group.currency}-${group.cta}`}>
                  <td>{group.cta}</td>
                  <td className="number">{num(group.ad_count)}</td>
                  <td className="number">{money(group.spend, currency)}</td>
                  <td className="number">{num(group.impressions)}</td>
                  <td className="number">{num(group.clicks)}</td>
                  <td className="number">{shownRate(group.comparable.ctr, group.ctr, pct)}</td>
                  <td className="number">{num(group.conversions)}</td>
                  <td className="number">{shownRate(group.comparable.cpl, group.cpl, asMoney)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <div className="grid two tight">
        <CtaRank title="CTR, highest first" ranking={report.cta.ranked_ctr} entry={ctrRank}
          value={(group) => pct(group.ctr)} />
        <CtaRank title="Cost per conversion, lowest first" ranking={report.cta.ranked_cpl} entry={cplRank}
          value={(group) => money(group.cpl, currency)} />
      </div>
    </section>
  );
}

function CtaRank({ title, ranking, entry, value }: {
  title: string;
  ranking: CtaRanking;
  entry: CtaRanking["rankings"][number] | undefined;
  value: (group: CtaRanking["rankings"][number]["top"][number]) => string;
}) {
  const items = entry?.top ?? [];
  return (
    <div>
      <h3>{title}</h3>
      {items.length === 0 ? <p className="muted small">No group in this currency has enough data.</p> : (
        <ol className="rank">
          {items.map((group) => <li key={group.key}><span>{group.label}</span><strong>{value(group)}</strong></li>)}
        </ol>
      )}
      {entry && entry.bottom.length > 0 && (
        <>
          <h3>Other end</h3>
          <ol className="rank">
            {entry.bottom.map((group) => <li key={group.key}><span>{group.label}</span><strong>{value(group)}</strong></li>)}
          </ol>
        </>
      )}
      <p className="muted small">
        Needs {num(ranking.minimums.impressions)} impressions
        {ranking.minimums.conversions != null ? ` and ${num(ranking.minimums.conversions)} conversions` : ""}.
      </p>
    </div>
  );
}

function textLine(label: string, field: CreativeTextAsset["headline"]) {
  if (!field.present) return `${label}: missing`;
  return `${label}: ${num(field.characters)} characters · ${field.question ? "question" : "no question"}`;
}

function AssetText({ asset }: { asset: CreativeTextAsset }) {
  const missing = asset.missing.map((name) => MISSING_LABELS[name] ?? name);
  return (
    <div>
      <div>{textLine("Headline", asset.headline)}</div>
      <div>{textLine("Primary text", asset.primary_text)}</div>
      <div>Call to action: {asset.cta.present && asset.cta.type ? asset.cta.type : "missing"}</div>
      {missing.length > 0 && <div className="muted">Missing: {missing.join(", ")}</div>}
    </div>
  );
}

function performanceLine(ad: CreativeTextAd) {
  const figures = ad.performance;
  return `${money(figures.spend, ad.currency)} spent · ${num(figures.impressions)} impressions · ${num(figures.clicks)} clicks · CTR ${pct(figures.ctr)} · ${num(figures.conversions)} conversions · ${money(figures.cpl, ad.currency)} each`;
}

function CreativeText({ report, currency }: { report: CreativeTextReport; currency: string }) {
  const ads = report.ads.filter((ad) => ad.currency === currency);
  const single = ads.filter((ad) => ad.attribution === "asset");
  const several = ads.filter((ad) => ad.attribution === "ad");
  return (
    <section className="card">
      <h2>Creative text</h2>
      <p className="muted small">
        {currency}. One creative uses the ad’s results. Several creatives list each file’s text under the ad’s results, once.
      </p>
      {ads.length === 0 && <p className="muted">No creative text for this period.</p>}
      {single.length > 0 && <h3>One creative</h3>}
      {single.map((ad) => (
        <div key={ad.ad_id} className="row-item">
          <strong>{ad.ad_name}</strong>
          <span className="muted small">Ad results · {performanceLine(ad)}</span>
          {ad.assets[0] && <AssetText asset={ad.assets[0]} />}
        </div>
      ))}
      {several.length > 0 && <h3>Several creatives</h3>}
      {several.map((ad) => (
        <div key={ad.ad_id} className="row-item">
          <strong>{ad.ad_name}</strong>
          <span className="muted small">Ad results, for the whole ad · {performanceLine(ad)}</span>
          {ad.assets.map((asset, index) => (
            <div key={asset.asset_id}>
              <span className="muted small">{asset.kind} {index + 1}</span>
              <AssetText asset={asset} />
            </div>
          ))}
        </div>
      ))}
    </section>
  );
}

function Rank({ title, ranking, value }: { title: string; ranking: Ranking; value: (g: Group) => string }) {
  const entry = ranking.rankings[0];
  const list = (heading: string, items: Group[]) => (
    <div>
      <h3>{heading}</h3>
      {items.length === 0 && <p className="muted small">Not enough creatives.</p>}
      <ol className="rank">
        {items.map((g) => <li key={g.key}><span>{g.label}</span><strong>{value(g)}</strong></li>)}
      </ol>
    </div>
  );
  return (
    <section className="card">
      <h2>{title}: best and worst</h2>
      {!entry ? <p className="muted">No creative has enough data yet.</p> : (
        <div className="grid two tight">{list("Top", entry.top)}{list("Underperforming", entry.bottom)}</div>
      )}
      <p className="muted small">
        Needs {num(ranking.minimums.impressions)} impressions
        {ranking.minimums.conversions ? ` and ${ranking.minimums.conversions} conversions` : ""}.
        {ranking.excluded_low_data > 0 && ` ${ranking.excluded_low_data} left out.`}
      </p>
    </section>
  );
}
