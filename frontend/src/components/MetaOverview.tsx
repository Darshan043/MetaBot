import { money, num, pct, when } from "../format";
import { Compare, Steps } from "./Charts";
import { rank, show, title, useReport, type Report } from "./MetaReport";

type Row = Report["rows"][number];
type Props = { days: number; accountId: string; currency: string };
const SKIP = /(_id|_name)$|^(currency|date_start|date_stop)$/;
/** Fewer leads than this and a cost per lead is mostly luck, so it is not charted. */
const MIN_LEADS = 5;

const value = (row: Row, column: string) => Number(row[column] ?? 0);

/** Where the figures came from, with a way to ask Meta again. */
function Source({ report }: { report: ReturnType<typeof useReport> }) {
  const { data, error, isLoading, isFetching, refresh } = report;
  return (
    <>
      <div className="source">
        <span className="muted small" role="status">
          {isLoading ? "Asking Meta…" : data?.fetched_at ? `From Meta, saved ${when(data.fetched_at)}` : ""}
        </span>
        <button className="link" disabled={isFetching} onClick={() => refresh()}>
          {isFetching ? "Fetching…" : "Get fresh figures"}
        </button>
      </div>
      {error && <p className="error">{error.message}</p>}
      {data?.notes.map((note) => <p key={note} className="warn small">{note}</p>)}
    </>
  );
}

/** Every figure Meta reports for the period, one column per account: reach cannot be added across them. */
export function Figures({ days, accountId }: Omit<Props, "currency">) {
  const report = useReport("account", days, "none", accountId);
  const { data } = report;
  const columns = [...(data?.columns ?? [])].filter((c) => !SKIP.test(c))
    .sort((a, b) => rank(a) - rank(b) || a.localeCompare(b));
  return (
    <section className="card">
      <h2>All figures from Meta, account by account</h2>
      <Source report={report} />
      {data && data.rows.length === 0 && <p className="muted">Meta returned no data for this period.</p>}
      {!!data?.rows.length && (
        <div className="wide-table">
          <table>
            <thead>
              <tr>
                <th>Measure</th>
                {data.rows.map((r, i) => <th key={i} className="number">{r.account_name} ({r.currency})</th>)}
              </tr>
            </thead>
            <tbody>
              {columns.map((c) => (
                <tr key={c}>
                  <td>{title(c)}</td>
                  {data.rows.map((r, i) => <td key={i} className="number">{show(c, r[c])}</td>)}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

/** Adds up only measures that can be added: spend, impressions, clicks and leads. */
function group(rows: Row[], fields: string[]) {
  const reported = rows.some((r) => r["actions:lead"] !== undefined);
  const groups = new Map<string, { label: string; spend: number; impressions: number; clicks: number; leads: number }>();
  for (const row of rows) {
    const label = fields.map((f) => String(row[f] ?? "unknown").replace(/_/g, " ")).join(" · ");
    const item = groups.get(label) ?? { label, spend: 0, impressions: 0, clicks: 0, leads: 0 };
    item.spend += value(row, "spend");
    item.impressions += value(row, "impressions");
    item.clicks += value(row, "clicks");
    item.leads += value(row, "actions:lead");
    groups.set(label, item);
  }
  const items = [...groups.values()].sort((a, b) => b.spend - a.spend).map((i) => ({
    ...i,
    ctr: i.impressions ? (i.clicks / i.impressions) * 100 : null,
    // Meta leaves leads out of some breakdowns. That is unknown, not zero.
    cpl: reported && i.leads ? i.spend / i.leads : null,
  }));
  return { items, reported };
}

type Items = ReturnType<typeof group>["items"];

function Charts({ items, reported, currency, what }: { items: Items; reported: boolean; currency: string; what: string }) {
  const asMoney = (v: number) => money(v, currency);
  const spent = items.filter((i) => i.spend > 0);
  const cheapest = items.filter((i) => i.cpl != null && i.leads >= MIN_LEADS)
    .sort((a, b) => (a.cpl as number) - (b.cpl as number));
  return (
    <div className="grid two">
      <Compare title={`Spend by ${what}`} data={spent} metric="spend" format={asMoney} />
      {reported ? (
        <Compare title={`Cost per lead by ${what}, cheapest first`} data={cheapest} metric="cpl" format={asMoney}
          empty={`No ${what} has ${MIN_LEADS} or more leads in this period.`} />
      ) : (
        <Compare title={`Click-through rate by ${what} (Meta reports no leads here)`}
          data={[...items].filter((i) => i.impressions >= 1000).sort((a, b) => (b.ctr ?? 0) - (a.ctr ?? 0))}
          metric="ctr" format={pct} />
      )}
    </div>
  );
}

export function Breakdown({ days, accountId, currency, heading, name, fields }: Props & {
  heading: string; name: string; fields: string[];
}) {
  const report = useReport("account", days, name, accountId);
  const { data } = report;
  const { items, reported } = group(data?.rows.filter((r) => r.currency === currency) ?? [], fields);
  const top = Math.max(1, ...items.map((i) => i.spend));
  return (
    <section className="block">
      <h2>{heading}</h2>
      <Source report={report} />
      {data && items.length === 0 && <p className="muted">No data for this period.</p>}
      {items.length > 0 && (
        <>
          <Charts items={items} reported={reported} currency={currency} what={heading.toLowerCase()} />
          <div className="table-wrap breakdown card">
            <table>
              <thead>
                <tr>
                  <th>{heading}</th><th className="number">Spend</th><th className="number">Impressions</th>
                  <th className="number">CTR</th><th className="number">Leads</th><th className="number">Cost / lead</th>
                </tr>
              </thead>
              <tbody>
                {items.map((i) => (
                  <tr key={i.label}>
                    <td>{i.label}<span className="share" style={{ width: `${(i.spend / top) * 100}%` }} aria-hidden /></td>
                    <td className="number">{money(i.spend, currency)}</td>
                    <td className="number">{num(i.impressions)}</td>
                    <td className="number">{pct(i.ctr)}</td>
                    <td className="number">{num(reported ? i.leads : null)}</td>
                    <td className="number">{money(i.cpl, currency)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </section>
  );
}

export function Campaigns({ days, accountId, currency }: Props) {
  const report = useReport("campaign", days, "none", accountId);
  const { items, reported } = group(report.data?.rows.filter((r) => r.currency === currency) ?? [], ["campaign_name"]);
  // Campaign names keep their underscores out of the way but stay otherwise as written.
  return (
    <section className="block">
      <h2>Campaigns side by side</h2>
      <Source report={report} />
      {report.data && items.length === 0 && <p className="muted">No campaign delivered in this period.</p>}
      {items.length > 0 && <Charts items={items} reported={reported} currency={currency} what="campaign" />}
    </section>
  );
}

const FUNNEL: [string, string][] = [["Impressions", "impressions"], ["Clicks", "clicks"],
  ["Link clicks", "inline_link_clicks"], ["Landing page views", "actions:landing_page_view"], ["Leads", "actions:lead"]];
const RETENTION: [string, string][] = [["Video plays", "video_play_actions"], ["Watched 25%", "video_p25_watched_actions"],
  ["Watched 50%", "video_p50_watched_actions"], ["Watched 75%", "video_p75_watched_actions"],
  ["Watched 95%", "video_p95_watched_actions"], ["Watched 100%", "video_p100_watched_actions"]];

// Instant-form leads never visit a landing page, so both are measured against link clicks.
const OF: Record<string, string> = { "Landing page views": "Link clicks", Leads: "Link clicks" };
const found = (row: Row, steps: [string, string][]) =>
  steps.filter(([, key]) => row[key] !== undefined)
    .map(([label, key]) => ({ label, count: value(row, key), of: OF[label] }));

export function Funnel({ days, accountId, currency }: Props) {
  const report = useReport("account", days, "none", accountId);
  const rows = report.data?.rows.filter((r) => r.currency === currency) ?? [];
  return (
    <section className="block">
      <h2>From impression to lead, and how far videos are watched</h2>
      <Source report={report} />
      {report.data && rows.length === 0 && <p className="muted">No data for this period.</p>}
      {rows.map((row, i) => (
        <div key={i} className="grid two">
          <Steps title={`${row.account_name}: funnel`} steps={found(row, FUNNEL)} compare="previous"
            note="Each share is of the step before; landing page views and leads are shares of link clicks." />
          <Steps title={`${row.account_name}: video watching`} steps={found(row, RETENTION)} compare="first"
            note="Bars show the share of all video plays." />
        </div>
      ))}
    </section>
  );
}
