import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useState, type FormEvent, type ReactNode } from "react";
import { api, type ConfigState, type FolderUpload, type MetaTest, type Settings } from "../api";
import Folders from "../components/Folders";
import { when } from "../format";

type Notice = { tone: "ok" | "error"; text: string } | null;

export default function Config() {
  const queryClient = useQueryClient();
  const query = useQuery({
    queryKey: ["config"],
    queryFn: () => api<ConfigState>("/config"),
    refetchInterval: (q) => {
      const data = q.state.data;
      const reading = data?.folders.some((f) => f.status === "copying"
        || f.files.some((x) => x.analysis === "pending" || x.analysis === "waiting"
          || x.analysis === "hybrid" || x.analysis === "analysing" || x.analysis === "retry"));
      return data?.sync_runs[0]?.status === "running" || reading ? 4000 : false;
    },
  });

  if (query.error) return <div className="page"><p className="error">{query.error.message}</p></div>;
  if (!query.data) return <div className="page"><p className="muted">Loading…</p></div>;
  const state = query.data;

  const apply = (next?: ConfigState) => {
    if (next) queryClient.setQueryData(["config"], next);
    else queryClient.invalidateQueries({ queryKey: ["config"] });
    for (const key of ["overview", "dashboard"]) queryClient.invalidateQueries({ queryKey: [key] });
  };

  return (
    <div className="page settings">
      <header className="page-head">
        <h1>Settings</h1>
        <p className="lede">Connect your ad account and decide when data is pulled and reports are written.</p>
      </header>
      <Index state={state} />
      <div className="sections">
        <Creatives state={state} apply={apply} />
        <Meta state={state} apply={apply} />
        <Speech state={state} apply={apply} />
        <Sync state={state} apply={apply} />
        <Analysis state={state} apply={apply} />
        <Upload />
        <Sample state={state} apply={apply} />
        <Section title="LinkedIn Ads">
          <p className="muted">
            Not built yet. Apply for LinkedIn's Advertising API now so the connector is not blocked later.
          </p>
        </Section>
      </div>
    </div>
  );
}

const slug = (title: string) => title.toLowerCase().replace(/[^a-z0-9]+/g, "-");

/** Jump links, each with a short note on where that part of the setup stands. */
function Index({ state }: { state: ConfigState }) {
  const accounts = state.accounts.filter((a) => !a.is_sample);
  const last = state.sync_runs[0];
  const entries: [string, string, boolean?][] = [
    ["Creative folders", `${state.folders.length} folder(s)`],
    ["Meta Ads connection", accounts.length ? `${accounts.length} account(s)` : "Not connected", !accounts.length],
    ["Speech in videos", state.settings.whisper_model],
    ["Data sync and reports", last ? `Last sync: ${last.status}` : "Never synced", last?.status === "failed"],
    ["Conversions and thresholds", ""],
    ["Attach one file to one ad", ""],
    ["Sample data", state.sample_data ? "Loaded" : ""],
  ];
  return (
    <nav className="index" aria-label="Settings sections">
      {entries.map(([title, note, attention]) => (
        <a key={title} href={`#${slug(title)}`}>
          {title}
          {note && <span className={attention ? "warn" : "muted"}>{note}</span>}
        </a>
      ))}
    </nav>
  );
}

type Props = { state: ConfigState; apply: (next?: ConfigState) => void };

/** Runs an action, showing its result or error beside the section. */
function useAction() {
  const [notice, setNotice] = useState<Notice>(null);
  const [busy, setBusy] = useState(false);
  const run = async (action: () => Promise<string | void>) => {
    setBusy(true);
    setNotice(null);
    try {
      const text = await action();
      if (text) setNotice({ tone: "ok", text });
    } catch (reason) {
      setNotice({ tone: "error", text: (reason as Error).message });
    } finally {
      setBusy(false);
    }
  };
  const view = notice && <p className={notice.tone === "ok" ? "success" : "error"} role="status">{notice.text}</p>;
  return { run, busy, view, setNotice };
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="card" id={slug(title)}>
      <h2>{title}</h2>
      {children}
    </section>
  );
}

function Meta({ state, apply }: Props) {
  const [appId, setAppId] = useState(state.settings.meta_app_id);
  const [secret, setSecret] = useState("");
  const [token, setToken] = useState("");
  const { run, busy, view, setNotice } = useAction();

  const save = (event: FormEvent) => {
    event.preventDefault();
    run(async () => {
      apply(await api<ConfigState>("/config", {
        method: "PUT", body: { meta_app_id: appId, meta_app_secret: secret, meta_access_token: token },
      }));
      setSecret("");
      setToken("");
      return "Saved.";
    });
  };

  const test = () => run(async () => {
    const result = await api<MetaTest>("/config/meta/test", {
      method: "POST", body: { meta_access_token: token, meta_app_secret: secret },
    });
    apply();
    if (result.ok) {
      return `Connected as ${result.user}. ${result.accounts?.length} ad account(s) found.`
        + (token ? " Save the token to import them." : "");
    }
    const who = result.user ? `Token recognised as "${result.user}". ` : "";
    setNotice({ tone: "error", text: who + (result.error ?? result.warnings?.join(" ") ?? "Test failed.") });
  });

  return (
    <Section title="Meta Ads connection">
      <p className="muted">
        Use a <strong>System User</strong> token with <code>ads_read</code> (Business Settings → Users → System
        users). A Page token cannot read ad performance. Saved secrets are encrypted and never shown again.
      </p>
      <form onSubmit={save} className="fields">
        <label>App ID<input value={appId} onChange={(e) => setAppId(e.target.value)} /></label>
        <label>App secret
          <input type="password" autoComplete="off" value={secret} onChange={(e) => setSecret(e.target.value)}
            placeholder={state.settings.meta_app_secret || "Not set"} />
        </label>
        <label className="wide">Access token
          <input type="password" autoComplete="off" value={token} onChange={(e) => setToken(e.target.value)}
            placeholder={state.settings.meta_access_token || "Not set"} />
        </label>
        <div className="actions wide">
          <button disabled={busy}>Save</button>
          <button type="button" className="secondary" disabled={busy} onClick={test}>Test connection</button>
        </div>
      </form>
      {view}
      {state.accounts.length > 0 && (
        <>
          <h3>Ad accounts to analyse</h3>
          {state.accounts.map((account) => (
            <label key={account.id} className="check">
              <input type="checkbox" checked={account.selected} disabled={busy}
                onChange={(e) => run(async () => apply(await api<ConfigState>(`/config/accounts/${account.id}`, {
                  method: "PUT", body: { selected: e.target.checked },
                })))} />
              {account.name} <span className="muted">({account.id} · {account.currency})</span>
            </label>
          ))}
        </>
      )}
    </Section>
  );
}

/** A form over a subset of settings that saves them together. */
function useSettingsForm<K extends keyof Settings>(state: ConfigState, apply: Props["apply"], keys: K[]) {
  const [values, setValues] = useState(() =>
    Object.fromEntries(keys.map((k) => [k, state.settings[k]])) as Pick<Settings, K>);
  const action = useAction();
  const set = <F extends K>(key: F, value: Settings[F]) => setValues((v) => ({ ...v, [key]: value }));
  const save = (event: FormEvent) => {
    event.preventDefault();
    action.run(async () => {
      apply(await api<ConfigState>("/config", { method: "PUT", body: values }));
      return "Saved.";
    });
  };
  return { values, set, save, ...action };
}

function NumberField({ label, value, onChange, min, max, step = 1 }: {
  label: string; value: number; onChange: (v: number) => void; min: number; max: number; step?: number;
}) {
  return (
    <label>{label}
      <input type="number" required min={min} max={max} step={step} value={Number.isNaN(value) ? "" : value}
        onChange={(e) => onChange(e.target.valueAsNumber)} />
    </label>
  );
}

function Toggle({ label, checked, onChange }: { label: string; checked: boolean; onChange: (v: boolean) => void }) {
  return (
    <label className="check">
      <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} /> {label}
    </label>
  );
}

function Sync({ state, apply }: Props) {
  const form = useSettingsForm(state, apply,
    ["sync_enabled", "sync_hour", "backfill_days", "report_hour", "report_daily", "report_weekly", "report_monthly",
      "auto_report"]);
  const manual = useAction();
  const start = (kind: string) => manual.run(async () => {
    await api("/config/sync", { method: "POST", body: { kind } });
    apply();
    return "Sync started. This can take several minutes.";
  });
  const { values, set } = form;

  return (
    <Section title="Data sync and reports">
      <div className="actions">
        <button disabled={manual.busy} onClick={() => start("manual")}>Sync now</button>
        <button className="secondary" disabled={manual.busy} onClick={() => start("backfill")}>
          Reload history
        </button>
      </div>
      {manual.view}
      {state.sync_runs.length > 0 && (
        <div className="table-wrap">
          <table>
            <thead><tr><th>Started</th><th>Type</th><th>Period</th><th>Result</th></tr></thead>
            <tbody>
              {state.sync_runs.map((r) => (
                <tr key={r.id}>
                  <td>{when(r.started_at)}</td>
                  <td>{r.kind}</td>
                  <td>{r.since} to {r.until}</td>
                  <td>{r.status}{r.message && <div className="muted small">{r.message}</div>}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <form onSubmit={form.save} className="fields">
        <div className="wide"><Toggle label="Sync automatically every day" checked={values.sync_enabled}
          onChange={(v) => set("sync_enabled", v)} /></div>
        <NumberField label="Sync hour (0–23)" value={values.sync_hour} min={0} max={23}
          onChange={(v) => set("sync_hour", v)} />
        <NumberField label="History to load (days)" value={values.backfill_days} min={1} max={1095}
          onChange={(v) => set("backfill_days", v)} />
        <fieldset className="wide">
          <legend>Reports written by the bot, shown on the Bot page</legend>
          <Toggle label="Each ad with a creative folder: once it has enough data, then weekly"
            checked={values.auto_report} onChange={(v) => set("auto_report", v)} />
          <Toggle label="Daily summary" checked={values.report_daily} onChange={(v) => set("report_daily", v)} />
          <Toggle label="Weekly analysis" checked={values.report_weekly} onChange={(v) => set("report_weekly", v)} />
          <Toggle label="Monthly analysis" checked={values.report_monthly}
            onChange={(v) => set("report_monthly", v)} />
        </fieldset>
        <NumberField label="Report hour (0–23)" value={values.report_hour} min={0} max={23}
          onChange={(v) => set("report_hour", v)} />
        <p className="muted small wide">
          Scheduled sync, creative reading and reports need the worker process running.
        </p>
        <div className="actions wide"><button disabled={form.busy}>Save schedule</button></div>
      </form>
      {form.view}
    </Section>
  );
}

function Analysis({ state, apply }: Props) {
  const form = useSettingsForm(state, apply,
    ["conversion_action_types", "revenue_action_types", "min_impressions", "min_conversions", "fatigue_ctr_drop_pct"]);
  const { values, set } = form;
  const list = (text: string) => text.split(",").map((s) => s.trimStart());

  return (
    <Section title="Conversions and thresholds">
      <form onSubmit={form.save} className="fields">
        <label className="wide">Meta action types that count as a conversion (comma separated)
          <input required value={values.conversion_action_types.join(",")}
            onChange={(e) => set("conversion_action_types", list(e.target.value))} />
          <span className="muted small">
            Examples: <code>lead</code>, <code>purchase</code>, <code>complete_registration</code>. Overlapping
            types are added together, so pick types that do not include each other.
          </span>
        </label>
        <label className="wide">Action types that carry revenue (for ROAS)
          <input value={values.revenue_action_types.join(",")}
            onChange={(e) => set("revenue_action_types", list(e.target.value))} />
        </label>
        <NumberField label="Minimum impressions to rank" value={values.min_impressions} min={1} max={10000000}
          onChange={(v) => set("min_impressions", v)} />
        <NumberField label="Minimum conversions to rank" value={values.min_conversions} min={1} max={100000}
          onChange={(v) => set("min_conversions", v)} />
        <NumberField label="Fatigue: CTR drop (%)" value={values.fatigue_ctr_drop_pct} min={1} max={95}
          onChange={(v) => set("fatigue_ctr_drop_pct", v)} />
        <div className="actions wide"><button disabled={form.busy}>Save</button></div>
      </form>
      {form.view}
    </Section>
  );
}

function uploadSummary(result: FolderUpload): string {
  const parts = [
    result.added.length ? `${result.added.length} added` : "",
    result.duplicates.length ? `${result.duplicates.length} already in the folder` : "",
    ...result.rejected.map((item) => `${item.name}: ${item.error}`),
  ].filter(Boolean);
  return parts.join(". ") + ".";
}

function Creatives({ state, apply }: Props) {
  const action = useAction();
  const form = useSettingsForm(state, apply, ["ref_prefix"]);
  const [folderName, setFolderName] = useState("");
  return (
    <Section title="Creative folders">
      <ol className="steps">
        <li>Create a folder, then upload its images and videos.</li>
        <li>Add its code to the ad name in Meta, for example <code>FZ_NOV_2026_FB_EN_LG_CCTV_{form.values.ref_prefix}0001</code>.</li>
        <li>After posting, sync and ask the bot for the report. Scan now still picks up files copied into the folder.</li>
      </ol>
      <p className="muted small">For an ad already posted, name a folder on disk with its numeric Ad ID.</p>
      <p className="small">Folder location: <code>{state.creatives_dir}</code></p>
      <form className="fields" onSubmit={(event) => {
        event.preventDefault();
        action.run(async () => {
          const result = await api<ConfigState & { code: string; name: string; path: string }>("/config/folders", {
            method: "POST", body: { name: folderName },
          });
          apply(result);
          setFolderName("");
          return `Created ${result.name} (${result.code}). Add ${result.code} to the ad name.`;
        });
      }}>
        <label className="wide">Folder name
          <input required maxLength={80} value={folderName} onChange={(event) => setFolderName(event.target.value)} />
        </label>
        <div className="actions wide">
          <button disabled={action.busy}>Create folder</button>
          <button type="button" className="secondary" disabled={action.busy} onClick={() => action.run(async () => {
            const result = await api<ConfigState>("/config/folders/scan", { method: "POST" });
            apply(result);
            return "Folders scanned. New files are read by the worker.";
          })}>Scan now</button>
        </div>
      </form>
      {action.view}
      <Folders folders={state.folders} onUpload={async (code, files) => {
        const body = new FormData();
        for (const file of files) body.append("files", file);
        const result = await api<ConfigState & FolderUpload>(`/config/folders/${encodeURIComponent(code)}/files`, {
          method: "POST", body,
        });
        apply(result);
        return uploadSummary(result);
      }} onRetry={(id) => action.run(async () => {
        apply(await api<ConfigState>(`/config/assets/${id}/analyse`, { method: "POST" }));
        return "Queued to be read again.";
      })} />
      <form onSubmit={form.save} className="fields">
        <label>Code prefix
          <input required value={form.values.ref_prefix} onChange={(e) => form.set("ref_prefix", e.target.value)} />
        </label>
        <div className="actions wide"><button className="secondary" disabled={form.busy}>Save prefix</button></div>
      </form>
      {form.view}
    </Section>
  );
}

function Speech({ state, apply }: Props) {
  const form = useSettingsForm(state, apply, ["whisper_model"]);
  const { values, set } = form;

  const save = (event: FormEvent) => {
    event.preventDefault();
    form.run(async () => {
      apply(await api<ConfigState>("/config", { method: "PUT", body: values }));
      return "Saved.";
    });
  };

  return (
    <Section title="Speech in videos">
      <p className="muted small">
        Meta Ads questions and performance reports are calculated from your synced Meta Ads data. Video
        speech is transcribed locally using Whisper, then TwelveLabs produces timestamped visual
        observations. Groq writes the report from those saved text inputs; the video and frames are
        never sent to Groq. Historical Gemini stages remain stored but are not used by new analyses.
        Image creative analysis is not implemented yet.
      </p>
      <p className="muted small">Speech transcription: Whisper (local)</p>
      <p className="muted small">Visual analysis: TwelveLabs</p>
      <p className="muted small">Report generation: Groq, text only ({state.settings.groq_model})</p>
      <p className="muted small">
        Groq API key: {state.settings.groq_configured ? "Configured" : "Not configured"}
      </p>
      <p className="muted small">
        TwelveLabs API key: {state.settings.twelvelabs_configured ? "Configured" : "Not configured"}
      </p>
      <form onSubmit={save} className="fields">
        <label>Speech model (Whisper)
          <select value={values.whisper_model} onChange={(e) => set("whisper_model", e.target.value)}>
            {["tiny", "base", "small", "medium", "large-v3", "large-v3-turbo"].map((m) => <option key={m}>{m}</option>)}
          </select>
        </label>
        <div className="actions wide"><button disabled={form.busy}>Save</button></div>
      </form>
      {form.view}
    </Section>
  );
}

function Upload() {
  const action = useAction();
  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const form = event.currentTarget;
    action.run(async () => {
      const result = await api<{ ad: string; kind: string }>("/config/creatives/upload", {
        method: "POST", body: new FormData(form),
      });
      form.reset();
      return `Linked ${result.kind} to "${result.ad}".`;
    });
  };
  return (
    <Section title="Attach one file to one ad">
      <p className="muted">When a folder does not suit. The file replaces the ad's creative link.</p>
      <form onSubmit={submit} className="fields">
        <label>Ad ID<input name="ad_id" required /></label>
        <label>Image or video (max 200 MB)
          <input name="file" type="file" required accept=".jpg,.jpeg,.png,.gif,.webp,.mp4,.mov" />
        </label>
        <div className="actions wide"><button disabled={action.busy}>Upload</button></div>
      </form>
      {action.view}
    </Section>
  );
}

function Sample({ state, apply }: Props) {
  const action = useAction();
  const hasReal = state.accounts.some((a) => !a.is_sample);
  return (
    <Section title="Sample data">
      <p className="muted">
        Invented campaigns for trying the app. Clearly labelled, written to the same database, and removed
        automatically by the first real sync.
      </p>
      <div className="actions">
        {state.sample_data ? (
          <button className="secondary" disabled={action.busy} onClick={() => action.run(async () => {
            apply(await api<ConfigState>("/config/sample-data", { method: "DELETE" }));
            return "Sample data removed.";
          })}>Remove sample data</button>
        ) : (
          <button className="secondary" disabled={action.busy || hasReal} onClick={() => action.run(async () => {
            apply(await api<ConfigState>("/config/sample-data", { method: "POST" }));
            return "Sample data loaded.";
          })}>Load sample data</button>
        )}
      </div>
      {hasReal && <p className="muted small">Unavailable because real ad accounts are connected.</p>}
      {action.view}
    </Section>
  );
}
