import { Bar, BarChart, CartesianGrid, LabelList, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { Group } from "../api";
import { num, pct, shortDay } from "../format";

const axis = { tick: { fill: "var(--text-secondary)", fontSize: 12 }, tickLine: false } as const;

function Tip({ active, payload, label, format, name }: {
  active?: boolean; payload?: { value: number }[]; label?: string;
  format: (v: number) => string; name: string;
}) {
  if (!active || !payload?.length) return null;
  return (
    <div className="tooltip">
      <span className="muted">{label}</span>
      <span><i className="swatch" /> {name}: <strong>{format(payload[0].value)}</strong></span>
    </div>
  );
}

/** Evenly spaced round values from zero to just above the maximum. */
function ticks(max: number, count = 4): number[] {
  if (!(max > 0)) return [0, 1];
  const rough = max / count;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = ([1, 2, 2.5, 5, 10].find((m) => m * power >= rough) ?? 10) * power;
  return Array.from({ length: Math.ceil(max / step) + 1 }, (_, i) => Number((i * step).toPrecision(12)));
}

/** One measure per chart, so each has a single honest axis. */
export function Trend({ title, data, metric, format, tick }: {
  title: string; data: Group[]; metric: "spend" | "ctr" | "conversions" | "cpl";
  format: (v: number) => string; tick: (v: number) => string;
}) {
  const points = data.map((d) => ({ day: shortDay(d.key), value: d[metric] }));
  const marks = ticks(Math.max(0, ...points.map((p) => p.value ?? 0)));
  return (
    <figure className="card chart">
      <figcaption>{title}</figcaption>
      <ResponsiveContainer width="100%" height={200}>
        <LineChart data={points} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
          <CartesianGrid vertical={false} stroke="var(--grid)" />
          <XAxis dataKey="day" {...axis} axisLine={{ stroke: "var(--grid)" }} minTickGap={28} />
          <YAxis {...axis} axisLine={false} width={52} tickFormatter={tick} ticks={marks}
            domain={[0, marks[marks.length - 1]]} />
          <Tooltip content={<Tip format={format} name={title} />} cursor={{ stroke: "var(--text-secondary)" }} />
          <Line dataKey="value" stroke="var(--series-1)" strokeWidth={2} dot={false} isAnimationActive={false}
            activeDot={{ r: 4, stroke: "var(--surface-1)", strokeWidth: 2 }} />
        </LineChart>
      </ResponsiveContainer>
    </figure>
  );
}

type Measure = "ctr" | "cpl" | "spend" | "conversions";
const clip = (text: string) => (text.length > 28 ? `${text.slice(0, 13)}…${text.slice(-13)}` : text);

export function Compare({ title, data, metric, format, empty = "No data for this measure." }: {
  title: string; data: ({ label: string } & { [M in Measure]?: number | null })[]; metric: Measure;
  format: (v: number) => string; empty?: string;
}) {
  const bars = data.filter((d) => d[metric] != null).slice(0, 8)
    .map((d) => ({ name: d.label, value: d[metric] as number }));
  return (
    <figure className="card chart">
      <figcaption>{title}</figcaption>
      {bars.length === 0 ? <p className="muted">{empty}</p> : (
        <ResponsiveContainer width="100%" height={bars.length * 40 + 12}>
          <BarChart data={bars} layout="vertical" margin={{ top: 0, right: 84, bottom: 0, left: 0 }}>
            <XAxis type="number" hide domain={[0, "dataMax"]} />
            <YAxis type="category" dataKey="name" {...axis} width={176} interval={0} tickFormatter={clip}
              axisLine={{ stroke: "var(--grid)" }} />
            <Tooltip content={<Tip format={format} name={title} />} cursor={{ fill: "var(--hover)" }} />
            <Bar dataKey="value" fill="var(--series-1)" barSize={18} radius={[0, 4, 4, 0]} isAnimationActive={false}>
              <LabelList dataKey="value" position="right" fill="var(--text-primary)" fontSize={12}
                formatter={(v) => format(Number(v))} />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      )}
    </figure>
  );
}

/**
 * Ordered steps whose sizes differ by thousands of times, so each bar shows a share rather than a count:
 * of the step before (a funnel) or of the first step (how far a video is watched).
 */
export function Steps({ title, steps, compare, note }: {
  title: string; steps: { label: string; count: number; of?: string }[]; compare: "previous" | "first"; note: string;
}) {
  return (
    <figure className="card chart">
      <figcaption>{title}</figcaption>
      {steps.length < 2 ? <p className="muted">Meta reports too few of these steps.</p> : (
        <>
          <ol className="bars">
            {steps.map((step, i) => {
              const named = steps.find((s) => s.label === step.of);
              const base = (named ?? steps[compare === "first" ? 0 : Math.max(0, i - 1)]).count;
              const share = base ? (step.count / base) * 100 : 0;
              return (
                <li key={step.label} title={`${step.label}: ${num(step.count)}`}>
                  <span>{step.label}</span>
                  <span className="track" aria-hidden><i style={{ width: `${Math.min(100, share)}%` }} /></span>
                  <strong>{num(step.count)}</strong>
                  <span className="muted">{i ? pct(share) : ""}</span>
                </li>
              );
            })}
          </ol>
          <p className="muted small">{note}</p>
        </>
      )}
    </figure>
  );
}
