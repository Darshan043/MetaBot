import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useCallback, useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import { useSearchParams } from "react-router-dom";
import { api, assetUrl, type Chat, type ChatDetail, type ChatMessage, type Overview } from "../api";
import Confirm from "../components/Confirm";
import Icon from "../components/Icon";
import Markdown from "../components/Markdown";

const QUESTIONS = [
  "How are we doing this week?",
  "Why did cost per lead change this week?",
  "Compare campaigns",
  "Instagram vs Facebook",
  "Leads by age and gender",
  "List the underperforming creatives",
  "Is any creative showing fatigue?",
  "Where should we shift budget?",
];

const VIDEO_QUESTIONS = [
  "What is this video about?",
  "What are the strengths of this advertisement?",
  "What are its weaknesses?",
  "What improvements do you suggest?",
  "What does the speaker explain?",
  "What is the CTA?",
  "Give me the complete analysis report.",
];

const JOBS = [
  { text: "weekly report", label: "Write the weekly report" },
  { text: "scan folders", label: "Look for new creative files" },
];

function greeting() {
  const hour = new Date().getHours();
  return hour < 12 ? "Good morning." : hour < 17 ? "Good afternoon." : "Good evening.";
}

const TOOL_LABELS: Record<string, string> = {
  answer: "Comparing your data",
  build_report: "Built the report",
  scan_folders: "Scanning folders",
};

/** Follows a running answer over server-sent events. */
function useLiveAnswer(chatId: number | null, running: boolean) {
  const [partial, setPartial] = useState<Record<string, string>>({});
  const [activity, setActivity] = useState("");
  const queryClient = useQueryClient();

  useEffect(() => {
    setPartial({});
    setActivity("");
    if (chatId === null || !running) return;
    const refresh = () => queryClient.invalidateQueries({ queryKey: ["chat", chatId] });
    const source = new EventSource(`/api/chat/sessions/${chatId}/stream`);
    // The server resends the text so far on every (re)connect.
    source.onopen = () => setPartial({});
    source.onmessage = async ({ data }) => {
      const event = JSON.parse(data);
      if (event.type === "delta") {
        setPartial((now) => ({ ...now, [event.id]: (now[event.id] ?? "") + event.text }));
      } else if (event.type === "activity") {
        setActivity(event.name);
      } else if (event.type === "reset") {
        setPartial({});
      } else if (event.type === "message") {
        await refresh();
        setActivity("");
        setPartial(({ [event.id]: _saved, ...rest }) => rest);
      } else if (event.type === "done") {
        source.close();
        await refresh();
        queryClient.invalidateQueries({ queryKey: ["overview"] });
      }
    };
    return () => source.close();
  }, [chatId, running, queryClient]);

  return { partial, activity };
}

export default function Bot({ overview }: { overview?: Overview }) {
  const [params, setParams] = useSearchParams();
  const chatId = Number(params.get("chat")) || null;
  const [draft, setDraft] = useState("");
  const [error, setError] = useState("");
  const queryClient = useQueryClient();
  const bottom = useRef<HTMLDivElement>(null);
  const input = useRef<HTMLTextAreaElement>(null);
  const [menu, setMenu] = useState(false);

  const chat = useQuery({
    queryKey: ["chat", chatId],
    queryFn: () => api<ChatDetail>(`/chat/sessions/${chatId}`),
    enabled: chatId !== null,
    // A fallback for reports written by the worker, which this server cannot stream.
    refetchInterval: (query) => (query.state.data?.status === "running" ? 5000 : false),
  });
  const running = chat.data?.status === "running";
  const { partial, activity } = useLiveAnswer(chatId, running);
  const streaming = Object.entries(partial);

  const open = useCallback((id: number | null) => {
    setError("");
    setMenu(false);
    setParams(id ? { chat: String(id) } : {});
  }, [setParams]);

  useEffect(() => {
    if (chatId !== null) bottom.current?.scrollIntoView({ block: "end" });
  }, [chat.data?.messages.length, streaming.map(([, text]) => text.length).join()]);

  useEffect(() => {
    if (chat.data && !running) queryClient.invalidateQueries({ queryKey: ["overview"] });
  }, [chat.data?.id, running]);

  // The message box grows with its text, up to the height set in CSS.
  useEffect(() => {
    const box = input.current;
    if (!box) return;
    box.style.height = "auto";
    box.style.height = `${box.scrollHeight}px`;
  }, [draft]);

  const send = useMutation({
    mutationFn: async (text: string) => {
      const id = chatId ?? (await api<Chat>("/chat/sessions", { method: "POST" })).id;
      await api(`/chat/sessions/${id}/messages`, { method: "POST", body: { text } });
      return id;
    },
    onSuccess: async (id) => {
      setDraft("");
      open(id);
      await queryClient.invalidateQueries({ queryKey: ["chat", id] });
      queryClient.invalidateQueries({ queryKey: ["overview"] });
    },
    onError: (reason) => setError(reason.message),
  });

  const submit = (event?: FormEvent, text = draft) => {
    event?.preventDefault();
    if (!text.trim() || running || send.isPending) return;
    setError("");
    send.mutate(text.trim());
  };

  const onKey = (event: KeyboardEvent) => {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) submit(event);
  };

  const markRead = async (id: number) => {
    await api(`/chat/alerts/${id}/read`, { method: "POST" });
    queryClient.invalidateQueries({ queryKey: ["overview"] });
  };

  // What is waiting for confirmation: one chat, or the whole history.
  const [doomed, setDoomed] = useState<Chat | "all" | null>(null);

  const remove = async (target: Chat | "all") => {
    const item = target === "all" ? null : target;
    setDoomed(null);
    setError("");
    try {
      await api(item ? `/chat/sessions/${item.id}` : "/chat/sessions", { method: "DELETE" });
      if (!item || item.id === chatId) open(null);
    } catch (reason) {
      setError((reason as Error).message);
    }
    queryClient.invalidateQueries({ queryKey: ["overview"] });
  };

  const unreadAlerts = overview?.alerts.filter((a) => !a.read) ?? [];

  return (
    <div className={`bot ${menu ? "menu-open" : ""}`}>
      {menu && <div className="scrim" onClick={() => setMenu(false)} />}
      <aside id="history">
        <button className="secondary new-chat" onClick={() => open(null)}><Icon name="plus" size={15} />New question</button>
        {unreadAlerts.length > 0 && (
          <section>
            <h2>Alerts</h2>
            {unreadAlerts.map((alert) => (
              <details key={alert.id} className="alert">
                <summary><Icon name="alert" size={15} /> {alert.title}</summary>
                <p>{alert.detail}</p>
                <button className="link" onClick={() => markRead(alert.id)}>Mark as read</button>
              </details>
            ))}
          </section>
        )}
        {overview?.chats.length === 0 && <p className="muted small">Your questions and reports will be listed here.</p>}
        {([["report", "Reports"], ["chat", "Questions"]] as const).map(([kind, heading]) => {
          const items = overview?.chats.filter((item) => item.kind === kind) ?? [];
          return items.length > 0 && (
            <section key={kind} className="history">
              <h2>{heading}</h2>
              {items.map((item) => (
                <div key={item.id} className="history-row">
                  <button className={`chat-item ${item.id === chatId ? "active" : ""}`} onClick={() => open(item.id)}
                    title={item.title}>
                    <span className="title">{item.title}</span>
                    {item.unread && <span className="dot" aria-label="unread" />}
                  </button>
                  {item.status !== "running" && (
                    <button className="delete" onClick={() => setDoomed(item)} aria-label={`Delete ${item.title}`}
                      title="Delete">
                      <Icon name="trash" size={15} />
                    </button>
                  )}
                </div>
              ))}
            </section>
          );
        })}
        {!!overview?.chats.length && (
          <button className="link quiet clear-all" onClick={() => setDoomed("all")}>
            <Icon name="trash" size={14} />Clear all history
          </button>
        )}
      </aside>

      {doomed && (
        <Confirm
          title={doomed === "all" ? "Clear all history?" : "Delete this item?"}
          detail={doomed === "all"
            ? "All questions and reports will be deleted. This cannot be undone."
            : `"${doomed.title}" will be deleted. This cannot be undone.`}
          action={doomed === "all" ? "Clear history" : "Delete"}
          onConfirm={() => remove(doomed)} onCancel={() => setDoomed(null)} />
      )}

      <section className="conversation">
        <button className="secondary menu-button" onClick={() => setMenu(true)} aria-controls="history"
          aria-expanded={menu}>
          <Icon name="menu" />Chats
        </button>
        <div className="messages" aria-live="polite">
          {chatId === null && (
            <div className="welcome">
              <h1>{greeting()}<br />What do you want to know about your ads?</h1>
              <div className="starters">
                <section>
                  <h2>Ask about your data</h2>
                  {QUESTIONS.map((text) => (
                    <button key={text} className="starter" onClick={() => submit(undefined, text)}
                      disabled={send.isPending}>{text}<span aria-hidden>→</span></button>
                  ))}
                </section>
                <section>
                  <h2>Ask about an analyzed video</h2>
                  {VIDEO_QUESTIONS.map((text) => (
                    <button key={text} className="starter" onClick={() => submit(undefined, text)}
                      disabled={send.isPending}>{text}<span aria-hidden>→</span></button>
                  ))}
                </section>
                <section>
                  <h2>Jobs</h2>
                  {JOBS.map(({ text, label }) => (
                    <button key={text} className="starter" onClick={() => submit(undefined, text)}
                      disabled={send.isPending}>{label}<span aria-hidden>→</span></button>
                  ))}
                  <p className="muted small">
                    You can name a campaign or ad, and say a period such as “last 14 days” or “in October”. Type <code>help</code> to see everything that can be asked.
                  </p>
                </section>
              </div>
            </div>
          )}
          {chat.isError && <p className="error">{chat.error.message}</p>}
          {chat.data?.messages.map((message) => <Message key={message.id} message={message} />)}
          {streaming.map(([id, text]) => text && (
            <Reply key={id} text={text} live />
          ))}
          {running && (
            <p className="muted typing">
              <span className="dots" aria-hidden><i /><i /><i /></span>
              {activity ? `${TOOL_LABELS[activity] ?? activity}…` : "Working…"}
            </p>
          )}
          <div ref={bottom} />
        </div>

        {error && <p className="error" role="alert">{error}</p>}
        <form className="composer" onSubmit={submit}>
          <textarea ref={input} rows={1} value={draft} placeholder="Type a question, or report FZ-0001"
            aria-label="Message" maxLength={8000} onChange={(e) => setDraft(e.target.value)} onKeyDown={onKey} />
          {running ? (
            <button type="button" className="send stop" aria-label="Stop" title="Stop"
              onClick={() => api(`/chat/sessions/${chatId}/stop`, { method: "POST" })
                .catch((reason) => setError(reason.message))}>
              <Icon name="stop" />
            </button>
          ) : (
            <button type="submit" className="send" aria-label="Send" title="Send"
              disabled={!draft.trim() || send.isPending}>
              <Icon name="send" />
            </button>
          )}
        </form>
        <p className="hint muted">Enter to send · Shift + Enter for a new line · Ad figures come from saved Meta data. A video question uses the saved scan and does not scan the video again.</p>
      </section>
    </div>
  );
}

/** One answer from the bot, with its avatar and a copy button once it is complete. */
function Reply({ text, live = false }: { text: string; live?: boolean }) {
  const [copied, setCopied] = useState(false);
  const copy = () => navigator.clipboard?.writeText(text).then(() => {
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  }, () => {});
  return (
    <div className="reply">
      <span className="author">metaBot</span>
      <div className="reply-body">
        <div className="message assistant"><Markdown text={text} /></div>
        {!live && (
          <button className="copy" onClick={copy}>
            <Icon name={copied ? "check" : "copy"} size={14} />{copied ? "Copied" : "Copy"}
          </button>
        )}
      </div>
    </div>
  );
}

function Message({ message }: { message: ChatMessage }) {
  if (message.role === "tool") {
    const creatives = message.data?.creatives ?? [];
    return (
      <div className="tool">
        <span className="chip">
          <Icon name={message.data?.is_error ? "alert" : "check"} size={13} />
          {TOOL_LABELS[message.content] ?? message.content}
        </span>
        {creatives.length > 0 && (
          <div className="cards">
            {creatives.map((card) => (
              <a key={card.asset_id} className="creative-card" href={assetUrl(card.asset_id)}
                target="_blank" rel="noreferrer">
                <Thumb id={card.asset_id} />
                <span>{card.label}</span>
              </a>
            ))}
          </div>
        )}
      </div>
    );
  }
  if (message.role === "assistant") {
    return <Reply text={message.content} />;
  }
  return <div className={`message ${message.role}`}>{message.content}</div>;
}

/** Image thumbnail that falls back to a video frame when the file is a video. */
export function Thumb({ id }: { id: number }) {
  const [isVideo, setVideo] = useState(false);
  return isVideo ? (
    <video className="thumb" src={assetUrl(id)} muted preload="metadata" />
  ) : (
    <img className="thumb" src={assetUrl(id)} alt="" loading="lazy" onError={() => setVideo(true)} />
  );
}
