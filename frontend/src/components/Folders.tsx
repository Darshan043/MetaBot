import { useState, type FormEvent } from "react";
import { useNavigate } from "react-router-dom";
import { api, type Chat, type CreativeFolder } from "../api";
import { when } from "../format";

function scanWord(analysis: string, detail: string): string {
  if (analysis === "done") return "completed";
  if (analysis === "failed") return "failed";
  if (analysis === "none") return "not scanned";
  if (/upload/i.test(detail || "")) return "uploading";
  if (analysis === "waiting" || analysis === "hybrid" || analysis === "analysing") return "processing";
  return "pending";
}

function retryLeft(detail: string): string {
  const match = detail.match(/Next try at (\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)/);
  if (!match) return "";
  const remaining = new Date(match[1]).getTime() - Date.now();
  if (remaining <= 0) return "retrying soon";
  const minutes = Math.floor(remaining / 60000);
  const seconds = Math.floor((remaining % 60000) / 1000);
  return minutes > 0 ? `retry in ${minutes}m ${seconds}s` : `retry in ${seconds}s`;
}

/** Folders, uploads, scan status, and a way to ask the existing bot about a finished scan. */
export default function Folders({ folders, onRetry, onUpload }: {
  folders: CreativeFolder[];
  onRetry?: (assetId: number) => void;
  onUpload?: (code: string, files: FileList) => Promise<string>;
}) {
  const navigate = useNavigate();
  const [error, setError] = useState("");
  const [busyCode, setBusyCode] = useState<string | null>(null);
  const [uploadNote, setUploadNote] = useState<{ code: string; tone: "ok" | "error"; text: string } | null>(null);

  const ask = async (text: string) => {
    setError("");
    try {
      const chat = await api<Chat>("/chat/sessions", { method: "POST" });
      await api(`/chat/sessions/${chat.id}/messages`, { method: "POST", body: { text } });
      navigate(`/?chat=${chat.id}`);
    } catch (reason) {
      setError((reason as Error).message);
    }
  };

  const sendFiles = async (event: FormEvent<HTMLFormElement>, code: string) => {
    event.preventDefault();
    const form = event.currentTarget;
    const selected = (form.elements.namedItem("files") as HTMLInputElement).files;
    if (!onUpload || !selected?.length) return;
    setBusyCode(code);
    setUploadNote({ code, tone: "ok", text: "Uploading…" });
    try {
      const text = await onUpload(code, selected);
      setUploadNote({ code, tone: "ok", text });
      form.reset();
    } catch (reason) {
      setUploadNote({ code, tone: "error", text: (reason as Error).message });
    } finally {
      setBusyCode(null);
    }
  };

  if (folders.length === 0) return <p className="muted">No creative folders yet.</p>;
  return (
    <>
      <div className="table-wrap">
        <table>
          <thead><tr><th>Folder</th><th>Files</th><th>Linked ads</th><th></th></tr></thead>
          <tbody>
            {folders.map((folder) => (
              <tr key={folder.code}>
                <td>
                  <strong>{folder.name || folder.code}</strong>
                  <div className="muted small">{folder.code}</div>
                </td>
                <td>
                  {folder.status !== "ready" && (
                    <div className="muted">{folder.status}{folder.error && `: ${folder.error}`}</div>
                  )}
                  {folder.files.map((file) => {
                    return (
                    <div key={file.asset_id}>
                      {file.kind}: {scanWord(file.analysis, file.detail)}
                      {file.detail && <span className="muted"> ({file.detail})</span>}
                      {file.analysis === "retry" && retryLeft(file.detail) && (
                        <span className="muted"> · {retryLeft(file.detail)}</span>
                      )}
                      {file.progress_at && file.analysis !== "done" && file.analysis !== "none" && (
                        <span className="muted"> · {when(file.progress_at)}</span>
                      )}{" "}
                      {file.analysis === "done" && (
                        <button className="link" onClick={() => ask(
                          `Give me the complete analysis of ${folder.code} asset ${file.asset_id}.`,
                        )}>
                          Discuss
                        </button>
                      )}{" "}
                      {onRetry && (file.analysis === "done" || file.analysis === "failed" || file.analysis === "retry") && (
                        <button className="link" onClick={() => onRetry(file.asset_id)}>Read again</button>
                      )}
                    </div>
                    );
                  })}
                  {onUpload && folder.status !== "missing" && (
                    <form onSubmit={(event) => sendFiles(event, folder.code)} className="actions">
                      <input name="files" type="file" multiple required disabled={busyCode === folder.code}
                        accept=".jpg,.jpeg,.png,.gif,.webp,.mp4,.mov"
                        aria-label={`Files for ${folder.name || folder.code}`} />
                      <button className="secondary" disabled={busyCode !== null}>Upload</button>
                    </form>
                  )}
                  {uploadNote?.code === folder.code && (
                    <p className={uploadNote.tone === "error" ? "error" : "muted small"} role="status">{uploadNote.text}</p>
                  )}
                </td>
                <td>{folder.ads || <span className="muted">none yet</span>}</td>
                <td>
                  <button className="secondary" onClick={() => ask(`report ${folder.code}`)}>Report</button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {error && <p className="error" role="alert">{error}</p>}
      <p className="muted small">Scanning status stays here. Ask the bot to discuss a completed scan.</p>
    </>
  );
}
