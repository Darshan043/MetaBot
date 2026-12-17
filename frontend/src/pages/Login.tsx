import { useState, type FormEvent, type KeyboardEvent } from "react";
import { api } from "../api";
import Icon from "../components/Icon";
import { useTheme } from "../theme";

const STEPS = [
  ["Pull", "Your results from Meta Ads, saved to your own database."],
  ["Compare", "Campaigns, ads, audiences and placements with the period before."],
  ["Answer", "What is working, what is tiring and where the money goes."],
];

export default function Login({ onSignedIn }: { onSignedIn: () => void }) {
  const [password, setPassword] = useState("");
  const [visible, setVisible] = useState(false);
  const [capsLock, setCapsLock] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [theme, toggleTheme] = useTheme();

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    setError("");
    setBusy(true);
    try {
      await api("/auth/login", { method: "POST", body: { password } });
      onSignedIn();
    } catch (reason) {
      setError((reason as Error).message);
      setBusy(false);
    }
  };

  const checkCaps = (event: KeyboardEvent) => setCapsLock(event.getModifierState("CapsLock"));

  return (
    <div className="login">
      <section className="login-story">
        <strong className="brand">metaBot<span aria-hidden>.</span></strong>
        <div>
          <h1>Know which ads are earning their budget.</h1>
          <ol>
            {STEPS.map(([title, text]) => (
              <li key={title}><strong>{title}</strong><span>{text}</span></li>
            ))}
          </ol>
        </div>
        <p>Nothing is changed in your ad account.</p>
      </section>

      <main className="login-side">
        <button type="button" className="link quiet login-theme" onClick={toggleTheme}
          aria-label={theme === "dark" ? "Switch to light theme" : "Switch to dark theme"}
          title={theme === "dark" ? "Light theme" : "Dark theme"}>
          <Icon name={theme === "dark" ? "sun" : "moon"} />
        </button>
        <form className="login-form" onSubmit={submit}>
          <div>
            <h2>Sign in</h2>
            <p className="muted">Enter the admin password to open your workspace.</p>
          </div>
          <label htmlFor="password">Admin password</label>
          <span className="password">
            <input id="password" type={visible ? "text" : "password"} autoFocus autoComplete="current-password"
              value={password} aria-invalid={!!error} onKeyDown={checkCaps} onKeyUp={checkCaps}
              onChange={(e) => { setPassword(e.target.value); setError(""); }} />
            <button type="button" className="link quiet" aria-label={visible ? "Hide password" : "Show password"}
              title={visible ? "Hide password" : "Show password"} onClick={() => setVisible(!visible)}>
              <Icon name={visible ? "eyeOff" : "eye"} />
            </button>
          </span>
          {capsLock && <p className="warn small" role="status">Caps Lock is on.</p>}
          {error && <p className="error" role="alert">{error}</p>}
          <button type="submit" className="login-submit" disabled={!password || busy}>
            {busy ? "Signing in…" : "Sign in"}
          </button>
          <p className="muted small login-help">
            Forgot it? It is the <code>ADMIN_PASSWORD</code> line in the project's <code>.env</code> file.
          </p>
        </form>
      </main>
    </div>
  );
}
