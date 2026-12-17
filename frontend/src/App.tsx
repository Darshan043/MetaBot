import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { NavLink, Navigate, Route, Routes } from "react-router-dom";
import { AUTH_EVENT, api, type Overview } from "./api";
import Icon from "./components/Icon";
import Bot from "./pages/Bot";
import Config from "./pages/Config";
import Dashboard from "./pages/Dashboard";
import Login from "./pages/Login";
import { useTheme } from "./theme";

export default function App() {
  const [signedIn, setSignedIn] = useState<boolean | null>(null);
  const queryClient = useQueryClient();

  useEffect(() => {
    const signOut = () => {
      queryClient.clear();
      setSignedIn(false);
    };
    window.addEventListener(AUTH_EVENT, signOut);
    api("/auth/me").then(() => setSignedIn(true), () => setSignedIn(false));
    return () => window.removeEventListener(AUTH_EVENT, signOut);
  }, [queryClient]);

  if (signedIn === null) return null;
  if (!signedIn) return <Login onSignedIn={() => setSignedIn(true)} />;
  return <Shell onSignOut={() => window.dispatchEvent(new Event(AUTH_EVENT))} />;
}

function Shell({ onSignOut }: { onSignOut: () => void }) {
  const overview = useQuery({
    queryKey: ["overview"],
    queryFn: () => api<Overview>("/chat/overview"),
    refetchInterval: 20_000,
  });

  const [theme, toggleTheme] = useTheme();

  const signOut = async () => {
    await api("/auth/logout", { method: "POST" });
    onSignOut();
  };

  return (
    <div className="shell">
      <header className="topbar">
        <strong className="brand">metaBot<span aria-hidden>.</span></strong>
        <nav aria-label="Main">
          <NavLink to="/" end>
            Bot
            {!!overview.data?.unread && <span className="badge">{overview.data.unread}</span>}
          </NavLink>
          <NavLink to="/dashboard">Dashboard</NavLink>
          <NavLink to="/config">Config</NavLink>
        </nav>
        {overview.data?.sample_data && <span className="sample-flag">Sample data · figures are invented</span>}
        <div className="push toolbar">
          <button className="link quiet" onClick={toggleTheme}
            aria-label={theme === "dark" ? "Switch to light theme" : "Switch to dark theme"}
            title={theme === "dark" ? "Light theme" : "Dark theme"}>
            <Icon name={theme === "dark" ? "sun" : "moon"} />
          </button>
          <button className="link quiet" onClick={signOut}>Sign out</button>
        </div>
      </header>
      <main>
        <Routes>
          <Route path="/" element={<Bot overview={overview.data} />} />
          <Route path="/dashboard" element={<Dashboard />} />
          <Route path="/meta" element={<Navigate to="/dashboard?tab=data" replace />} />
          <Route path="/config" element={<Config />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </main>
    </div>
  );
}
