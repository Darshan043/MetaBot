import { useState } from "react";

export type Theme = "light" | "dark";
const KEY = "metabot-theme";

function saved(): Theme | null {
  try {
    const value = localStorage.getItem(KEY);
    return value === "light" || value === "dark" ? value : null;
  } catch {
    return null;
  }
}

const initial = (): Theme => saved() ?? (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");

// Applied on import, so the first paint already has the right colours.
document.documentElement.dataset.theme = initial();

export function useTheme(): [Theme, () => void] {
  const [theme, setTheme] = useState<Theme>(initial);
  const toggle = () => {
    const next: Theme = theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try {
      localStorage.setItem(KEY, next);
    } catch {
      // Private mode: the choice lasts until the page closes.
    }
    setTheme(next);
  };
  return [theme, toggle];
}
