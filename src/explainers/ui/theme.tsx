import { createContext, useContext, useLayoutEffect, useMemo, useState, type ReactNode } from 'react';

/** Light or dark, saved as 'pte-theme'. index.html reads it before first paint. */
interface Theme {
  dark: boolean;
  toggle: () => void;
}
const Ctx = createContext<Theme>({ dark: false, toggle: () => {} });

export function ThemeProvider({ children }: { children: ReactNode }) {
  const [dark, setDark] = useState(() => document.documentElement.getAttribute('data-theme') === 'dark');
  useLayoutEffect(() => {
    document.documentElement.setAttribute('data-theme', dark ? 'dark' : 'light');
    document.documentElement.classList.toggle('dark', dark);
  }, [dark]);
  const value = useMemo(
    () => ({
      dark,
      toggle: () => {
        try {
          localStorage.setItem('pte-theme', dark ? 'light' : 'dark');
        } catch {
          // Storage blocked: the choice lasts for this visit.
        }
        setDark(!dark);
      },
    }),
    [dark],
  );
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}
export const useTheme = () => useContext(Ctx);
/** The device's reduced motion setting. index.html sets it on <html> before first paint. */
export const reducedMotion = () => document.documentElement.hasAttribute('data-reduced-motion');
