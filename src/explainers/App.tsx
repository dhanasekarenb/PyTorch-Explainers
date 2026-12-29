import { Component, Suspense, useEffect, useState, type ReactNode } from 'react';
import { ENTRIES } from './catalog';
import { Gallery } from './Gallery';
import { ThemeProvider, useTheme } from './ui/theme';

/** PyTorch Explainers: view-only pages, one per model, chosen by the address after the #. */
const readRoute = () => window.location.hash.replace(/^#\/?/, '');

function useRoute(): string {
  const [route, setRoute] = useState(readRoute);
  useEffect(() => {
    const onChange = () => {
      setRoute(readRoute());
      window.scrollTo(0, 0);
    };
    window.addEventListener('hashchange', onChange);
    return () => window.removeEventListener('hashchange', onChange);
  }, []);
  return route;
}

class PageBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() {
    return { failed: true };
  }
  render() {
    if (!this.state.failed) return this.props.children;
    return (
      <div className="xp-message" role="alert">
        <h1>This explainer did not open</h1>
        <p>Check your connection, then try again.</p>
        <button type="button" className="xp-btn" onClick={() => window.location.reload()}>
          Try again
        </button>
      </div>
    );
  }
}

function Header() {
  const { dark, toggle } = useTheme();
  return (
    <header className="xp-top">
      <nav aria-label="Home">
        <a href="#/" className="xp-home">
          PyTorch Explainers
        </a>
      </nav>
      <div className="xp-top-actions">
        <button type="button" className="xp-link" onClick={toggle}>
          {dark ? 'Light theme' : 'Dark theme'}
        </button>
      </div>
    </header>
  );
}

function Screen() {
  const route = useRoute();
  const entry = ENTRIES.find((x) => x.id === route);
  const Page = entry?.page;
  useEffect(() => {
    document.title = Page ? `${entry.name} · PyTorch Explainers` : 'PyTorch Explainers';
  }, [Page, entry]);
  return (
    <>
      {/* An explainer brings its own title bar (net/NetPage). */}
      {!Page && <Header />}
      <main>
        {Page ? (
          <PageBoundary key={route}>
            <Suspense fallback={<p className="xp-message">Opening {entry.name}…</p>}>
              <Page />
            </Suspense>
          </PageBoundary>
        ) : route ? (
          <div className="xp-message">
            <h1>{entry ? `${entry.name} is not built yet` : 'There is no explainer here'}</h1>
            <p>
              <a href="#/">See the explainers you can open</a>
            </p>
          </div>
        ) : (
          <Gallery />
        )}
      </main>
    </>
  );
}

export function App() {
  return (
    <ThemeProvider>
      <Screen />
    </ThemeProvider>
  );
}
