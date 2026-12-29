import { Component, Suspense, useEffect, useState, type ReactNode } from 'react';
import { ENTRIES } from './catalog';
import { Gallery } from './Gallery';
import { HOME_TITLE, pathOf, titleOf } from './seo';
import { ThemeProvider, useTheme } from './ui/theme';

/** PyTorch Explainers: view-only pages, one per model, chosen by the path: /resnet/ opens ResNet. */
function readRoute(): string {
  // Addresses used to look like /#/resnet. Old links still work.
  const old = window.location.hash.match(/^#\/([a-z0-9-]*)$/);
  if (old) window.history.replaceState(null, '', old[1] ? pathOf(old[1]) : '/');
  return window.location.pathname.replace(/^\/|\/$/g, '');
}

/** A plain click on a link to another page of this site changes the page without loading everything again. */
function linkPath(ev: MouseEvent): string | null {
  if (ev.defaultPrevented || ev.button !== 0 || ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey) return null;
  const a = ev.target instanceof Element ? ev.target.closest('a') : null;
  if (!a || a.target || a.hasAttribute('download') || a.origin !== window.location.origin) return null;
  const id = a.pathname.replace(/^\/|\/$/g, '');
  return id === '' || ENTRIES.some((x) => x.id === id) ? a.pathname : null;
}

function useRoute(): string {
  const [route, setRoute] = useState(readRoute);
  useEffect(() => {
    const onChange = () => {
      setRoute(readRoute());
      window.scrollTo(0, 0);
    };
    const onClick = (ev: MouseEvent) => {
      const path = linkPath(ev);
      if (path === null) return;
      ev.preventDefault();
      if (path !== window.location.pathname) window.history.pushState(null, '', path);
      onChange();
    };
    window.addEventListener('popstate', onChange);
    window.addEventListener('hashchange', onChange);
    document.addEventListener('click', onClick);
    return () => {
      window.removeEventListener('popstate', onChange);
      window.removeEventListener('hashchange', onChange);
      document.removeEventListener('click', onClick);
    };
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
        <a href="/" className="xp-home">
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
    document.title = Page ? titleOf(entry) : HOME_TITLE;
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
              <a href="/">See the explainers you can open</a>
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
