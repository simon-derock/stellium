import { StrictMode, Suspense, lazy, type ComponentType } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import "./styles.css";

// Pages other than the console load only at their own path, so the console bundle never carries them.
const PAGES: Record<string, ComponentType | undefined> = {
  "/ops": lazy(() => import("./components/OpsPage").then((m) => ({ default: m.OpsPage }))),
  "/blog": lazy(() => import("./components/BlogPage").then((m) => ({ default: m.BlogPage }))),
};
// The site opens on Round 2. The Round 1 console (three pipelines side by side) is kept at /round1.
const ROUND2 = lazy(() => import("./components/Round2Page").then((m) => ({ default: m.Round2Page })));
const path = window.location.pathname.replace(/\/$/, "");
const Page = path === "/round1" ? null : (PAGES[path] ?? ROUND2);

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    {Page ? (
      <Suspense fallback={null}>
        <Page />
      </Suspense>
    ) : (
      <App />
    )}
  </StrictMode>,
);
