import { StrictMode, Suspense, lazy, type ComponentType } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import "./styles.css";

// Pages other than the console load only at their own path, so the console bundle never carries them.
const PAGES: Record<string, ComponentType> = {
  "/ops": lazy(() => import("./components/OpsPage").then((m) => ({ default: m.OpsPage }))),
  "/blog": lazy(() => import("./components/BlogPage").then((m) => ({ default: m.BlogPage }))),
  "/round2": lazy(() => import("./components/Round2Page").then((m) => ({ default: m.Round2Page }))),
};
// /round2 is served from round2.html, so a direct visit to that file name lands on the same page.
const Page = PAGES[window.location.pathname.replace(/(\.html|\/)$/, "")];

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
