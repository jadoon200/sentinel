import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { useState } from "react";
import { Calibrate } from "./views/Calibrate";
import { Landscape } from "./views/Landscape";
import { ReportCard } from "./views/ReportCard";
import { ThreatFeed } from "./views/ThreatFeed";

const queryClient = new QueryClient({
  defaultOptions: { queries: { staleTime: 60_000, retry: 1 } },
});

const TABS = [
  { id: "feed", label: "Threat feed", sub: "what should I look at now?" },
  { id: "land", label: "Landscape", sub: "what's happening in the world?" },
  { id: "card", label: "Model report card", sub: "how much should I trust this?" },
  { id: "cal", label: "Calibrate", sub: "teach it this network" },
] as const;
type Tab = (typeof TABS)[number]["id"];

export default function App() {
  const [tab, setTab] = useState<Tab>("feed");
  return (
    <QueryClientProvider client={queryClient}>
      <header className="masthead">
        <div className="brand">
          SENTINEL
          <small>cyber threat intelligence · network + GEOINT fusion</small>
        </div>
        <nav className="tabs">
          {TABS.map((t) => (
            <button
              key={t.id}
              className={`tab ${t.id === tab ? "active" : ""}`}
              title={t.sub}
              onClick={() => setTab(t.id)}
            >
              {t.label}
            </button>
          ))}
        </nav>
      </header>
      <main>
        {tab === "feed" && <ThreatFeed />}
        {tab === "land" && <Landscape />}
        {tab === "card" && <ReportCard />}
        {tab === "cal" && <Calibrate />}
      </main>
    </QueryClientProvider>
  );
}
