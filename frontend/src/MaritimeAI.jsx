import React, { useEffect, useMemo, useState } from "react";
import {
  ComposedChart, Area, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer,
} from "recharts";
import {
  Anchor, Ship, TrendingUp, TrendingDown, Minus, Radio, Gauge,
  Compass, PackageSearch, CalendarRange, Globe2, CircleDot,
  ChevronRight, Waves, SlidersHorizontal, X, RotateCcw, Route, Loader2,
} from "lucide-react";
import { api } from "./api";
import { useDebouncedValue, useFetch } from "./hooks";

/* ------------------------------------------------------------------ */
/* Formatting + small presentational primitives                       */
/* ------------------------------------------------------------------ */

const money = (v) => (v == null ? "—" : `$${Math.round(v).toLocaleString()}`);
const rateFmt = (v) => (v == null ? "—" : `$${Number(v).toFixed(2)}/MT`);

function ReadOut({ label, value, sub, accent, loading }) {
  return (
    <div
      className="rounded-md border px-4 py-3"
      style={{ borderColor: "#1C3548", background: "#0A1620" }}
    >
      <div className="text-[11px] tracking-wide" style={{ color: "#5E7A8C" }}>{label}</div>
      <div
        className="mt-1.5 font-mono text-lg flex items-center gap-2"
        style={{ color: accent || "#E7F1F7" }}
      >
        {loading ? <Loader2 size={15} className="animate-spin" style={{ color: "#5E7A8C" }} /> : value}
      </div>
      {sub && <div className="mt-1 text-[11px]" style={{ color: "#4C6577" }}>{sub}</div>}
    </div>
  );
}

function SignalBadge({ signal, tone }) {
  const map = {
    green: { bg: "rgba(52,211,153,0.10)", border: "#2C6E58", text: "#34D399", icon: TrendingDown },
    red: { bg: "rgba(240,98,95,0.10)", border: "#7A3634", text: "#F0625F", icon: TrendingUp },
    amber: { bg: "rgba(240,169,59,0.10)", border: "#7A5C25", text: "#F0A93B", icon: Minus },
  };
  const s = map[tone] || map.amber;
  const Icon = s.icon;
  return (
    <div
      className="flex items-center gap-2 rounded-md border px-3 py-1.5 font-mono text-sm"
      style={{ background: s.bg, borderColor: s.border, color: s.text }}
    >
      <Icon size={14} strokeWidth={2.5} />
      {signal || "—"}
    </div>
  );
}

function toneForSignal(signal) {
  if (signal === "FIX NOW") return "green";
  if (signal === "WAIT") return "red";
  return "amber";
}

function NavItem({ icon: Icon, label, active, onClick }) {
  return (
    <button
      onClick={onClick}
      className="flex w-full items-center gap-3 rounded-md px-3 py-2.5 text-left text-[13px] transition-colors"
      style={{
        background: active ? "rgba(45,212,232,0.09)" : "transparent",
        color: active ? "#2DD4E8" : "#8CA2B1",
        border: active ? "1px solid rgba(45,212,232,0.28)" : "1px solid transparent",
      }}
    >
      <Icon size={15} strokeWidth={2} />
      <span className="flex-1">{label}</span>
      {active && <ChevronRight size={13} />}
    </button>
  );
}

function ChartFrame({ title, children, height = 260, loading, error }) {
  return (
    <div className="chart-frame rounded-md border" style={{ borderColor: "#1C3548", background: "#0A1620" }}>
      <div
        className="border-b px-4 py-2.5 text-[12px] tracking-wide"
        style={{ borderColor: "#152736", color: "#7C93A3" }}
      >
        {title}
      </div>
      <div style={{ height }} className="p-2 relative">
        {loading && (
          <div className="absolute inset-0 flex items-center justify-center gap-2 text-[12px]" style={{ color: "#5E7A8C" }}>
            <Loader2 size={16} className="animate-spin" /> Loading…
          </div>
        )}
        {!loading && error && (
          <div className="absolute inset-0 flex items-center justify-center text-[12px]" style={{ color: "#F0625F" }}>
            {error}
          </div>
        )}
        {!loading && !error && children}
      </div>
    </div>
  );
}

function ErrorNote({ message }) {
  if (!message) return null;
  return (
    <div
      className="rounded-md border px-3 py-2 text-[12px]"
      style={{ borderColor: "#7A3634", background: "rgba(240,98,95,0.08)", color: "#F0625F" }}
    >
      {message}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Helpers for matching real workbook data                             */
/* ------------------------------------------------------------------ */

function incompatibilityReason(compat) {
  if (compat.violations && compat.violations.length) return compat.violations.join("; ");
  if (compat.listed_as_compatible === false) return "not listed by the port as a compatible vessel type";
  return "does not meet this port's constraints";
}

function destPortNameFromRoute(route) {
  if (!route) return "";
  return route.destination.split("(")[0].trim();
}

function findPortForRoute(route, ports) {
  if (!route || !ports || !ports.length) return null;
  const needle = destPortNameFromRoute(route).toLowerCase();
  return ports.find((p) => p.name.toLowerCase().includes(needle)) || ports[0];
}

/* ------------------------------------------------------------------ */
/* Main app                                                             */
/* ------------------------------------------------------------------ */

const SECTIONS = [
  { id: "dashboard", label: "Dashboard", icon: Gauge },
  { id: "forecast", label: "Forecast", icon: TrendingUp },
  { id: "recommendation", label: "Recommendation", icon: Compass },
  { id: "vessel", label: "Vessel & Port", icon: Ship },
  { id: "cost", label: "Cost", icon: PackageSearch },
  { id: "planner", label: "Voyage Planner", icon: CalendarRange },
  { id: "market", label: "Market", icon: Globe2 },
  { id: "routes", label: "Route Suggestions", icon: Route },
  { id: "cargo", label: "Cargo Categories", icon: PackageSearch },
  { id: "ships", label: "Ship Suggestions", icon: Ship },
];

export default function MaritimeAI() {
  const [section, setSection] = useState("dashboard");
  const [routeId, setRouteId] = useState(null);
  const [cargo, setCargo] = useState(75000);
  const [voyages, setVoyages] = useState(4);
  const [vesselClass, setVesselClass] = useState(null);
  const [portName, setPortName] = useState(null);
  const [companyFilter, setCompanyFilter] = useState("");

  const [whatIfOpen, setWhatIfOpen] = useState(false);
  const [whatIfDraft, setWhatIfDraft] = useState(null);

  const metaQ = useFetch(() => api.meta(), [], true);
  const meta = metaQ.data;

  // Initialize selections once metadata has loaded.
  useEffect(() => {
    if (!meta || routeId) return;
    const firstRoute = meta.routes[0];
    setRouteId(firstRoute.id);
    setVesselClass(firstRoute.standard_vessel_class);
    const port = findPortForRoute(firstRoute, meta.ports);
    setPortName(port ? port.name : null);
  }, [meta, routeId]);

  const route = useMemo(() => meta?.routes.find((r) => r.id === routeId) || null, [meta, routeId]);

  const debouncedCargo = useDebouncedValue(cargo, 400);
  const debouncedVoyages = useDebouncedValue(voyages, 400);

  const forecastQ = useFetch(() => api.forecast(routeId, 6), [routeId], !!routeId);
  const signalQ = useFetch(() => api.signal(routeId, 6), [routeId], !!routeId);
  const costQ = useFetch(
    () => api.cost(routeId, debouncedCargo, debouncedVoyages, companyFilter || undefined),
    [routeId, debouncedCargo, debouncedVoyages, companyFilter],
    !!routeId
  );
  const recommendVesselQ = useFetch(
    () => api.recommendVessel(routeId, debouncedCargo),
    [routeId, debouncedCargo],
    !!routeId
  );
  const voyagePlanQ = useFetch(
    () => api.voyagePlan(routeId, debouncedCargo, debouncedVoyages),
    [routeId, debouncedCargo, debouncedVoyages],
    !!routeId
  );
  const allSignalsQ = useFetch(() => api.allSignals(6), [], true);
  const globalMarketQ = useFetch(() => api.globalMarket(), [], true);
  const vesselPortQ = useFetch(
    () => api.vesselPort(vesselClass, portName),
    [vesselClass, portName],
    !!vesselClass && !!portName
  );
  const portVesselMatrixQ = useFetch(
    () => api.portVesselMatrix(portName),
    [portName],
    !!portName && (section === "ships" || section === "vessel")
  );
  const execRecQ = useFetch(
    () => api.executiveRecommendation(routeId, debouncedCargo, debouncedVoyages, 6),
    [routeId, debouncedCargo, debouncedVoyages],
    !!routeId && section === "recommendation"
  );

  const debouncedWhatIfDraft = useDebouncedValue(whatIfDraft, 400);
  const whatIfScenarioQ = useFetch(
    () => api.scenario(
      debouncedWhatIfDraft.routeId, debouncedWhatIfDraft.cargo,
      debouncedWhatIfDraft.voyages, debouncedWhatIfDraft.vesselClass, 6
    ),
    [debouncedWhatIfDraft && JSON.stringify(debouncedWhatIfDraft)],
    whatIfOpen && !!debouncedWhatIfDraft
  );

  const combinedChart = useMemo(() => {
    const fc = forecastQ.data;
    if (!fc) return [];
    return [
      ...fc.historical.slice(-8).map((h) => ({ x: h.month, historical: h.rate })),
      ...fc.forecast.map((f) => ({ x: f.month, forecast: f.forecast, band: [f.low, f.high] })),
    ];
  }, [forecastQ.data]);

  const openWhatIf = () => {
    setWhatIfDraft({ routeId, cargo, voyages, vesselClass });
    setWhatIfOpen(true);
  };
  const openCargoWhatIf = (targetRouteId) => {
    setWhatIfDraft({ routeId: targetRouteId, cargo, voyages, vesselClass });
    setWhatIfOpen(true);
  };
  const resetWhatIf = () => setWhatIfDraft({ routeId, cargo, voyages, vesselClass });
  const applyWhatIf = () => {
    setRouteId(whatIfDraft.routeId);
    setCargo(whatIfDraft.cargo);
    setVoyages(whatIfDraft.voyages);
    setVesselClass(whatIfDraft.vesselClass);
    const r = meta?.routes.find((rt) => rt.id === whatIfDraft.routeId);
    const port = findPortForRoute(r, meta?.ports);
    if (port) setPortName(port.name);
    setWhatIfOpen(false);
  };

  const whatIfRecommendation = useMemo(() => {
    const s = whatIfScenarioQ.data;
    if (!s) return "";
    if (!s.vessel.compatible) {
      return `Do not proceed with ${s.vessel.vessel_class} at ${s.vessel.port_name}. Choose a vessel with a draft within the port limit, or reassess the route before fixing — ${incompatibilityReason(s.vessel)}.`;
    }
    const timingAdvice = s.signal === "FIX NOW"
      ? "The current rate is at or below its six-month average and the forecast is flat-to-rising; consider fixing now."
      : s.signal === "WAIT"
      ? "The current rate is above its six-month average and the forecast is softening; waiting may result in a lower rate."
      : "Monitor the market and avoid making a timing decision on a weak signal.";
    const charterAdvice = `${s.cost.cheaper === "TIME_CHARTER" ? "Time charter" : "Spot market"} has an estimated cost difference of ${money(s.cost.savings_usd)} in this plan.`;
    return `${timingAdvice} ${charterAdvice}`;
  }, [whatIfScenarioQ.data]);

  const routeSuggestions = useMemo(() => {
    const rows = allSignalsQ.data?.signals || [];
    const priority = { "FIX NOW": 0, MONITOR: 1, WAIT: 2 };
    return [...rows]
      .sort((a, b) => (priority[a.signal] - priority[b.signal]) || (a.forecast_trend_pct - b.forecast_trend_pct))
      .map((r) => ({
        ...r,
        reason: r.rationale,
      }));
  }, [allSignalsQ.data]);

  const cargoGroups = useMemo(() => {
    if (!meta) return [];
    const groups = new Map();
    meta.routes.forEach((r) => {
      if (!groups.has(r.cargo)) groups.set(r.cargo, []);
      groups.get(r.cargo).push(r);
    });
    return [...groups.entries()];
  }, [meta]);

  const shipSuggestions = useMemo(() => {
    const rows = portVesselMatrixQ.data?.vessels || [];
    return [...rows].sort(
      (a, b) => Number(b.is_compatible) - Number(a.is_compatible) || b.port_discharge_rate_tpd - a.port_discharge_rate_tpd
    );
  }, [portVesselMatrixQ.data]);

  if (metaQ.loading || !meta || !route) {
    return (
      <div
        className="flex h-full min-h-[720px] w-full items-center justify-center gap-3 font-sans"
        style={{ background: "#050B12", color: "#8CA2B1" }}
      >
        <Loader2 size={20} className="animate-spin" />
        {metaQ.error ? `Could not reach the backend: ${metaQ.error}` : "Loading Maritime AI…"}
      </div>
    );
  }

  const signal = signalQ.data;
  const forecast = forecastQ.data;
  const cost = costQ.data;
  const voyagePlan = voyagePlanQ.data;

  return (
    <div
      className="maritime-theme flex h-full min-h-[720px] w-full font-sans"
      style={{ background: "#050B12", color: "#E7F1F7" }}
    >
      {/* ---------------- LEFT PANEL ---------------- */}
      <aside
        className="flex w-[290px] shrink-0 flex-col border-r px-4 py-5 overflow-y-auto"
        style={{ borderColor: "#152736", background: "#081420" }}
      >
        <div className="mb-5 flex items-center gap-2.5 px-1">
          <div
            className="flex h-9 w-9 items-center justify-center rounded-md border"
            style={{ borderColor: "rgba(45,212,232,0.35)", background: "#0F2233" }}
          >
            <Anchor size={17} color="#2DD4E8" />
          </div>
          <div>
            <div className="text-[15px] font-semibold leading-tight" style={{ color: "#F3F8FC" }}>
              Maritime AI
            </div>
            <div className="text-[10px] tracking-wide" style={{ color: "#3FA8BC" }}>
              CHARTER INTELLIGENCE
            </div>
          </div>
        </div>

        <div
          className="mb-4 flex items-center gap-2 rounded-md border px-2.5 py-1.5 font-mono text-[11px]"
          style={{ borderColor: "#152736", background: "#0A1620", color: "#5E7A8C" }}
        >
          <CircleDot size={11} color="#34D399" />
          CONNECTED · ML backend{signal?.as_of_month ? ` · data as of ${signal.as_of_month}` : ""}
        </div>

        <div className="mb-1 text-[10px] tracking-wide" style={{ color: "#5E7A8C" }}>
          TRADE ROUTE
        </div>
        <select
          value={routeId}
          onChange={(e) => {
            const nextRouteId = e.target.value;
            setRouteId(nextRouteId);
            const r = meta.routes.find((rt) => rt.id === nextRouteId);
            setVesselClass(r.standard_vessel_class);
            const port = findPortForRoute(r, meta.ports);
            if (port) setPortName(port.name);
          }}
          className="mb-3 w-full rounded-md border px-2.5 py-2 text-[13px] outline-none"
          style={{ borderColor: "#1C3548", background: "#0A1620", color: "#E7F1F7" }}
        >
          {meta.routes.map((r) => (
            <option key={r.id} value={r.id}>
              {r.origin} → {r.destination} ({r.cargo})
            </option>
          ))}
        </select>

        <button
          type="button"
          onClick={openWhatIf}
          className="mb-3 flex w-full items-center gap-2 rounded-md border px-2.5 py-2 text-left text-[12px] transition-colors hover:border-cyan-400/50"
          style={{ borderColor: "#1C3548", background: "rgba(45,212,232,0.06)", color: "#B9D6E2" }}
          aria-expanded={whatIfOpen}
          aria-controls="what-if-panel"
        >
          <SlidersHorizontal size={14} color="#2DD4E8" />
          <span className="flex-1">What If</span>
          <span className="text-[10px] tracking-wide" style={{ color: "#5E7A8C" }}>SCENARIO</span>
        </button>

        <div className="mb-1 text-[10px] tracking-wide" style={{ color: "#5E7A8C" }}>
          CARGO PER VOYAGE (MT)
        </div>
        <input
          type="number"
          min={10000}
          max={200000}
          step={5000}
          value={cargo}
          onChange={(e) => setCargo(Math.max(10000, Math.min(200000, +e.target.value || 10000)))}
          className="mb-3 w-full rounded-md border px-2.5 py-2 font-mono text-[13px] outline-none"
          style={{ borderColor: "#1C3548", background: "#0A1620", color: "#E7F1F7" }}
        />

        <div className="mb-1 flex items-center justify-between text-[10px] tracking-wide" style={{ color: "#5E7A8C" }}>
          <span>VOYAGES</span>
          <span className="font-mono" style={{ color: "#2DD4E8" }}>{voyages}</span>
        </div>
        <input
          type="range"
          min={1}
          max={6}
          value={voyages}
          onChange={(e) => setVoyages(+e.target.value)}
          className="mb-4 w-full accent-cyan-400"
        />

        <div className="mb-1 mt-1 h-px w-full" style={{ background: "#152736" }} />

        <nav className="mt-3 flex flex-1 flex-col gap-1">
          {SECTIONS.map((s) => (
            <NavItem
              key={s.id}
              icon={s.icon}
              label={s.label}
              active={section === s.id}
              onClick={() => setSection(s.id)}
            />
          ))}
        </nav>

        <div className="mt-4 rounded-md border px-3 py-2.5 text-[11px] leading-relaxed" style={{ borderColor: "#152736", background: "#0A1620", color: "#5E7A8C" }}>
          Freight intelligence terminal for India-bound dry-bulk coal chartering, backed by the trained
          ML forecasting pipeline in <code>src/</code>. Results combine workbook history,
          model forecasts, and documented estimates; this is not a live market feed.
        </div>
      </aside>

      {whatIfOpen && whatIfDraft && (
        <>
          <button
            type="button"
            aria-label="Close What If panel"
            onClick={() => setWhatIfOpen(false)}
            className="fixed inset-0 z-30 cursor-default bg-black/30"
          />
          <section
            id="what-if-panel"
            role="dialog"
            aria-modal="true"
            aria-labelledby="what-if-title"
            className="fixed left-4 right-4 top-4 z-40 max-h-[calc(100vh-2rem)] overflow-y-auto rounded-md border p-4 shadow-2xl md:left-[306px] md:right-auto md:top-24 md:w-[430px]"
            style={{ borderColor: "#28516A", background: "#081420", color: "#E7F1F7" }}
          >
            <div className="mb-3 flex items-start justify-between border-b pb-3" style={{ borderColor: "#152736" }}>
              <div>
                <div id="what-if-title" className="flex items-center gap-2 text-[15px] font-semibold">
                  <SlidersHorizontal size={15} color="#2DD4E8" />
                  What If Scenario
                </div>
                <div className="mt-1 text-[11px]" style={{ color: "#5E7A8C" }}>
                  Test alternate charter assumptions without changing the main dashboard.
                </div>
              </div>
              <button
                type="button"
                onClick={() => setWhatIfOpen(false)}
                className="rounded p-1 transition-colors hover:bg-white/5"
                style={{ color: "#7C93A3" }}
                aria-label="Close What If"
              >
                <X size={16} />
              </button>
            </div>

            <div className="grid grid-cols-2 gap-2.5">
              <label className="col-span-2 text-[10px] tracking-wide" style={{ color: "#5E7A8C" }}>
                ROUTE
                <select
                  value={whatIfDraft.routeId}
                  onChange={(e) => setWhatIfDraft((d) => ({ ...d, routeId: e.target.value }))}
                  className="mt-1 w-full rounded-md border px-2.5 py-2 text-[12px] outline-none"
                  style={{ borderColor: "#1C3548", background: "#0A1620", color: "#E7F1F7" }}
                >
                  {meta.routes.map((r) => <option key={r.id} value={r.id}>{r.origin} → {r.destination}</option>)}
                </select>
              </label>
              <label className="text-[10px] tracking-wide" style={{ color: "#5E7A8C" }}>
                VESSEL CLASS
                <select
                  value={whatIfDraft.vesselClass}
                  onChange={(e) => setWhatIfDraft((d) => ({ ...d, vesselClass: e.target.value }))}
                  className="mt-1 w-full rounded-md border px-2.5 py-2 text-[12px] outline-none"
                  style={{ borderColor: "#1C3548", background: "#0A1620", color: "#E7F1F7" }}
                >
                  {meta.vessel_classes.map((v) => <option key={v.name}>{v.name}</option>)}
                </select>
              </label>
              <label className="text-[10px] tracking-wide" style={{ color: "#5E7A8C" }}>
                CARGO QUANTITY (MT)
                <input
                  type="number"
                  min={10000}
                  max={200000}
                  step={5000}
                  value={whatIfDraft.cargo}
                  onChange={(e) => setWhatIfDraft((d) => ({ ...d, cargo: Math.max(10000, Number(e.target.value) || 10000) }))}
                  className="mt-1 w-full rounded-md border px-2.5 py-2 font-mono text-[12px] outline-none"
                  style={{ borderColor: "#1C3548", background: "#0A1620", color: "#E7F1F7" }}
                />
              </label>
              <label className="text-[10px] tracking-wide" style={{ color: "#5E7A8C" }}>
                VOYAGES
                <input
                  type="number"
                  min={1}
                  max={6}
                  value={whatIfDraft.voyages}
                  onChange={(e) => setWhatIfDraft((d) => ({ ...d, voyages: Math.min(6, Math.max(1, Number(e.target.value) || 1)) }))}
                  className="mt-1 w-full rounded-md border px-2.5 py-2 font-mono text-[12px] outline-none"
                  style={{ borderColor: "#1C3548", background: "#0A1620", color: "#E7F1F7" }}
                />
              </label>
            </div>

            {whatIfScenarioQ.loading && (
              <div className="mt-4 flex items-center gap-2 text-[12px]" style={{ color: "#5E7A8C" }}>
                <Loader2 size={14} className="animate-spin" /> Running scenario…
              </div>
            )}
            {whatIfScenarioQ.error && <div className="mt-4"><ErrorNote message={whatIfScenarioQ.error} /></div>}

            {whatIfScenarioQ.data && !whatIfScenarioQ.loading && (
              <>
                <div className="mt-4 rounded-md border p-3" style={{ borderColor: "#1C3548", background: "#0A1620" }}>
                  <div className="mb-2 text-[10px] tracking-wide" style={{ color: "#5E7A8C" }}>WHAT-IF SCENARIO</div>
                  <div className="text-[11px]">
                    <div>{whatIfScenarioQ.data.route.origin} → {whatIfScenarioQ.data.route.destination}</div>
                    <div style={{ color: "#B9D6E2" }}>{whatIfScenarioQ.data.route.cargo} · {whatIfDraft.cargo.toLocaleString()} MT</div>
                    <div style={{ color: "#B9D6E2" }}>{whatIfDraft.vesselClass} · {whatIfDraft.voyages} voyages</div>
                  </div>
                </div>

                <div className="mt-3 grid grid-cols-2 gap-2">
                  <ReadOut label="FORECAST FREIGHT RATE (6M)" value={rateFmt(whatIfScenarioQ.data.forecast_end_rate)} accent="#2DD4E8" />
                  <div className="rounded-md border px-4 py-3" style={{ borderColor: "#1C3548", background: "#0A1620" }}>
                    <div className="text-[11px] tracking-wide" style={{ color: "#5E7A8C" }}>MARKET SIGNAL</div>
                    <div className="mt-2"><SignalBadge signal={whatIfScenarioQ.data.signal} tone={toneForSignal(whatIfScenarioQ.data.signal)} /></div>
                  </div>
                  <ReadOut
                    label="VESSEL FIT"
                    value={whatIfDraft.vesselClass}
                    sub={whatIfScenarioQ.data.vessel.compatible ? `Compatible with ${whatIfScenarioQ.data.vessel.port_name}` : `Draft exceeds ${whatIfScenarioQ.data.vessel.port_name} limit`}
                    accent={whatIfScenarioQ.data.vessel.compatible ? "#34D399" : "#F0625F"}
                  />
                  <ReadOut label="ESTIMATED COST DIFFERENCE" value={money(whatIfScenarioQ.data.cost.savings_usd)} accent="#34D399" />
                  <ReadOut label="SPOT MARKET TOTAL" value={money(whatIfScenarioQ.data.cost.spot_total_usd)} />
                  <ReadOut label="TIME-CHARTER TOTAL" value={money(whatIfScenarioQ.data.cost.tc_total_usd)} />
                </div>
                <div className="mt-2 rounded-md border px-3 py-2 text-[12px]" style={{ borderColor: "#28516A", background: "rgba(45,212,232,0.06)", color: "#B9D6E2" }}>
                  <span style={{ color: "#2DD4E8", fontWeight: 600 }}>
                    {whatIfScenarioQ.data.cost.cheaper === "TIME_CHARTER" ? "TIME CHARTER" : "SPOT"}
                  </span> has the lower estimated cost for the What If plan. This is not a guaranteed saving and excludes bunker, port dues, taxes, and other voyage expenses.
                </div>
                <div
                  className="rounded-md border px-3 py-2.5 text-[12px] leading-relaxed"
                  style={{
                    borderColor: whatIfScenarioQ.data.vessel.compatible ? "#2C6E58" : "#7A3634",
                    background: whatIfScenarioQ.data.vessel.compatible ? "rgba(52,211,153,0.08)" : "rgba(240,98,95,0.08)",
                    color: "#D6E7ED",
                  }}
                >
                  <div className="mb-1 text-[10px] font-semibold tracking-wide" style={{ color: whatIfScenarioQ.data.vessel.compatible ? "#34D399" : "#F0625F" }}>
                    WHAT SHOULD YOU DO?
                  </div>
                  {whatIfRecommendation}
                </div>
              </>
            )}

            <div className="mt-4 flex justify-end gap-2 border-t pt-3" style={{ borderColor: "#152736" }}>
              <button type="button" onClick={resetWhatIf} className="flex items-center gap-1.5 rounded-md border px-3 py-2 text-[12px]" style={{ borderColor: "#1C3548", color: "#8CA2B1" }}>
                <RotateCcw size={13} /> Reset
              </button>
              <button type="button" onClick={applyWhatIf} className="rounded-md border px-3 py-2 text-[12px] font-medium" style={{ borderColor: "#2C6E58", background: "rgba(52,211,153,0.1)", color: "#34D399" }}>
                Apply Scenario
              </button>
            </div>
          </section>
        </>
      )}

      {/* ---------------- RIGHT SCREEN ---------------- */}
      <main className="flex-1 overflow-y-auto px-7 py-6">
        {/* Journey strip */}
        <div
          className="mb-5 flex items-center justify-between rounded-md border px-5 py-3.5"
          style={{ borderColor: "#152736", background: "linear-gradient(100deg, #0C2233, #081420)" }}
        >
          <div>
            <div className="text-[10px] tracking-wide" style={{ color: "#5E7A8C" }}>ORIGIN</div>
            <div className="text-[15px] font-medium">{route.origin}</div>
          </div>
          <Waves size={16} color="#2DD4E8" className="opacity-70" />
          <div className="text-right">
            <div className="text-[10px] tracking-wide" style={{ color: "#5E7A8C" }}>DESTINATION</div>
            <div className="text-[15px] font-medium">{route.destination}</div>
          </div>
          <div className="h-8 w-px" style={{ background: "#1C3548" }} />
          <div className="text-right">
            <div className="text-[10px] tracking-wide" style={{ color: "#5E7A8C" }}>CARGO</div>
            <div className="text-[15px] font-medium">{route.cargo}</div>
          </div>
        </div>

        {section === "dashboard" && (
          <div className="flex flex-col gap-5">
            <div className="flex items-center justify-between">
              <div>
                <div className="text-lg font-semibold">Decision Dashboard</div>
                <div className="text-[12px]" style={{ color: "#7C93A3" }}>
                  Latest model signal for the selected route.
                </div>
              </div>
              <SignalBadge signal={signal?.signal} tone={toneForSignal(signal?.signal)} />
            </div>

            <div className="grid grid-cols-4 gap-3">
              <ReadOut label="CURRENT RATE" value={rateFmt(forecast?.current_rate)} accent="#2DD4E8" loading={forecastQ.loading} />
              <ReadOut label="6M FORECAST" value={rateFmt(forecast?.forecast?.[5]?.forecast)} loading={forecastQ.loading} />
              <ReadOut label="RECOMMENDED VESSEL" value={route.standard_vessel_class} />
              <ReadOut label="CHANCE RATE RISES" value={forecast ? `${forecast.probability_increase_next_month_pct}%` : "—"} loading={forecastQ.loading} />
            </div>

            <ChartFrame title="FREIGHT OUTLOOK — HISTORICAL & 6-MONTH FORECAST" loading={forecastQ.loading} error={forecastQ.error}>
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={combinedChart} margin={{ top: 10, right: 10, left: 0, bottom: 0 }}>
                  <CartesianGrid stroke="#152736" vertical={false} />
                  <XAxis dataKey="x" tick={{ fill: "#5E7A8C", fontSize: 11 }} axisLine={{ stroke: "#1C3548" }} tickLine={false} />
                  <YAxis tick={{ fill: "#5E7A8C", fontSize: 11 }} axisLine={{ stroke: "#1C3548" }} tickLine={false} width={44} />
                  <Tooltip contentStyle={{ background: "#0A1620", border: "1px solid #1C3548", fontSize: 12 }} labelStyle={{ color: "#7C93A3" }} />
                  <Area dataKey="band" stroke="none" fill="rgba(45,212,232,0.08)" />
                  <Line dataKey="historical" stroke="#7C93A3" strokeWidth={2} dot={false} />
                  <Line dataKey="forecast" stroke="#2DD4E8" strokeWidth={2.5} dot={{ r: 2.5 }} />
                </ComposedChart>
              </ResponsiveContainer>
            </ChartFrame>

            {signal && (
              <div
                className="rounded-md border px-4 py-3 text-[13px] leading-relaxed"
                style={{ borderColor: "#152736", background: "rgba(45,212,232,0.05)", color: "#B9D6E2" }}
              >
                {signal.rationale}
              </div>
            )}
          </div>
        )}

        {section === "forecast" && (
          <div className="flex flex-col gap-5">
            <div className="text-lg font-semibold">Freight Forecast</div>
            <ChartFrame title={`${route.origin} → ${route.destination} — HISTORY + 6M FORECAST`} height={340} loading={forecastQ.loading} error={forecastQ.error}>
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={combinedChart} margin={{ top: 10, right: 10, left: 0, bottom: 0 }}>
                  <CartesianGrid stroke="#152736" vertical={false} />
                  <XAxis dataKey="x" tick={{ fill: "#5E7A8C", fontSize: 11 }} axisLine={{ stroke: "#1C3548" }} tickLine={false} />
                  <YAxis tick={{ fill: "#5E7A8C", fontSize: 11 }} axisLine={{ stroke: "#1C3548" }} tickLine={false} width={44} />
                  <Tooltip contentStyle={{ background: "#0A1620", border: "1px solid #1C3548", fontSize: 12 }} labelStyle={{ color: "#7C93A3" }} />
                  <Area dataKey="band" stroke="none" fill="rgba(240,169,59,0.09)" />
                  <Line dataKey="historical" stroke="#7C93A3" strokeWidth={2} dot={false} />
                  <Line dataKey="forecast" stroke="#F0A93B" strokeWidth={2.5} strokeDasharray="5 3" dot={{ r: 2.5 }} />
                </ComposedChart>
              </ResponsiveContainer>
            </ChartFrame>
            <div className="grid grid-cols-3 gap-3">
              <ReadOut label="LATEST SPOT RATE" value={rateFmt(forecast?.current_rate)} loading={forecastQ.loading} />
              <ReadOut label="FORECAST @ 6M" value={rateFmt(forecast?.forecast?.[5]?.forecast)} loading={forecastQ.loading} />
              <ReadOut label="P(RATE RISES NEXT MONTH)" value={forecast ? `${forecast.probability_increase_next_month_pct}%` : "—"} loading={forecastQ.loading} />
            </div>
          </div>
        )}

        {section === "recommendation" && (
          <div className="flex flex-col gap-5">
            <div className="flex items-center justify-between">
              <div>
                <div className="text-lg font-semibold">What should I do?</div>
                <div className="text-[12px]" style={{ color: "#7C93A3" }}>
                  Consolidated recommendation — forecast, timing, vessel, contract and risk, in one place.
                </div>
              </div>
              {execRecQ.data && (
                <SignalBadge signal={execRecQ.data.signal} tone={toneForSignal(execRecQ.data.signal)} />
              )}
            </div>

            {execRecQ.loading && (
              <div className="flex items-center gap-2 text-[13px]" style={{ color: "#5E7A8C" }}>
                <Loader2 size={16} className="animate-spin" /> Building the recommendation (forecast, SHAP explainability, contract comparison)…
              </div>
            )}
            {execRecQ.error && <ErrorNote message={execRecQ.error} />}

            {execRecQ.data && !execRecQ.loading && (
              <>
                <div className="rounded-md border px-4 py-3 text-[13px] leading-relaxed" style={{ borderColor: "#152736", background: "#0A1620", color: "#B9D6E2" }}>
                  {execRecQ.data.signal_rationale}
                </div>

                <div className="grid grid-cols-2 gap-3">
                  <ReadOut
                    label="RECOMMENDED VESSEL"
                    value={execRecQ.data.recommended_vessel?.vessel_class || "n/a"}
                    sub={execRecQ.data.recommended_vessel ? `Congestion: ${execRecQ.data.recommended_vessel.congestion_risk}` : undefined}
                    accent="#34D399"
                  />
                  <ReadOut
                    label="RECOMMENDED CONTRACT"
                    value={execRecQ.data.recommended_contract_type}
                    sub={`Difference vs. highest-cost option ${money(execRecQ.data.max_contract_savings_usd)}`}
                    accent="#2DD4E8"
                  />
                </div>

                <div className="rounded-md border px-4 py-3" style={{ borderColor: "#152736", background: "#0A1620" }}>
                  <div className="mb-2 text-[10px] tracking-wide" style={{ color: "#5E7A8C" }}>FINANCIAL IMPACT</div>
                  <div className="text-[13px] leading-relaxed" style={{ color: "#B9D6E2" }}>{execRecQ.data.financial_impact.framing}</div>
                  <div className="mt-2 text-[11px] leading-relaxed" style={{ color: "#7C93A3" }}>
                    Forecast-based estimate only: the timing rule has a small historical business-outcome sample and is not a validated savings strategy. Charter comparisons exclude bunker, port dues, taxes, and other voyage expenses.
                  </div>
                </div>

                <div>
                  <div className="mb-2 text-[10px] tracking-wide" style={{ color: "#5E7A8C" }}>CONTRACT TYPE COMPARISON</div>
                  <div className="overflow-hidden rounded-md border" style={{ borderColor: "#1C3548" }}>
                    <table className="w-full text-left text-[12px]">
                      <thead>
                        <tr style={{ background: "#0A1620", color: "#5E7A8C" }}>
                          <th className="px-3 py-2 font-normal tracking-wide">Contract Type</th>
                          <th className="px-3 py-2 font-normal tracking-wide">Total Cost</th>
                          <th className="px-3 py-2 font-normal tracking-wide">Cost Difference vs Highest</th>
                        </tr>
                      </thead>
                      <tbody>
                        {execRecQ.data.contract_comparison.map((c) => (
                          <tr key={c.contract_type} style={{ borderTop: "1px solid #152736" }}>
                            <td className="px-3 py-2">{c.contract_type}</td>
                            <td className="px-3 py-2 font-mono">{money(c.total_cost_usd)}</td>
                            <td className="px-3 py-2 font-mono" style={{ color: "#34D399" }}>{money(c.savings_vs_worst_usd)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-4">
                  <div>
                    <div className="mb-2 text-[10px] tracking-wide" style={{ color: "#5E7A8C" }}>RISK ALERTS</div>
                    <div className="flex flex-col gap-2">
                      {execRecQ.data.risk_alerts.map((r, i) => {
                        const color = r.severity === "HIGH" ? "#F0625F" : r.severity === "MEDIUM" ? "#F0A93B" : "#34D399";
                        return (
                          <div key={i} className="rounded-md border px-3 py-2 text-[12px]" style={{ borderColor: "#1C3548", background: "#0A1620" }}>
                            <span style={{ color, fontWeight: 600 }}>{r.type}</span>
                            <span style={{ color: "#B9D6E2" }}> — {r.message}</span>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                  <div>
                    <div className="mb-2 text-[10px] tracking-wide" style={{ color: "#5E7A8C" }}>TOP FORECAST DRIVERS</div>
                    <div className="flex flex-col gap-2">
                      {execRecQ.data.top_forecast_drivers.length === 0 && (
                        <div className="text-[12px]" style={{ color: "#5E7A8C" }}>No explainability data available.</div>
                      )}
                      {execRecQ.data.top_forecast_drivers.map((d, i) => (
                        <div key={i} className="rounded-md border px-3 py-2 text-[12px]" style={{ borderColor: "#1C3548", background: "#0A1620", color: "#B9D6E2" }}>
                          <span style={{ color: d.direction === "UP" ? "#F0625F" : "#34D399" }}>{d.direction === "UP" ? "▲" : "▼"}</span>
                          {" "}{d.label} — {d.direction} by ${Math.abs(d.shap_contribution_usd_per_mt).toFixed(3)}/MT
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              </>
            )}
          </div>
        )}

        {section === "vessel" && (
          <div className="flex flex-col gap-5">
            <div>
              <div className="text-lg font-semibold">Vessel & Port Compatibility</div>
              <div className="mt-1 text-[11px] leading-relaxed" style={{ color: "#7C93A3" }}>
                Vessel-class dimensions are reference values. Compatibility is a screening check; congestion is a heuristic from static port data, not live port conditions.
              </div>
            </div>
            <div className="grid grid-cols-2 gap-4">
              <div>
                <div className="mb-1 text-[10px] tracking-wide" style={{ color: "#5E7A8C" }}>VESSEL CLASS</div>
                <select
                  value={vesselClass || ""}
                  onChange={(e) => setVesselClass(e.target.value)}
                  className="w-full rounded-md border px-2.5 py-2 text-[13px]"
                  style={{ borderColor: "#1C3548", background: "#0A1620", color: "#E7F1F7" }}
                >
                  {meta.vessel_classes.map((v) => <option key={v.name}>{v.name}</option>)}
                </select>
              </div>
              <div>
                <div className="mb-1 text-[10px] tracking-wide" style={{ color: "#5E7A8C" }}>DESTINATION PORT</div>
                <select
                  value={portName || ""}
                  onChange={(e) => setPortName(e.target.value)}
                  className="w-full rounded-md border px-2.5 py-2 text-[13px]"
                  style={{ borderColor: "#1C3548", background: "#0A1620", color: "#E7F1F7" }}
                >
                  {meta.ports.map((p) => <option key={p.name}>{p.name}</option>)}
                </select>
              </div>
            </div>

            {vesselPortQ.loading && (
              <div className="flex items-center gap-2 text-[13px]" style={{ color: "#5E7A8C" }}>
                <Loader2 size={16} className="animate-spin" /> Checking compatibility…
              </div>
            )}
            {vesselPortQ.error && <ErrorNote message={vesselPortQ.error} />}

            {vesselPortQ.data && !vesselPortQ.loading && (
              <>
                <div
                  className="rounded-md border px-4 py-3 text-[13px]"
                  style={{
                    borderColor: vesselPortQ.data.is_compatible ? "#2C6E58" : "#7A3634",
                    background: vesselPortQ.data.is_compatible ? "rgba(52,211,153,0.08)" : "rgba(240,98,95,0.08)",
                    color: vesselPortQ.data.is_compatible ? "#34D399" : "#F0625F",
                  }}
                >
                  {vesselPortQ.data.is_compatible
                    ? `${vesselClass} can safely call at ${vesselPortQ.data.port_name}.`
                    : `${vesselClass} cannot safely call at ${vesselPortQ.data.port_name}: ${incompatibilityReason(vesselPortQ.data)}.`}
                </div>

                <div className="grid grid-cols-3 gap-3">
                  <ReadOut label="CONGESTION" value={vesselPortQ.data.congestion_risk_level} sub={`Score ${vesselPortQ.data.congestion_risk_score}/100`} />
                  <ReadOut label="BULK BERTHS" value={vesselPortQ.data.port_berths} />
                  <ReadOut label="DISCHARGE RATE" value={`${vesselPortQ.data.port_discharge_rate_tpd.toLocaleString()} TPD`} />
                </div>
              </>
            )}
          </div>
        )}

        {section === "cost" && (
          <div className="flex flex-col gap-5">
            <div className="text-lg font-semibold">Which charter option costs less?</div>
            <div className="max-w-xs">
              <div className="mb-1 text-[10px] tracking-wide" style={{ color: "#5E7A8C" }}>BENCHMARK FLEET</div>
              <select
                value={companyFilter}
                onChange={(e) => setCompanyFilter(e.target.value)}
                className="w-full rounded-md border px-2.5 py-2 text-[13px]"
                style={{ borderColor: "#1C3548", background: "#0A1620", color: "#E7F1F7" }}
              >
                <option value="">(latest available fleet)</option>
                {meta.companies.map((c) => <option key={c}>{c}</option>)}
              </select>
            </div>

            {costQ.error && <ErrorNote message={costQ.error} />}

            <div className="grid grid-cols-2 gap-3">
              <ReadOut label="SPOT MARKET TOTAL" value={money(cost?.spot_total_cost_usd)} loading={costQ.loading} />
              <ReadOut label="TIME-CHARTER TOTAL" value={money(cost?.time_charter_total_cost_usd)} loading={costQ.loading} />
            </div>
            {cost && (
              <>
                <div
                  className="rounded-md border px-4 py-3 text-[13px]"
                  style={{ borderColor: "#152736", background: "rgba(45,212,232,0.06)", color: "#B9D6E2" }}
                >
                  <span style={{ color: "#2DD4E8", fontWeight: 600 }}>
                    {cost.recommended_strategy === "TIME_CHARTER" ? "TIME CHARTER" : "SPOT"}
                  </span> has the lower estimated cost for this plan — a modeled difference of {money(cost.estimated_savings_usd)}.
                </div>
                <div className="text-[11px] leading-relaxed" style={{ color: "#7C93A3" }}>
                  This is not a guaranteed saving. The comparison uses forecast freight and a time-charter day-rate estimate only; it excludes bunker, port dues, taxes, and other voyage expenses.
                </div>
              </>
            )}
            {cost && (
              <ChartFrame title="TIME-CHARTER ASSUMPTIONS" height={90}>
                <div className="flex h-full items-center justify-around font-mono text-[12px]" style={{ color: "#7C93A3" }}>
                  <span>Rate: <span style={{ color: "#E7F1F7" }}>${Math.round(cost.time_charter_rate_usd_per_day).toLocaleString()}/day</span></span>
                  <span>Days total: <span style={{ color: "#E7F1F7" }}>{cost.time_charter_total_days}</span></span>
                  <span>Voyages: <span style={{ color: "#E7F1F7" }}>{voyages}</span></span>
                </div>
              </ChartFrame>
            )}
          </div>
        )}

        {section === "planner" && (
          <div className="flex flex-col gap-5">
            <div className="text-lg font-semibold">Multi-Voyage Planner</div>
            <div className="text-[11px] leading-relaxed" style={{ color: "#7C93A3" }}>
              Forecast freight charges only, with an assumed COA volume discount; excludes bunker, port dues, taxes, and other voyage expenses.
            </div>
            {voyagePlanQ.error && <ErrorNote message={voyagePlanQ.error} />}
            <div className="grid grid-cols-2 gap-3">
              <ReadOut label="TOTAL PLAN COST" value={money(voyagePlan?.total_plan_cost_usd)} loading={voyagePlanQ.loading} />
              <ReadOut
                label="CHEAPEST VOYAGE MONTH"
                value={voyagePlan ? `${voyagePlan.cheapest_voyage_month} · ${rateFmt(voyagePlan.cheapest_voyage_rate_usd_per_mt)}` : "—"}
                accent="#34D399"
                loading={voyagePlanQ.loading}
              />
            </div>
            {voyagePlan && (
              <div className="overflow-hidden rounded-md border" style={{ borderColor: "#1C3548" }}>
                <table className="w-full text-left text-[12px]">
                  <thead>
                    <tr style={{ background: "#0A1620", color: "#5E7A8C" }}>
                      {["Voyage", "Month", "Spot Rate", "COA Rate", "Cargo (MT)", "Voyage Cost", "Timing"].map((h) => (
                        <th key={h} className="px-3 py-2 font-normal tracking-wide">{h}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {voyagePlan.voyage_plan.map((r) => (
                      <tr key={r.voyage_no} style={{ borderTop: "1px solid #152736" }}>
                        <td className="px-3 py-2 font-mono">{r.voyage_no}</td>
                        <td className="px-3 py-2">{r.month}</td>
                        <td className="px-3 py-2 font-mono">{rateFmt(r.forecast_spot_rate_usd_per_mt)}</td>
                        <td className="px-3 py-2 font-mono">{rateFmt(r.coa_rate_usd_per_mt)}</td>
                        <td className="px-3 py-2 font-mono">{r.cargo_qty_mt.toLocaleString()}</td>
                        <td className="px-3 py-2 font-mono" style={{ color: r.timing_cue === "FAVOURABLE MONTH" ? "#34D399" : "#E7F1F7" }}>
                          {money(r.voyage_freight_cost_usd)}
                        </td>
                        <td className="px-3 py-2 text-[11px]" style={{ color: r.timing_cue === "FAVOURABLE MONTH" ? "#34D399" : "#F0A93B" }}>
                          {r.timing_cue}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}

        {section === "market" && (
          <div className="flex flex-col gap-5">
            <div className="text-lg font-semibold">Market Overview</div>

            {allSignalsQ.error && <ErrorNote message={allSignalsQ.error} />}
            <div className="overflow-hidden rounded-md border" style={{ borderColor: "#1C3548" }}>
              <table className="w-full text-left text-[12px]">
                <thead>
                  <tr style={{ background: "#0A1620", color: "#5E7A8C" }}>
                    {["Route", "Cargo", "Signal", "Forecast Trend"].map((h) => (
                      <th key={h} className="px-3 py-2 font-normal tracking-wide">{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {allSignalsQ.loading && (
                    <tr><td colSpan={4} className="px-3 py-4 text-center" style={{ color: "#5E7A8C" }}>Loading signals for all routes…</td></tr>
                  )}
                  {(allSignalsQ.data?.signals || []).map((r) => (
                    <tr key={r.route_id} style={{ borderTop: "1px solid #152736" }}>
                      <td className="px-3 py-2">{r.origin} → {r.destination}</td>
                      <td className="px-3 py-2" style={{ color: "#7C93A3" }}>{r.cargo}</td>
                      <td className="px-3 py-2"><SignalBadge signal={r.signal} tone={toneForSignal(r.signal)} /></td>
                      <td className="px-3 py-2 font-mono" style={{ color: r.forecast_trend_pct > 0 ? "#F0625F" : "#34D399" }}>
                        {r.forecast_trend_pct > 0 ? "+" : ""}{r.forecast_trend_pct.toFixed(1)}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="grid grid-cols-3 gap-3">
              {["FIX NOW", "MONITOR", "WAIT"].map((k) => {
                const count = (allSignalsQ.data?.signals || []).filter((s) => s.signal === k).length;
                const color = k === "FIX NOW" ? "#34D399" : k === "WAIT" ? "#F0625F" : "#F0A93B";
                return <ReadOut key={k} label={`${k} ROUTES`} value={count} accent={color} loading={allSignalsQ.loading} />;
              })}
            </div>

            <ChartFrame title="BALTIC DRY INDEX — 24M" loading={globalMarketQ.loading} error={globalMarketQ.error}>
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={globalMarketQ.data?.series || []} margin={{ top: 10, right: 10, left: 0, bottom: 0 }}>
                  <CartesianGrid stroke="#152736" vertical={false} />
                  <XAxis dataKey="month" tick={{ fill: "#5E7A8C", fontSize: 10 }} axisLine={{ stroke: "#1C3548" }} tickLine={false} interval={2} />
                  <YAxis tick={{ fill: "#5E7A8C", fontSize: 11 }} axisLine={{ stroke: "#1C3548" }} tickLine={false} width={44} />
                  <Tooltip contentStyle={{ background: "#0A1620", border: "1px solid #1C3548", fontSize: 12 }} labelStyle={{ color: "#7C93A3" }} />
                  <Line dataKey="bdi" stroke="#2DD4E8" strokeWidth={2} dot={false} />
                </ComposedChart>
              </ResponsiveContainer>
            </ChartFrame>

            <div className="grid grid-cols-2 gap-4">
              <ChartFrame title="CAPESIZE BENCHMARK (USD/DAY)" height={220} loading={globalMarketQ.loading} error={globalMarketQ.error}>
                <ResponsiveContainer width="100%" height="100%">
                  <ComposedChart data={globalMarketQ.data?.series || []} margin={{ top: 10, right: 10, left: 0, bottom: 0 }}>
                    <CartesianGrid stroke="#152736" vertical={false} />
                    <XAxis dataKey="month" tick={{ fill: "#5E7A8C", fontSize: 10 }} axisLine={{ stroke: "#1C3548" }} tickLine={false} interval={3} />
                    <YAxis tick={{ fill: "#5E7A8C", fontSize: 11 }} axisLine={{ stroke: "#1C3548" }} tickLine={false} width={44} />
                    <Tooltip contentStyle={{ background: "#0A1620", border: "1px solid #1C3548", fontSize: 12 }} labelStyle={{ color: "#7C93A3" }} />
                    <Line dataKey="capesize" stroke="#F0A93B" strokeWidth={2} dot={false} />
                  </ComposedChart>
                </ResponsiveContainer>
              </ChartFrame>
              <ChartFrame title="BUNKER FUEL PRICE (USD/MT)" height={220} loading={globalMarketQ.loading} error={globalMarketQ.error}>
                <ResponsiveContainer width="100%" height="100%">
                  <ComposedChart data={globalMarketQ.data?.series || []} margin={{ top: 10, right: 10, left: 0, bottom: 0 }}>
                    <CartesianGrid stroke="#152736" vertical={false} />
                    <XAxis dataKey="month" tick={{ fill: "#5E7A8C", fontSize: 10 }} axisLine={{ stroke: "#1C3548" }} tickLine={false} interval={3} />
                    <YAxis tick={{ fill: "#5E7A8C", fontSize: 11 }} axisLine={{ stroke: "#1C3548" }} tickLine={false} width={44} />
                    <Tooltip contentStyle={{ background: "#0A1620", border: "1px solid #1C3548", fontSize: 12 }} labelStyle={{ color: "#7C93A3" }} />
                    <Line dataKey="bunker" stroke="#F0625F" strokeWidth={2} dot={false} />
                  </ComposedChart>
                </ResponsiveContainer>
              </ChartFrame>
            </div>
          </div>
        )}

        {section === "routes" && (
          <div className="flex flex-col gap-5">
            <div>
              <div className="text-lg font-semibold">Route Suggestions</div>
              <div className="mt-1 text-[12px]" style={{ color: "#7C93A3" }}>
                Routes ranked by the current forecast signal and the clearest next action.
              </div>
            </div>

            {allSignalsQ.loading && (
              <div className="flex items-center gap-2 text-[13px]" style={{ color: "#5E7A8C" }}>
                <Loader2 size={16} className="animate-spin" /> Ranking routes…
              </div>
            )}
            {allSignalsQ.error && <ErrorNote message={allSignalsQ.error} />}

            <div className="grid gap-3">
              {routeSuggestions.map((r, index) => (
                <div key={r.route_id} className="rounded-md border p-4" style={{ borderColor: index === 0 ? "#28516A" : "#1C3548", background: "#0A1620" }}>
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div>
                      <div className="flex items-center gap-2 text-[14px] font-medium">
                        <span className="font-mono text-[11px]" style={{ color: "#5E7A8C" }}>0{index + 1}</span>
                        {r.origin} <Waves size={13} color="#2DD4E8" /> {r.destination}
                      </div>
                      <div className="mt-1 text-[11px]" style={{ color: "#7C93A3" }}>
                        {r.cargo} · Forecast change {r.forecast_trend_pct > 0 ? "+" : ""}{r.forecast_trend_pct.toFixed(1)}%
                      </div>
                    </div>
                    <SignalBadge signal={r.signal} tone={toneForSignal(r.signal)} />
                  </div>
                  <div className="mt-3 flex items-center justify-between gap-3 border-t pt-3 text-[12px]" style={{ borderColor: "#152736", color: "#B9D6E2" }}>
                    <span>{r.reason}</span>
                    <button
                      type="button"
                      onClick={() => {
                        setRouteId(r.route_id);
                        const rt = meta.routes.find((x) => x.id === r.route_id);
                        setVesselClass(rt.standard_vessel_class);
                        const port = findPortForRoute(rt, meta.ports);
                        if (port) setPortName(port.name);
                        setSection("dashboard");
                      }}
                      className="shrink-0 rounded-md border px-2.5 py-1.5 text-[11px]"
                      style={{ borderColor: "#1C5265", color: "#2DD4E8" }}
                    >
                      Use route
                    </button>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {section === "cargo" && (
          <div className="flex flex-col gap-5">
            <div>
              <div className="text-lg font-semibold">Cargo Categories</div>
              <div className="mt-1 text-[12px]" style={{ color: "#7C93A3" }}>
                Commodities carried on the available trade routes.
              </div>
            </div>

            <div className="grid gap-3 md:grid-cols-3">
              {cargoGroups.map(([category, categoryRoutes]) => (
                <div key={category} className="rounded-md border p-4" style={{ borderColor: "#1C3548", background: "#0A1620" }}>
                  <div className="flex items-center gap-2 text-[14px] font-medium">
                    <PackageSearch size={15} color="#2DD4E8" />
                    {category}
                  </div>
                  <div className="mt-2 text-[11px] leading-relaxed" style={{ color: "#7C93A3" }}>
                    {categoryRoutes.length} route{categoryRoutes.length === 1 ? "" : "s"}
                  </div>
                  <div className="mt-3 space-y-2 border-t pt-3 text-[11px]" style={{ borderColor: "#152736" }}>
                    {categoryRoutes.map((r) => (
                      <button
                        key={r.id}
                        type="button"
                        onClick={() => {
                          setRouteId(r.id);
                          setVesselClass(r.standard_vessel_class);
                          const port = findPortForRoute(r, meta.ports);
                          if (port) setPortName(port.name);
                          setSection("dashboard");
                        }}
                        className="flex w-full items-center justify-between text-left"
                        style={{ color: "#B9D6E2" }}
                      >
                        <span>{r.origin} → {r.destination}</span>
                        <ChevronRight size={13} color="#5E7A8C" />
                      </button>
                    ))}
                  </div>
                  <button
                    type="button"
                    onClick={() => openCargoWhatIf(categoryRoutes[0].id)}
                    className="mt-4 w-full rounded-md border px-2.5 py-2 text-[11px]"
                    style={{ borderColor: "#1C5265", color: "#2DD4E8" }}
                  >
                    Test {category} scenario
                  </button>
                </div>
              ))}
            </div>
          </div>
        )}

        {section === "ships" && (
          <div className="flex flex-col gap-5">
            <div>
              <div className="text-lg font-semibold">Ship Suggestions</div>
              <div className="mt-1 text-[12px]" style={{ color: "#7C93A3" }}>
                Vessel fit ranked against the selected port's draft limit and operating profile.
              </div>
            </div>

            <div className="max-w-sm">
              <div className="mb-1 text-[10px] tracking-wide" style={{ color: "#5E7A8C" }}>SELECT PORT</div>
              <select
                value={portName || ""}
                onChange={(e) => setPortName(e.target.value)}
                className="w-full rounded-md border px-2.5 py-2 text-[13px]"
                style={{ borderColor: "#1C3548", background: "#0A1620", color: "#E7F1F7" }}
              >
                {meta.ports.map((p) => <option key={p.name}>{p.name}</option>)}
              </select>
            </div>

            {portVesselMatrixQ.loading && (
              <div className="flex items-center gap-2 text-[13px]" style={{ color: "#5E7A8C" }}>
                <Loader2 size={16} className="animate-spin" /> Checking every vessel class…
              </div>
            )}
            {portVesselMatrixQ.error && <ErrorNote message={portVesselMatrixQ.error} />}

            {shipSuggestions.length > 0 && (
              <>
                <div className="rounded-md border px-4 py-3 text-[12px]" style={{ borderColor: "#1C3548", background: "#0A1620", color: "#B9D6E2" }}>
                  <span style={{ color: "#2DD4E8", fontWeight: 600 }}>{shipSuggestions[0].port_name}</span> congestion risk is{" "}
                  {shipSuggestions[0].congestion_risk_level} (score {shipSuggestions[0].congestion_risk_score}/100).
                </div>

                <div className="grid gap-3 md:grid-cols-2">
                  {shipSuggestions.map((s, index) => (
                    <div key={s.vessel_class} className="rounded-md border p-4" style={{ borderColor: s.is_compatible ? "#2C6E58" : "#7A3634", background: "#0A1620" }}>
                      <div className="flex items-start justify-between gap-3">
                        <div>
                          <div className="flex items-center gap-2 text-[14px] font-medium">
                            <Ship size={15} color={s.is_compatible ? "#34D399" : "#F0625F"} />
                            {s.vessel_class}
                          </div>
                        </div>
                        <span className="font-mono text-[10px]" style={{ color: s.is_compatible ? "#34D399" : "#F0625F" }}>
                          {s.is_compatible ? (index === 0 ? "BEST FIT" : "COMPATIBLE") : "NOT COMPATIBLE"}
                        </span>
                      </div>
                      <div className="mt-3 border-t pt-3 text-[11px]" style={{ borderColor: "#152736", color: "#B9D6E2" }}>
                        {s.is_compatible
                          ? `Can safely call at ${s.port_name}.`
                          : `Cannot safely call at ${s.port_name}: ${incompatibilityReason(s)}.`}
                      </div>
                      <button
                        type="button"
                        disabled={!s.is_compatible}
                        onClick={() => {
                          setVesselClass(s.vessel_class);
                          setSection("vessel");
                        }}
                        className="mt-3 w-full rounded-md border px-2.5 py-2 text-[11px] disabled:cursor-not-allowed disabled:opacity-40"
                        style={{ borderColor: s.is_compatible ? "#1C5265" : "#3A2528", color: s.is_compatible ? "#2DD4E8" : "#8A6264" }}
                      >
                        Use {s.vessel_class}
                      </button>
                    </div>
                  ))}
                </div>
              </>
            )}
          </div>
        )}

        <div className="mt-8 flex items-center gap-2 border-t pt-3 text-[11px]" style={{ borderColor: "#152736", color: "#4C6577" }}>
          <Radio size={11} />
          Maritime AI — freight forecasting, vessel-port compatibility, market signals and charter cost optimization.
        </div>
      </main>
    </div>
  );
}
