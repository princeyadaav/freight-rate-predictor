import React, { useState, useEffect, useMemo, useRef } from "react";
import {
  ComposedChart, Area, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, BarChart, Bar, Cell,
} from "recharts";
import {
  Anchor, Ship, TrendingUp, TrendingDown, Minus, Radio, Gauge,
  Compass, PackageSearch, CalendarRange, Globe2, CircleDot,
  ChevronRight, AlertTriangle, Waves, SlidersHorizontal, X, RotateCcw, Route,
} from "lucide-react";

/* ------------------------------------------------------------------ */
/* Mock data layer — stands in for the Python src/ modules             */
/* (data_loader, forecasting, market_signal, optimizer, ...)           */
/* ------------------------------------------------------------------ */

const ROUTES = [
  { id: "R1", origin: "Paradip", destination: "Qingdao", cargo: "Iron Ore" },
  { id: "R2", origin: "Haldia", destination: "Rotterdam", cargo: "Coal" },
  { id: "R3", origin: "Visakhapatnam", destination: "Fangcheng", cargo: "Iron Ore" },
  { id: "R4", origin: "Krishnapatnam", destination: "Busan", cargo: "Coal" },
  { id: "R5", origin: "Chennai", destination: "Singapore", cargo: "Bauxite" },
];

const VESSEL_SPECS = {
  Handysize: { dwt: 35000, draft: 10.2, loa: 180 },
  Supramax: { dwt: 58000, draft: 12.0, loa: 190 },
  Panamax: { dwt: 82000, draft: 13.8, loa: 225 },
  Capesize: { dwt: 180000, draft: 18.0, loa: 292 },
};

const PORTS = [
  { name: "Paradip", maxDraft: 18.5, berths: 6, discharge: 22000, congestion: 34 },
  { name: "Qingdao", maxDraft: 20.0, berths: 9, discharge: 31000, congestion: 21 },
  { name: "Haldia", maxDraft: 8.5, berths: 4, discharge: 9000, congestion: 61 },
  { name: "Rotterdam", maxDraft: 22.5, berths: 11, discharge: 38000, congestion: 18 },
  { name: "Visakhapatnam", maxDraft: 17.0, berths: 5, discharge: 19000, congestion: 44 },
];

const CARGO_TYPES = [...new Set(ROUTES.map((route) => route.cargo))];

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

function seeded(seed) {
  let s = seed;
  return () => {
    s = (s * 16807) % 2147483647;
    return (s - 1) / 2147483646;
  };
}

function buildRouteSeries(routeId) {
  const rand = seeded(routeId.charCodeAt(1) * 97 + 13);
  const base = 24 + rand() * 14;
  const hist = [];
  let level = base;
  for (let i = 0; i < 18; i++) {
    level += (rand() - 0.48) * 1.6;
    level = Math.max(9, level);
    hist.push({ month: `M-${18 - i}`, rate: +level.toFixed(2) });
  }
  const forecast = [];
  let f = level;
  const drift = (rand() - 0.5) * 0.9;
  for (let i = 1; i <= 6; i++) {
    f = Math.max(9, f + drift + (rand() - 0.5) * 1.1);
    const band = 1.4 + i * 0.5;
    forecast.push({
      month: MONTHS[i % 12],
      forecast: +f.toFixed(2),
      low: +(f - band).toFixed(2),
      high: +(f + band).toFixed(2),
    });
  }
  const probUp = Math.round(35 + rand() * 45);
  return { hist, forecast, current: hist[hist.length - 1].rate, probUp };
}

function signalFor(routeId, forecast, current) {
  const end = forecast[forecast.length - 1].forecast;
  const delta = ((end - current) / current) * 100;
  if (delta > 3) return { signal: "WAIT", tone: "red", delta };
  if (delta < -3) return { signal: "FIX NOW", tone: "green", delta };
  return { signal: "MONITOR", tone: "amber", delta };
}

const GLOBAL_SERIES = (() => {
  const rand = seeded(4021);
  let bdi = 1450, cape = 21000, bunker = 560;
  return Array.from({ length: 24 }).map((_, i) => {
    bdi += (rand() - 0.5) * 90;
    cape += (rand() - 0.5) * 1400;
    bunker += (rand() - 0.5) * 14;
    return {
      month: `M-${24 - i}`,
      bdi: Math.round(bdi),
      cape: Math.round(cape),
      bunker: Math.round(bunker),
    };
  });
})();

/* ------------------------------------------------------------------ */
/* Small presentational primitives                                     */
/* ------------------------------------------------------------------ */

const money = (v) => `$${Math.round(v).toLocaleString()}`;
const rateFmt = (v) => `$${v.toFixed(2)}/MT`;

function ReadOut({ label, value, sub, accent }) {
  return (
    <div
      className="rounded-md border px-4 py-3"
      style={{ borderColor: "#1C3548", background: "#0A1620" }}
    >
      <div className="text-[11px] tracking-wide" style={{ color: "#5E7A8C" }}>{label}</div>
      <div
        className="mt-1.5 font-mono text-lg"
        style={{ color: accent || "#E7F1F7" }}
      >
        {value}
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
  const s = map[tone];
  const Icon = s.icon;
  return (
    <div
      className="flex items-center gap-2 rounded-md border px-3 py-1.5 font-mono text-sm"
      style={{ background: s.bg, borderColor: s.border, color: s.text }}
    >
      <Icon size={14} strokeWidth={2.5} />
      {signal}
    </div>
  );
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

function ChartFrame({ title, children, height = 260 }) {
  return (
    <div className="chart-frame rounded-md border" style={{ borderColor: "#1C3548", background: "#0A1620" }}>
      <div
        className="border-b px-4 py-2.5 text-[12px] tracking-wide"
        style={{ borderColor: "#152736", color: "#7C93A3" }}
      >
        {title}
      </div>
      <div style={{ height }} className="p-2">
        {children}
      </div>
    </div>
  );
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
  const [routeId, setRouteId] = useState("R1");
  const [cargoType, setCargoType] = useState("Iron Ore");
  const [cargo, setCargo] = useState(75000);
  const [voyages, setVoyages] = useState(4);
  const [vesselClass, setVesselClass] = useState("Panamax");
  const [portName, setPortName] = useState("Paradip");
  const [companyFilter, setCompanyFilter] = useState("Any");
  const [clock, setClock] = useState(new Date());
  const [jitter, setJitter] = useState(0);
  // What If state stays separate from the live dashboard until the user applies it.
  const [whatIfOpen, setWhatIfOpen] = useState(false);
  const [whatIfDraft, setWhatIfDraft] = useState({
    routeId: "R1",
    cargoType: "Iron Ore",
    cargo: 75000,
    vesselClass: "Panamax",
    voyages: 4,
  });
  const tickRef = useRef(seeded(routeId.length + 7));

  useEffect(() => {
    const t = setInterval(() => {
      setClock(new Date());
      setJitter((j) => {
        const r = tickRef.current();
        return +(j + (r - 0.5) * 0.06).toFixed(3);
      });
    }, 2500);
    return () => clearInterval(t);
  }, []);

  const route = ROUTES.find((r) => r.id === routeId);
  const series = useMemo(() => buildRouteSeries(routeId), [routeId]);
  const liveCurrent = +(series.current + jitter).toFixed(2);
  const sig = signalFor(routeId, series.forecast, liveCurrent);

  const combinedChart = useMemo(
    () => [
      ...series.hist.slice(-8).map((h) => ({ x: h.month, historical: h.rate })),
      ...series.forecast.map((f) => ({
        x: f.month, forecast: f.forecast, band: [f.low, f.high],
      })),
    ],
    [series]
  );

  const vessel = VESSEL_SPECS[vesselClass];
  const port = PORTS.find((p) => p.name === portName) || PORTS[0];
  const compatible = vessel.draft <= port.maxDraft;

  const spotTotal = cargo * voyages * liveCurrent;
  const tcRatePerDay = 12000 + (vessel.dwt / 1000) * 55;
  const daysPerVoyage = 14 + Math.round(vessel.dwt / 12000);
  const tcTotal = tcRatePerDay * daysPerVoyage * voyages;
  const cheaper = spotTotal < tcTotal ? "SPOT" : "TIME CHARTER";
  const savings = Math.abs(spotTotal - tcTotal);

  // Reuse the dashboard forecasting, signal, compatibility, and charter formulas
  // for a draft scenario without mutating any main dashboard selection.
  const whatIfAnalysis = useMemo(() => {
    const scenarioRoute = ROUTES.find((r) => r.id === whatIfDraft.routeId) || ROUTES[0];
    const scenarioSeries = buildRouteSeries(scenarioRoute.id);
    const scenarioCurrent = scenarioSeries.current;
    const scenarioSignal = signalFor(scenarioRoute.id, scenarioSeries.forecast, scenarioCurrent);
    const scenarioVessel = VESSEL_SPECS[whatIfDraft.vesselClass];
    const scenarioPort = PORTS.find((p) => p.name === scenarioRoute.origin) || PORTS[0];
    const scenarioCompatible = scenarioVessel.draft <= scenarioPort.maxDraft;
    const scenarioSpotTotal = whatIfDraft.cargo * whatIfDraft.voyages * scenarioCurrent;
    const scenarioTcRatePerDay = 12000 + (scenarioVessel.dwt / 1000) * 55;
    const scenarioDaysPerVoyage = 14 + Math.round(scenarioVessel.dwt / 12000);
    const scenarioTcTotal = scenarioTcRatePerDay * scenarioDaysPerVoyage * whatIfDraft.voyages;
    const scenarioCheaper = scenarioSpotTotal < scenarioTcTotal ? "SPOT" : "TIME CHARTER";

    return {
      route: scenarioRoute,
      series: scenarioSeries,
      current: scenarioCurrent,
      forecastRate: scenarioSeries.forecast[5].forecast,
      signal: scenarioSignal,
      vessel: whatIfDraft.vesselClass,
      compatible: scenarioCompatible,
      port: scenarioPort,
      spotTotal: scenarioSpotTotal,
      tcTotal: scenarioTcTotal,
      cheaper: scenarioCheaper,
      savings: Math.abs(scenarioSpotTotal - scenarioTcTotal),
    };
  }, [whatIfDraft]);

  // Turn the scenario outputs into a practical next step for the charterer.
  const whatIfRecommendation = useMemo(() => {
    if (!whatIfAnalysis.compatible) {
      return `Do not proceed with ${whatIfAnalysis.vessel} at ${whatIfAnalysis.port.name}. Choose a vessel with a draft within the port limit or reassess the route before fixing.`;
    }

    const timingAdvice = whatIfAnalysis.signal.signal === "FIX NOW"
      ? "Fix now while the forecast supports a lower rate."
      : whatIfAnalysis.signal.signal === "WAIT"
      ? "Wait before fixing and keep the rate under review."
      : "Monitor the market and avoid making a timing decision on a weak signal.";
    const charterAdvice = `${whatIfAnalysis.cheaper} is estimated cheaper by ${money(whatIfAnalysis.savings)} for this plan.`;
    return `${timingAdvice} ${charterAdvice}`;
  }, [whatIfAnalysis]);

  const openWhatIf = () => {
    setWhatIfDraft({ routeId, cargoType, cargo, vesselClass, voyages });
    setWhatIfOpen(true);
  };

  const openCargoWhatIf = (category) => {
    setWhatIfDraft({ routeId, cargoType: category, cargo, vesselClass, voyages });
    setWhatIfOpen(true);
  };

  const resetWhatIf = () => {
    setWhatIfDraft({ routeId, cargoType, cargo, vesselClass, voyages });
  };

  const applyWhatIf = () => {
    setRouteId(whatIfDraft.routeId);
    setCargoType(whatIfDraft.cargoType);
    setCargo(whatIfDraft.cargo);
    setVoyages(whatIfDraft.voyages);
    setVesselClass(whatIfDraft.vesselClass);
    setWhatIfOpen(false);
  };

  const planRows = Array.from({ length: voyages }).map((_, i) => {
    const f = series.forecast[i % series.forecast.length];
    return {
      voyage: i + 1,
      month: f.month,
      rate: f.forecast,
      cost: f.forecast * cargo,
    };
  });
  const cheapestRow = planRows.reduce((a, b) => (b.cost < a.cost ? b : a), planRows[0]);

  const allSignals = ROUTES.map((r) => {
    const s = buildRouteSeries(r.id);
    return { ...r, ...signalFor(r.id, s.forecast, s.current) };
  });
  const counts = ["FIX NOW", "MONITOR", "WAIT"].map((k) => ({
    name: k,
    value: allSignals.filter((s) => s.signal === k).length,
    color: k === "FIX NOW" ? "#34D399" : k === "WAIT" ? "#F0625F" : "#F0A93B",
  }));

  // Rank existing routes by the clearest timing opportunity for quick selection.
  const routeSuggestions = [...allSignals]
    .sort((a, b) => {
      const priority = { "FIX NOW": 0, MONITOR: 1, WAIT: 2 };
      return priority[a.signal] - priority[b.signal] || a.delta - b.delta;
    })
    .map((suggestedRoute) => ({
      ...suggestedRoute,
      reason: suggestedRoute.signal === "FIX NOW"
        ? "Rates are forecast to ease; consider fixing now."
        : suggestedRoute.signal === "WAIT"
        ? "Rates are forecast to rise; wait for a better fixing window."
        : "The forecast is broadly flat; monitor before committing.",
    }));

  // Rank vessel classes for the selected port, putting safe calls ahead of
  // vessels whose draft exceeds the port limit.
  const shipSuggestions = Object.entries(VESSEL_SPECS)
    .map(([shipClass, specs]) => ({
      shipClass,
      ...specs,
      compatible: specs.draft <= port.maxDraft,
    }))
    .sort((a, b) => Number(b.compatible) - Number(a.compatible) || b.dwt - a.dwt);

  return (
    <div
      className="maritime-theme flex h-full min-h-[720px] w-full font-sans"
      style={{ background: "#050B12", color: "#E7F1F7" }}
    >
      {/* ---------------- LEFT PANEL ---------------- */}
      <aside
        className="flex w-[290px] shrink-0 flex-col border-r px-4 py-5"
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
          <CircleDot size={11} color="#34D399" className="animate-pulse" />
          LIVE · {clock.toLocaleTimeString()}
        </div>

        <div className="mb-1 text-[10px] tracking-wide" style={{ color: "#5E7A8C" }}>
          TRADE ROUTE
        </div>
        <select
          value={routeId}
          onChange={(e) => {
            const nextRouteId = e.target.value;
            setRouteId(nextRouteId);
            setCargoType(ROUTES.find((r) => r.id === nextRouteId)?.cargo || CARGO_TYPES[0]);
          }}
          className="mb-3 w-full rounded-md border px-2.5 py-2 text-[13px] outline-none"
          style={{ borderColor: "#1C3548", background: "#0A1620", color: "#E7F1F7" }}
        >
          {ROUTES.map((r) => (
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
          onChange={(e) => setCargo(+e.target.value)}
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
          max={12}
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
          Prototype freight intelligence terminal for East Coast India dry-bulk chartering. Figures on this screen are simulated for demonstration.
        </div>
      </aside>

      {whatIfOpen && (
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
                  Test alternate charter assumptions without changing the live dashboard.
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
                  onChange={(e) => setWhatIfDraft((draft) => ({ ...draft, routeId: e.target.value }))}
                  className="mt-1 w-full rounded-md border px-2.5 py-2 text-[12px] outline-none"
                  style={{ borderColor: "#1C3548", background: "#0A1620", color: "#E7F1F7" }}
                >
                  {ROUTES.map((r) => <option key={r.id} value={r.id}>{r.origin} → {r.destination}</option>)}
                </select>
              </label>
              <label className="text-[10px] tracking-wide" style={{ color: "#5E7A8C" }}>
                CARGO CATEGORY
                <select
                  value={whatIfDraft.cargoType}
                  onChange={(e) => setWhatIfDraft((draft) => ({ ...draft, cargoType: e.target.value }))}
                  className="mt-1 w-full rounded-md border px-2.5 py-2 text-[12px] outline-none"
                  style={{ borderColor: "#1C3548", background: "#0A1620", color: "#E7F1F7" }}
                >
                  {CARGO_TYPES.map((type) => <option key={type}>{type}</option>)}
                </select>
              </label>
              <label className="text-[10px] tracking-wide" style={{ color: "#5E7A8C" }}>
                VESSEL CLASS
                <select
                  value={whatIfDraft.vesselClass}
                  onChange={(e) => setWhatIfDraft((draft) => ({ ...draft, vesselClass: e.target.value }))}
                  className="mt-1 w-full rounded-md border px-2.5 py-2 text-[12px] outline-none"
                  style={{ borderColor: "#1C3548", background: "#0A1620", color: "#E7F1F7" }}
                >
                  {Object.keys(VESSEL_SPECS).map((vesselName) => <option key={vesselName}>{vesselName}</option>)}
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
                  onChange={(e) => setWhatIfDraft((draft) => ({ ...draft, cargo: Math.max(10000, Number(e.target.value) || 10000) }))}
                  className="mt-1 w-full rounded-md border px-2.5 py-2 font-mono text-[12px] outline-none"
                  style={{ borderColor: "#1C3548", background: "#0A1620", color: "#E7F1F7" }}
                />
              </label>
              <label className="text-[10px] tracking-wide" style={{ color: "#5E7A8C" }}>
                VOYAGES
                <input
                  type="number"
                  min={1}
                  max={12}
                  value={whatIfDraft.voyages}
                  onChange={(e) => setWhatIfDraft((draft) => ({ ...draft, voyages: Math.min(12, Math.max(1, Number(e.target.value) || 1)) }))}
                  className="mt-1 w-full rounded-md border px-2.5 py-2 font-mono text-[12px] outline-none"
                  style={{ borderColor: "#1C3548", background: "#0A1620", color: "#E7F1F7" }}
                />
              </label>
            </div>

            <div className="mt-4 rounded-md border p-3" style={{ borderColor: "#1C3548", background: "#0A1620" }}>
              <div className="mb-2 text-[10px] tracking-wide" style={{ color: "#5E7A8C" }}>CURRENT SCENARIO <span style={{ color: "#2DD4E8" }}>VS.</span> WHAT-IF SCENARIO</div>
              <div className="grid grid-cols-2 gap-3 text-[11px]">
                <div>
                  <div className="mb-1 font-mono" style={{ color: "#7C93A3" }}>CURRENT</div>
                  <div>{route.origin} → {route.destination}</div>
                  <div style={{ color: "#B9D6E2" }}>{cargoType} · {cargo.toLocaleString()} MT</div>
                  <div style={{ color: "#B9D6E2" }}>{vesselClass} · {voyages} voyages</div>
                </div>
                <div>
                  <div className="mb-1 font-mono" style={{ color: "#2DD4E8" }}>WHAT IF</div>
                  <div>{whatIfAnalysis.route.origin} → {whatIfAnalysis.route.destination}</div>
                  <div style={{ color: "#B9D6E2" }}>{whatIfDraft.cargoType} · {whatIfDraft.cargo.toLocaleString()} MT</div>
                  <div style={{ color: "#B9D6E2" }}>{whatIfDraft.vesselClass} · {whatIfDraft.voyages} voyages</div>
                </div>
              </div>
            </div>

            <div className="mt-3 grid grid-cols-2 gap-2">
              <ReadOut label="FORECAST FREIGHT RATE" value={rateFmt(whatIfAnalysis.forecastRate)} accent="#2DD4E8" />
              <div className="rounded-md border px-4 py-3" style={{ borderColor: "#1C3548", background: "#0A1620" }}>
                <div className="text-[11px] tracking-wide" style={{ color: "#5E7A8C" }}>MARKET SIGNAL</div>
                <div className="mt-2"><SignalBadge signal={whatIfAnalysis.signal.signal} tone={whatIfAnalysis.signal.tone} /></div>
              </div>
              <ReadOut label="RECOMMENDED VESSEL" value={whatIfAnalysis.vessel} sub={whatIfAnalysis.compatible ? `Compatible with ${whatIfAnalysis.port.name}` : `Draft exceeds ${whatIfAnalysis.port.name} limit`} accent={whatIfAnalysis.compatible ? "#34D399" : "#F0625F"} />
              <ReadOut label="ESTIMATED SAVINGS" value={money(whatIfAnalysis.savings)} accent="#34D399" />
              <ReadOut label="SPOT MARKET TOTAL" value={money(whatIfAnalysis.spotTotal)} />
              <ReadOut label="TIME-CHARTER TOTAL" value={money(whatIfAnalysis.tcTotal)} />
            </div>
            <div className="mt-2 rounded-md border px-3 py-2 text-[12px]" style={{ borderColor: "#28516A", background: "rgba(45,212,232,0.06)", color: "#B9D6E2" }}>
              <span style={{ color: "#2DD4E8", fontWeight: 600 }}>{whatIfAnalysis.cheaper}</span> is estimated cheaper for the What If plan.
            </div>
            <div className="rounded-md border px-3 py-2.5 text-[12px] leading-relaxed" style={{ borderColor: whatIfAnalysis.compatible ? "#2C6E58" : "#7A3634", background: whatIfAnalysis.compatible ? "rgba(52,211,153,0.08)" : "rgba(240,98,95,0.08)", color: "#D6E7ED" }}>
              <div className="mb-1 text-[10px] font-semibold tracking-wide" style={{ color: whatIfAnalysis.compatible ? "#34D399" : "#F0625F" }}>WHAT SHOULD YOU DO?</div>
              {whatIfRecommendation}
            </div>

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
            <div className="text-[15px] font-medium">{cargoType}</div>
          </div>
        </div>

        {section === "dashboard" && (
          <div className="flex flex-col gap-5">
            <div className="flex items-center justify-between">
              <div>
                <div className="text-lg font-semibold">Decision Dashboard</div>
                <div className="text-[12px]" style={{ color: "#7C93A3" }}>
                  Live signal for the selected voyage.
                </div>
              </div>
              <SignalBadge signal={sig.signal} tone={sig.tone} />
            </div>

            <div className="grid grid-cols-4 gap-3">
              <ReadOut label="CURRENT RATE (LIVE)" value={rateFmt(liveCurrent)} accent="#2DD4E8" />
              <ReadOut label="6M FORECAST" value={rateFmt(series.forecast[5].forecast)} />
              <ReadOut label="RECOMMENDED VESSEL" value={vesselClass} />
              <ReadOut label="CHANCE RATE RISES" value={`${series.probUp + 40}%`} />
            </div>

            <ChartFrame title="FREIGHT OUTLOOK — HISTORICAL & 6-MONTH FORECAST">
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

            <div
              className="rounded-md border px-4 py-3 text-[13px] leading-relaxed"
              style={{ borderColor: "#152736", background: "rgba(45,212,232,0.05)", color: "#B9D6E2" }}
            >
              {sig.signal === "FIX NOW"
                ? `Forecast rates trend down ${Math.abs(sig.delta).toFixed(1)}% over the horizon — fixing now locks in today's rate before it likely falls further relative to the current print.`
                : sig.signal === "WAIT"
                ? `Forecast rates trend up ${sig.delta.toFixed(1)}% over the horizon — there's a case for waiting rather than fixing at today's rate.`
                : `Forecast rates are broadly flat (${sig.delta.toFixed(1)}%) over the horizon — no strong timing edge either way, so keep monitoring.`}
            </div>
          </div>
        )}

        {section === "forecast" && (
          <div className="flex flex-col gap-5">
            <div className="text-lg font-semibold">Freight Forecast</div>
            <ChartFrame title={`${route.origin} → ${route.destination} — 18M HISTORY + 6M FORECAST`} height={340}>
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
              <ReadOut label="LATEST SPOT RATE" value={rateFmt(series.hist[series.hist.length - 1].rate)} />
              <ReadOut label="FORECAST @ 6M" value={rateFmt(series.forecast[5].forecast)} />
              <ReadOut label="P(RATE RISES NEXT MONTH)" value={`${series.probUp}%`} />
            </div>
          </div>
        )}

        {section === "recommendation" && (
          <div className="flex flex-col gap-5">
            <div className="flex items-center justify-between">
              <div className="text-lg font-semibold">What should I do?</div>
              <SignalBadge signal={sig.signal} tone={sig.tone} />
            </div>
            <div className="grid grid-cols-4 gap-3">
              <ReadOut label="CURRENT RATE" value={rateFmt(liveCurrent)} />
              <ReadOut label="6M TRAILING AVG" value={rateFmt(series.hist.slice(-6).reduce((a, b) => a + b.rate, 0) / 6)} />
              <ReadOut label="12M TRAILING AVG" value={rateFmt(series.hist.reduce((a, b) => a + b.rate, 0) / series.hist.length)} />
              <ReadOut label="FORECAST @ 6M" value={rateFmt(series.forecast[5].forecast)} />
            </div>
            <div className="rounded-md border px-4 py-3 text-[13px] leading-relaxed" style={{ borderColor: "#152736", background: "#0A1620", color: "#B9D6E2" }}>
              {Math.abs(sig.delta) < 1
                ? "Freight is expected to stay relatively stable over the selected horizon."
                : `Freight is expected to move ${sig.delta > 0 ? "up" : "down"} about ${Math.abs(sig.delta).toFixed(1)}% over the selected horizon.`}
              {" "}Use this as a planning aid, not a guaranteed prediction.
            </div>
          </div>
        )}

        {section === "vessel" && (
          <div className="flex flex-col gap-5">
            <div className="text-lg font-semibold">Vessel & Port Compatibility</div>
            <div className="grid grid-cols-2 gap-4">
              <div>
                <div className="mb-1 text-[10px] tracking-wide" style={{ color: "#5E7A8C" }}>VESSEL CLASS</div>
                <select
                  value={vesselClass}
                  onChange={(e) => setVesselClass(e.target.value)}
                  className="w-full rounded-md border px-2.5 py-2 text-[13px]"
                  style={{ borderColor: "#1C3548", background: "#0A1620", color: "#E7F1F7" }}
                >
                  {Object.keys(VESSEL_SPECS).map((v) => <option key={v}>{v}</option>)}
                </select>
              </div>
              <div>
                <div className="mb-1 text-[10px] tracking-wide" style={{ color: "#5E7A8C" }}>DESTINATION PORT</div>
                <select
                  value={portName}
                  onChange={(e) => setPortName(e.target.value)}
                  className="w-full rounded-md border px-2.5 py-2 text-[13px]"
                  style={{ borderColor: "#1C3548", background: "#0A1620", color: "#E7F1F7" }}
                >
                  {PORTS.map((p) => <option key={p.name}>{p.name}</option>)}
                </select>
              </div>
            </div>

            <div
              className="rounded-md border px-4 py-3 text-[13px]"
              style={{
                borderColor: compatible ? "#2C6E58" : "#7A3634",
                background: compatible ? "rgba(52,211,153,0.08)" : "rgba(240,98,95,0.08)",
                color: compatible ? "#34D399" : "#F0625F",
              }}
            >
              {compatible
                ? `${vesselClass} can safely call at ${port.name} — vessel draft ${vessel.draft}m within port limit ${port.maxDraft}m.`
                : `${vesselClass} cannot safely call at ${port.name} — vessel draft ${vessel.draft}m exceeds port limit ${port.maxDraft}m.`}
            </div>

            <div className="grid grid-cols-3 gap-3">
              <ReadOut label="CONGESTION" value={port.congestion > 50 ? "HIGH" : port.congestion > 30 ? "MEDIUM" : "LOW"} sub={`Score ${port.congestion}/100`} />
              <ReadOut label="BULK BERTHS" value={port.berths} />
              <ReadOut label="DISCHARGE RATE" value={`${port.discharge.toLocaleString()} TPD`} />
            </div>
          </div>
        )}

        {section === "cost" && (
          <div className="flex flex-col gap-5">
            <div className="text-lg font-semibold">Which charter option costs less?</div>
            <div className="grid grid-cols-2 gap-3">
              <ReadOut label="SPOT MARKET TOTAL" value={money(spotTotal)} />
              <ReadOut label="TIME-CHARTER TOTAL" value={money(tcTotal)} />
            </div>
            <div
              className="rounded-md border px-4 py-3 text-[13px]"
              style={{ borderColor: "#152736", background: "rgba(45,212,232,0.06)", color: "#B9D6E2" }}
            >
              <span style={{ color: "#2DD4E8", fontWeight: 600 }}>{cheaper}</span> is estimated cheaper for this voyage plan — saving {money(savings)}.
            </div>
            <ChartFrame title="TIME-CHARTER ASSUMPTIONS" height={90}>
              <div className="flex h-full items-center justify-around font-mono text-[12px]" style={{ color: "#7C93A3" }}>
                <span>Rate: <span style={{ color: "#E7F1F7" }}>${Math.round(tcRatePerDay).toLocaleString()}/day</span></span>
                <span>Days/voyage: <span style={{ color: "#E7F1F7" }}>{daysPerVoyage}</span></span>
                <span>Total days: <span style={{ color: "#E7F1F7" }}>{daysPerVoyage * voyages}</span></span>
              </div>
            </ChartFrame>
          </div>
        )}

        {section === "planner" && (
          <div className="flex flex-col gap-5">
            <div className="text-lg font-semibold">Multi-Voyage Planner</div>
            <div className="grid grid-cols-2 gap-3">
              <ReadOut label="TOTAL PLAN COST" value={money(planRows.reduce((a, b) => a + b.cost, 0))} />
              <ReadOut label="CHEAPEST VOYAGE MONTH" value={`${cheapestRow.month} · ${rateFmt(cheapestRow.rate)}`} accent="#34D399" />
            </div>
            <div className="overflow-hidden rounded-md border" style={{ borderColor: "#1C3548" }}>
              <table className="w-full text-left text-[12px]">
                <thead>
                  <tr style={{ background: "#0A1620", color: "#5E7A8C" }}>
                    {["Voyage", "Month", "Forecast Rate", "Cargo (MT)", "Voyage Cost"].map((h) => (
                      <th key={h} className="px-3 py-2 font-normal tracking-wide">{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {planRows.map((r) => (
                    <tr key={r.voyage} style={{ borderTop: "1px solid #152736" }}>
                      <td className="px-3 py-2 font-mono">{r.voyage}</td>
                      <td className="px-3 py-2">{r.month}</td>
                      <td className="px-3 py-2 font-mono">{rateFmt(r.rate)}</td>
                      <td className="px-3 py-2 font-mono">{cargo.toLocaleString()}</td>
                      <td className="px-3 py-2 font-mono" style={{ color: r.voyage === cheapestRow.voyage ? "#34D399" : "#E7F1F7" }}>
                        {money(r.cost)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {section === "market" && (
          <div className="flex flex-col gap-5">
            <div className="text-lg font-semibold">Market Overview</div>

            <div className="overflow-hidden rounded-md border" style={{ borderColor: "#1C3548" }}>
              <table className="w-full text-left text-[12px]">
                <thead>
                  <tr style={{ background: "#0A1620", color: "#5E7A8C" }}>
                    {["Route", "Cargo", "Signal", "Δ vs current"].map((h) => (
                      <th key={h} className="px-3 py-2 font-normal tracking-wide">{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {allSignals.map((r) => (
                    <tr key={r.id} style={{ borderTop: "1px solid #152736" }}>
                      <td className="px-3 py-2">{r.origin} → {r.destination}</td>
                      <td className="px-3 py-2" style={{ color: "#7C93A3" }}>{r.cargo}</td>
                      <td className="px-3 py-2">
                        <SignalBadge signal={r.signal} tone={r.tone} />
                      </td>
                      <td className="px-3 py-2 font-mono" style={{ color: r.delta > 0 ? "#F0625F" : "#34D399" }}>
                        {r.delta > 0 ? "+" : ""}{r.delta.toFixed(1)}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="grid grid-cols-3 gap-3">
              {counts.map((c) => (
                <ReadOut key={c.name} label={`${c.name} ROUTES`} value={c.value} accent={c.color} />
              ))}
            </div>

            <ChartFrame title="BALTIC DRY INDEX — 24M">
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={GLOBAL_SERIES} margin={{ top: 10, right: 10, left: 0, bottom: 0 }}>
                  <CartesianGrid stroke="#152736" vertical={false} />
                  <XAxis dataKey="month" tick={{ fill: "#5E7A8C", fontSize: 10 }} axisLine={{ stroke: "#1C3548" }} tickLine={false} interval={2} />
                  <YAxis tick={{ fill: "#5E7A8C", fontSize: 11 }} axisLine={{ stroke: "#1C3548" }} tickLine={false} width={44} />
                  <Tooltip contentStyle={{ background: "#0A1620", border: "1px solid #1C3548", fontSize: 12 }} labelStyle={{ color: "#7C93A3" }} />
                  <Line dataKey="bdi" stroke="#2DD4E8" strokeWidth={2} dot={false} />
                </ComposedChart>
              </ResponsiveContainer>
            </ChartFrame>

            <div className="grid grid-cols-2 gap-4">
              <ChartFrame title="CAPESIZE BENCHMARK (USD/DAY)" height={220}>
                <ResponsiveContainer width="100%" height="100%">
                  <ComposedChart data={GLOBAL_SERIES} margin={{ top: 10, right: 10, left: 0, bottom: 0 }}>
                    <CartesianGrid stroke="#152736" vertical={false} />
                    <XAxis dataKey="month" tick={{ fill: "#5E7A8C", fontSize: 10 }} axisLine={{ stroke: "#1C3548" }} tickLine={false} interval={3} />
                    <YAxis tick={{ fill: "#5E7A8C", fontSize: 11 }} axisLine={{ stroke: "#1C3548" }} tickLine={false} width={44} />
                    <Tooltip contentStyle={{ background: "#0A1620", border: "1px solid #1C3548", fontSize: 12 }} labelStyle={{ color: "#7C93A3" }} />
                    <Line dataKey="cape" stroke="#F0A93B" strokeWidth={2} dot={false} />
                  </ComposedChart>
                </ResponsiveContainer>
              </ChartFrame>
              <ChartFrame title="BUNKER FUEL PRICE (USD/MT)" height={220}>
                <ResponsiveContainer width="100%" height="100%">
                  <ComposedChart data={GLOBAL_SERIES} margin={{ top: 10, right: 10, left: 0, bottom: 0 }}>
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

            <div className="grid gap-3">
              {routeSuggestions.map((suggestedRoute, index) => (
                <div key={suggestedRoute.id} className="rounded-md border p-4" style={{ borderColor: index === 0 ? "#28516A" : "#1C3548", background: "#0A1620" }}>
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div>
                      <div className="flex items-center gap-2 text-[14px] font-medium">
                        <span className="font-mono text-[11px]" style={{ color: "#5E7A8C" }}>0{index + 1}</span>
                        {suggestedRoute.origin} <Waves size={13} color="#2DD4E8" /> {suggestedRoute.destination}
                      </div>
                      <div className="mt-1 text-[11px]" style={{ color: "#7C93A3" }}>
                        {suggestedRoute.cargo} · Forecast change {suggestedRoute.delta > 0 ? "+" : ""}{suggestedRoute.delta.toFixed(1)}%
                      </div>
                    </div>
                    <SignalBadge signal={suggestedRoute.signal} tone={suggestedRoute.tone} />
                  </div>
                  <div className="mt-3 flex items-center justify-between gap-3 border-t pt-3 text-[12px]" style={{ borderColor: "#152736", color: "#B9D6E2" }}>
                    <span>{suggestedRoute.reason}</span>
                    <button
                      type="button"
                      onClick={() => {
                        setRouteId(suggestedRoute.id);
                        setCargoType(suggestedRoute.cargo);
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
                Compare the item categories supported by the available trade routes.
              </div>
            </div>

            <div className="grid gap-3 md:grid-cols-3">
              {CARGO_TYPES.map((category) => {
                const categoryRoutes = ROUTES.filter((candidateRoute) => candidateRoute.cargo === category);
                return (
                  <div key={category} className="rounded-md border p-4" style={{ borderColor: "#1C3548", background: "#0A1620" }}>
                    <div className="flex items-center gap-2 text-[14px] font-medium">
                      <PackageSearch size={15} color="#2DD4E8" />
                      {category}
                    </div>
                    <div className="mt-2 text-[11px] leading-relaxed" style={{ color: "#7C93A3" }}>
                      {categoryRoutes.length} supported route{categoryRoutes.length === 1 ? "" : "s"}
                    </div>
                    <div className="mt-3 space-y-2 border-t pt-3 text-[11px]" style={{ borderColor: "#152736" }}>
                      {categoryRoutes.map((categoryRoute) => (
                        <button
                          key={categoryRoute.id}
                          type="button"
                          onClick={() => {
                            setRouteId(categoryRoute.id);
                            setCargoType(category);
                            setSection("dashboard");
                          }}
                          className="flex w-full items-center justify-between text-left"
                          style={{ color: "#B9D6E2" }}
                        >
                          <span>{categoryRoute.origin} → {categoryRoute.destination}</span>
                          <ChevronRight size={13} color="#5E7A8C" />
                        </button>
                      ))}
                    </div>
                    <button
                      type="button"
                      onClick={() => openCargoWhatIf(category)}
                      className="mt-4 w-full rounded-md border px-2.5 py-2 text-[11px]"
                      style={{ borderColor: "#1C5265", color: "#2DD4E8" }}
                    >
                      Test {category} scenario
                    </button>
                  </div>
                );
              })}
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
                value={portName}
                onChange={(e) => setPortName(e.target.value)}
                className="w-full rounded-md border px-2.5 py-2 text-[13px]"
                style={{ borderColor: "#1C3548", background: "#0A1620", color: "#E7F1F7" }}
              >
                {PORTS.map((candidatePort) => <option key={candidatePort.name}>{candidatePort.name}</option>)}
              </select>
            </div>

            <div className="rounded-md border px-4 py-3 text-[12px]" style={{ borderColor: "#1C3548", background: "#0A1620", color: "#B9D6E2" }}>
              <span style={{ color: "#2DD4E8", fontWeight: 600 }}>{port.name}</span> accepts vessels with draft up to {port.maxDraft}m. Congestion is currently {port.congestion > 50 ? "HIGH" : port.congestion > 30 ? "MEDIUM" : "LOW"} ({port.congestion}/100).
            </div>

            <div className="grid gap-3 md:grid-cols-2">
              {shipSuggestions.map((suggestion, index) => (
                <div key={suggestion.shipClass} className="rounded-md border p-4" style={{ borderColor: suggestion.compatible ? "#2C6E58" : "#7A3634", background: "#0A1620" }}>
                  <div className="flex items-start justify-between gap-3">
                    <div>
                      <div className="flex items-center gap-2 text-[14px] font-medium">
                        <Ship size={15} color={suggestion.compatible ? "#34D399" : "#F0625F"} />
                        {suggestion.shipClass}
                      </div>
                      <div className="mt-1 text-[11px]" style={{ color: "#7C93A3" }}>
                        Draft {suggestion.draft}m · {suggestion.dwt.toLocaleString()} DWT
                      </div>
                    </div>
                    <span className="font-mono text-[10px]" style={{ color: suggestion.compatible ? "#34D399" : "#F0625F" }}>
                      {suggestion.compatible ? (index === 0 ? "BEST FIT" : "COMPATIBLE") : "NOT COMPATIBLE"}
                    </span>
                  </div>
                  <div className="mt-3 border-t pt-3 text-[11px]" style={{ borderColor: "#152736", color: "#B9D6E2" }}>
                    {suggestion.compatible
                      ? `Can safely call at ${port.name}. Larger capacity may improve cargo efficiency.`
                      : `Cannot safely call at ${port.name}; draft exceeds the ${port.maxDraft}m limit.`}
                  </div>
                  <button
                    type="button"
                    disabled={!suggestion.compatible}
                    onClick={() => {
                      setVesselClass(suggestion.shipClass);
                      setSection("vessel");
                    }}
                    className="mt-3 w-full rounded-md border px-2.5 py-2 text-[11px] disabled:cursor-not-allowed disabled:opacity-40"
                    style={{ borderColor: suggestion.compatible ? "#1C5265" : "#3A2528", color: suggestion.compatible ? "#2DD4E8" : "#8A6264" }}
                  >
                    Use {suggestion.shipClass}
                  </button>
                </div>
              ))}
            </div>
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
