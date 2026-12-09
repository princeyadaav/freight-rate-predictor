const BASE = import.meta.env.VITE_API_BASE || "";

async function get(path, params = {}) {
  const url = new URL(BASE + path, window.location.origin);
  Object.entries(params).forEach(([k, v]) => {
    if (v !== undefined && v !== null && v !== "") url.searchParams.set(k, v);
  });
  const res = await fetch(url.pathname + url.search);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.error || `Request failed: ${res.status}`);
  }
  return res.json();
}

export const api = {
  meta: () => get("/api/meta"),
  forecast: (routeId, months = 6) => get("/api/forecast", { route_id: routeId, months }),
  signal: (routeId, months = 6) => get("/api/signal", { route_id: routeId, months }),
  allSignals: (months = 6) => get("/api/all-signals", { months }),
  vesselPort: (vessel, port) => get("/api/vessel-port", { vessel, port }),
  portVesselMatrix: (port) => get("/api/port-vessel-matrix", { port }),
  cost: (routeId, cargoQty, nVoyages, company) =>
    get("/api/cost", { route_id: routeId, cargo_qty: cargoQty, n_voyages: nVoyages, company }),
  recommendVessel: (routeId, cargoQty) =>
    get("/api/recommend-vessel", { route_id: routeId, cargo_qty: cargoQty }),
  voyagePlan: (routeId, cargoQty, nVoyages) =>
    get("/api/voyage-plan", { route_id: routeId, cargo_qty: cargoQty, n_voyages: nVoyages }),
  globalMarket: () => get("/api/global-market"),
  executiveRecommendation: (routeId, cargoQty, nVoyages, months = 6) =>
    get("/api/executive-recommendation", {
      route_id: routeId, cargo_qty: cargoQty, n_voyages: nVoyages, months,
    }),
  scenario: (routeId, cargoQty, nVoyages, vesselClass, months = 6) =>
    get("/api/scenario", {
      route_id: routeId, cargo_qty: cargoQty, n_voyages: nVoyages,
      vessel_class: vesselClass, months,
    }),
};
