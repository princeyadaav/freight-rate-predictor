import React from "react";
import { createRoot } from "react-dom/client";
import MaritimeAI from "./MaritimeAI.jsx";
import "./styles.css";

createRoot(document.getElementById("root")).render(
  <React.StrictMode>
    <MaritimeAI />
  </React.StrictMode>,
);