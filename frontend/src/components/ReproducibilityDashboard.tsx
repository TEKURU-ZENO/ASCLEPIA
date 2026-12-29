/**
 * Reproducibility & Provenance Dashboard (ASCLEPIA v4.4.0).
 */

import React, { useEffect, useState } from "react";
import { apiGet } from "../api";

export const ReproducibilityDashboard: React.FC = () => {
  const [kg, setKg] = useState<any>(null);
  const [models, setModels] = useState<any[]>([]);
  const [datasets, setDatasets] = useState<any[]>([]);
  const [memory, setMemory] = useState<any>(null);

  useEffect(() => {
    apiGet("/api/kg/manifest").then(setKg).catch(() => {});
    apiGet("/api/registry/models").then((r: any) => setModels(r.models || [])).catch(() => {});
    apiGet("/api/registry/datasets").then((r: any) => setDatasets(r.datasets || [])).catch(() => {});
    apiGet("/api/v1/memory/summary").then(setMemory).catch(() => {});
  }, []);

  const verified = models.filter((m) => m.status === "current_verified").length;
  return (
    <div style={{ marginTop: 14, borderTop: "1px solid #334155", paddingTop: 12 }}>
      <h4>Reproducibility &amp; Scientific Integrity Snapshot</h4>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(160px, 1fr))", gap: 10 }}>
        <div className="card" style={{ padding: 10 }}>
          <div style={{ fontSize: 11, opacity: 0.7 }}>Datasets Registered</div>
          <div style={{ fontSize: 22, fontWeight: 700 }}>{datasets.length}</div>
        </div>
        <div className="card" style={{ padding: 10 }}>
          <div style={{ fontSize: 11, opacity: 0.7 }}>Verified Models</div>
          <div style={{ fontSize: 22, fontWeight: 700 }}>{verified} / {models.length}</div>
        </div>
        <div className="card" style={{ padding: 10 }}>
          <div style={{ fontSize: 11, opacity: 0.7 }}>KG Mode / Nodes / Edges</div>
          <div style={{ fontSize: 15, fontWeight: 700 }}>
            {kg ? `${kg.kg_mode}: ${kg.n_nodes} / ${kg.n_edges}` : "Loading…"}
          </div>
        </div>
        <div className="card" style={{ padding: 10 }}>
          <div style={{ fontSize: 11, opacity: 0.7 }}>Memory Claims / Conflicts</div>
          <div style={{ fontSize: 15, fontWeight: 700 }}>
            {memory ? `${memory.total_claims} / ${memory.n_contradictions}` : "0 / 0"}
          </div>
        </div>
      </div>
    </div>
  );
};
