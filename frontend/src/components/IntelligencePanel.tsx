/**
 * Scientific Intelligence Hub (ASCLEPIA v5.0.0):
 *   - Literature Reader (OpenAlex / EuropePMC / PubMed, zero offline fabrication)
 *   - Experiment Designer (power/sample-size + baselines/ablations/controls)
 *   - Scientific Memory & Contradiction Viewer
 */

import React, { useEffect, useState } from "react";
import { apiGet, apiPost } from "../api";

export const IntelligencePanel: React.FC = () => {
  const [litQuery, setLitQuery] = useState("KRAS G12D MAPK signaling");
  const [litSource, setLitSource] = useState("openalex");
  const [litRes, setLitRes] = useState<any>(null);

  const [expObj, setExpObj] = useState("Evaluate calibrated BioPlex PPI transfer");
  const [expTask, setExpTask] = useState("ppi");
  const [expD, setExpD] = useState(0.5);
  const [expSpec, setExpSpec] = useState<any>(null);

  const [mem, setMem] = useState<any>(null);
  const [claimEntity, setClaimEntity] = useState("TP53");
  const [claimStmt, setClaimStmt] = useState("");
  const [claimPol, setClaimPol] = useState("positive");

  const refreshMem = () => apiGet("/api/v1/memory/summary").then(setMem).catch(() => {});
  useEffect(() => {
    refreshMem();
  }, []);

  const searchLit = async (allowNet: boolean) => {
    const res = await apiPost("/api/v1/literature/search", { query: litQuery, source: litSource, limit: 5, allow_network: allowNet });
    setLitRes(res);
  };

  const runDesign = async () => {
    const res = await apiPost("/api/v1/experiments/design", { objective: expObj, task_type: expTask, expected_effect_size_d: expD });
    setExpSpec(res);
  };

  const saveClaim = async () => {
    if (!claimStmt.trim()) return;
    await apiPost("/api/v1/memory/claims", {
      claim_id: `clm_${Date.now()}`,
      entity: claimEntity,
      statement: claimStmt.trim(),
      polarity: claimPol,
    });
    setClaimStmt("");
    refreshMem();
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      <div className="card">
        <h3>Literature Intelligence (Zero-Fabrication Retrieval)</h3>
        <div className="controls">
          <input value={litQuery} onChange={(e) => setLitQuery(e.target.value)} style={{ flex: 1, padding: "6px 10px", borderRadius: 6, background: "#0f172a", color: "#e2e8f0", border: "1px solid #334155" }} />
          <select value={litSource} onChange={(e) => setLitSource(e.target.value)}>
            <option value="openalex">OpenAlex</option>
            <option value="europepmc">Europe PMC</option>
            <option value="pubmed">PubMed</option>
          </select>
          <button onClick={() => searchLit(false)}>Offline Check</button>
          <button className="primary" onClick={() => searchLit(true)}>Search Live</button>
        </div>
        {litRes && <pre className="json">{JSON.stringify(litRes, null, 2)}</pre>}
      </div>

      <div className="card">
        <h3>Computational Experiment Designer (Power &amp; Controls)</h3>
        <div className="controls">
          <input value={expObj} onChange={(e) => setExpObj(e.target.value)} style={{ flex: 1, padding: "6px 10px", borderRadius: 6, background: "#0f172a", color: "#e2e8f0", border: "1px solid #334155" }} />
          <select value={expTask} onChange={(e) => setExpTask(e.target.value)}>
            <option value="variant_effect">Variant Effect</option>
            <option value="ppi">PPI Prediction</option>
            <option value="multiomics">Multi-Omics</option>
          </select>
          <input type="number" step={0.1} min={0.1} max={2.0} value={expD} onChange={(e) => setExpD(Number(e.target.value))} style={{ width: 70, padding: 6, borderRadius: 6, background: "#0f172a", color: "#e2e8f0", border: "1px solid #334155" }} />
          <button className="primary" onClick={runDesign}>Generate Spec</button>
        </div>
        {expSpec && <pre className="json">{JSON.stringify(expSpec, null, 2)}</pre>}
      </div>

      <div className="card">
        <h3>Scientific Memory &amp; Contradiction Detector</h3>
        <div className="controls">
          <input value={claimEntity} onChange={(e) => setClaimEntity(e.target.value)} placeholder="Entity (e.g. TP53)" style={{ width: 120, padding: 6, borderRadius: 6, background: "#0f172a", color: "#e2e8f0", border: "1px solid #334155" }} />
          <input value={claimStmt} onChange={(e) => setClaimStmt(e.target.value)} placeholder="Evidence claim statement..." style={{ flex: 1, padding: 6, borderRadius: 6, background: "#0f172a", color: "#e2e8f0", border: "1px solid #334155" }} />
          <select value={claimPol} onChange={(e) => setClaimPol(e.target.value)}>
            <option value="positive">Positive</option>
            <option value="negative">Negative</option>
          </select>
          <button className="primary" onClick={saveClaim}>Record Claim</button>
        </div>
        {mem && <pre className="json">{JSON.stringify(mem, null, 2)}</pre>}
      </div>
    </div>
  );
};
