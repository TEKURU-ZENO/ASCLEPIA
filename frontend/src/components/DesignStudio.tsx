/**
 * Biological Design Studio — Multi-Objective Evaluator Trade-Off Table (ASCLEPIA v4.4.0).
 *
 * Preserves individual evaluator scores (never hides trade-offs behind one opaque scalar).
 */

import React, { useState } from "react";
import { apiPost } from "../api";

const DEFAULT_WT = "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAG";

export const DesignStudio: React.FC = () => {
  const [wt, setWt] = useState(DEFAULT_WT);
  const [rows, setRows] = useState<any[]>([]);
  const [busy, setBusy] = useState(false);

  const runEval = async () => {
    setBusy(true);
    try {
      const candidates = [
        { name: "wt_kras_60", sequence: wt },
        { name: "design_4", sequence: "MAEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYKKQVVIDGETCLLDILDTAG" },
        { name: "design_1", sequence: "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVVDGETCLLDILDTAG" },
        { name: "random_ctrl", sequence: "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY" },
      ];
      const res: any = await apiPost("/api/design/multi-objective", {
        payload: { wt_sequence: wt, candidates },
      });
      setRows(res.evaluators || []);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div style={{ marginTop: 14, borderTop: "1px solid #334155", paddingTop: 12 }}>
      <h4>Multi-Objective Trade-Off Evaluator (v4.4.0)</h4>
      <div className="controls">
        <input
          value={wt}
          onChange={(e) => setWt(e.target.value)}
          style={{ flex: 1, padding: "6px 10px", borderRadius: 6, background: "#0f172a", color: "#e2e8f0", border: "1px solid #334155" }}
        />
        <button className="primary" disabled={busy} onClick={runEval}>Compare WT vs Designs vs Random</button>
      </div>
      {rows.length > 0 && (
        <table className="data-table" style={{ marginTop: 10 }}>
          <thead>
            <tr>
              <th>Candidate</th><th>Type</th><th>Identity</th><th>Novelty</th>
              <th>Hydropathy</th><th>Charge pH7.4</th><th>Agg Risk</th><th>ESMFold pLDDT</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.name}>
                <td>{r.name}</td>
                <td>{r.control_type}</td>
                <td>{r.sequence_identity_to_wt}</td>
                <td>{r.novelty_fraction}</td>
                <td>{r.mean_hydropathy}</td>
                <td>{r.net_charge_ph74}</td>
                <td>{r.aggregation_patch_fraction}</td>
                <td>{r.esmfold_mean_plddt ?? "N/A"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
};
