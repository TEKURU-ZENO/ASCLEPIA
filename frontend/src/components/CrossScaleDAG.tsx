/**
 * Interactive Cross-Scale DAG viewer for ASCLEPIA v4.0.0 Research Workspace.
 *
 * Displays each biological transition, its explicit contract status badge, causal tier,
 * model/source provenance, and refuses to display invented numbers for unsupported hops.
 */

import React, { useState } from "react";

export interface TransitionNode {
  transition_id: string;
  from_scale: string;
  to_scale: string;
  input_entity: string;
  output_entity: string | null;
  status:
    | "SUPPORTED"
    | "SUPPORTED_WITH_ASSUMPTIONS"
    | "INSUFFICIENT_EVIDENCE"
    | "UNAVAILABLE"
    | "REJECTED";
  causal_tier: string;
  model_or_source: string;
  numeric_effect: number | null;
  uncertainty_std: number | null;
  assumptions?: string[];
  failure_reason?: string | null;
  evidence_summary?: string;
}

const STATUS_COLOR: Record<TransitionNode["status"], string> = {
  SUPPORTED: "#16a34a",
  SUPPORTED_WITH_ASSUMPTIONS: "#ca8a04",
  INSUFFICIENT_EVIDENCE: "#dc2626",
  UNAVAILABLE: "#6b7280",
  REJECTED: "#991b1b",
};

export const CrossScaleDAG: React.FC<{ transitions: TransitionNode[]; queryEntity: string }> = ({
  transitions,
  queryEntity,
}) => {
  const [selectedId, setSelectedId] = useState<string | null>(
    transitions[0]?.transition_id ?? null
  );
  const selected = transitions.find((t) => t.transition_id === selectedId) ?? null;

  return (
    <div style={{ border: "1px solid #334155", borderRadius: 10, padding: 16, marginTop: 16 }}>
      <h3 style={{ margin: "0 0 8px 0" }}>Cross-Scale Evidence DAG — {queryEntity}</h3>
      <p style={{ fontSize: 12, opacity: 0.8, margin: "0 0 12px 0" }}>
        In-silico only · Not experimentally validated · Click any transition to inspect evidence and refusal gates.
      </p>
      <div style={{ display: "flex", flexWrap: "wrap", gap: 8, alignItems: "center" }}>
        {transitions.map((t, idx) => (
          <React.Fragment key={t.transition_id}>
            <button
              onClick={() => setSelectedId(t.transition_id)}
              style={{
                padding: "8px 12px",
                borderRadius: 8,
                border: `2px solid ${STATUS_COLOR[t.status]}`,
                background: selectedId === t.transition_id ? "#1e293b" : "transparent",
                color: "inherit",
                cursor: "pointer",
                textAlign: "left",
              }}
            >
              <div style={{ fontWeight: 600, fontSize: 12 }}>
                {t.from_scale} → {t.to_scale}
              </div>
              <div style={{ fontSize: 10, color: STATUS_COLOR[t.status], fontWeight: 700 }}>
                {t.status}
              </div>
            </button>
            {idx < transitions.length - 1 && <span style={{ opacity: 0.5 }}>→</span>}
          </React.Fragment>
        ))}
      </div>
      {selected && (
        <div style={{ marginTop: 14, padding: 12, borderRadius: 8, background: "rgba(30,41,59,0.5)", fontSize: 13 }}>
          <div><strong>Transition:</strong> {selected.transition_id}</div>
          <div><strong>Status:</strong> {selected.status} · <strong>Causal tier:</strong> {selected.causal_tier}</div>
          <div><strong>Source / Model:</strong> {selected.model_or_source}</div>
          <div>
            <strong>Numeric effect:</strong>{" "}
            {selected.numeric_effect !== null
              ? `${selected.numeric_effect.toFixed(4)} ± ${(selected.uncertainty_std ?? 0).toFixed(3)}`
              : "None (refused — no fabricated value)"}
          </div>
          {selected.evidence_summary && <div><strong>Summary:</strong> {selected.evidence_summary}</div>}
          {selected.failure_reason && <div style={{ color: "#f87171" }}><strong>Stopped because:</strong> {selected.failure_reason}</div>}
          {selected.assumptions && selected.assumptions.length > 0 && (
            <div><strong>Assumptions:</strong> {selected.assumptions.join("; ")}</div>
          )}
        </div>
      )}
    </div>
  );
};
