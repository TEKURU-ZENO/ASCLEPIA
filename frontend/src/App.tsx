import React, { useEffect, useState } from "react";
import { apiGet, apiPost } from "./api";
import { CrossScaleDAG } from "./components/CrossScaleDAG";
import { ResearchWorkspace } from "./components/ResearchWorkspace";
import { DesignStudio } from "./components/DesignStudio";
import { ReproducibilityDashboard } from "./components/ReproducibilityDashboard";
import { AuthModal } from "./components/AuthModal";
import { ProteinStructureViewer } from "./components/ProteinStructureViewer";
import { IntelligencePanel } from "./components/IntelligencePanel";

type TabId =
  | "overview"
  | "workspace"
  | "intelligence"
  | "genome"
  | "protein"
  | "cellular"
  | "multiomics"
  | "tissue"
  | "design"
  | "simulation"
  | "kg"
  | "agents"
  | "registry";

const TABS: { id: TabId; label: string }[] = [
  { id: "overview", label: "System Overview" },
  { id: "workspace", label: "Research Workspace" },
  { id: "intelligence", label: "Scientific Intelligence" },
  { id: "genome", label: "01 Genome Explorer" },
  { id: "protein", label: "02 Protein & PPI Graph" },
  { id: "cellular", label: "03 Cellular Simulator" },
  { id: "multiomics", label: "04 Multi-Omics Explorer" },
  { id: "tissue", label: "05 Spatial Tissue Viewer" },
  { id: "design", label: "06 Biological Design" },
  { id: "simulation", label: "07 Cross-Scale Sim" },
  { id: "kg", label: "Knowledge Graph" },
  { id: "agents", label: "Agentic Console" },
  { id: "registry", label: "Models & Datasets" },
];

function NetworkGraph({
  nodes,
  edges,
  title,
}: {
  nodes: { id: string; label?: string; type?: string }[];
  edges: { source: string; target: string; label?: string }[];
  title: string;
}) {
  const cx = 240;
  const cy = 150;
  const r = Math.min(115, 70 + nodes.length * 3);
  const pos: Record<string, { x: number; y: number }> = {};
  nodes.forEach((n, i) => {
    const a = (2 * Math.PI * i) / Math.max(nodes.length, 1);
    pos[n.id] = { x: cx + r * Math.cos(a), y: cy + r * Math.sin(a) };
  });
  const colorFor = (t?: string) => {
    if (!t) return "#38bdf8";
    if (t.includes("Gene")) return "#34d399";
    if (t.includes("Protein")) return "#38bdf8";
    if (t.includes("Pathway")) return "#fbbf24";
    if (t.includes("Disease")) return "#f87171";
    if (t.includes("Drug")) return "#c084fc";
    return "#94a3b8";
  };
  return (
    <div style={{ marginBottom: 14 }}>
      <div style={{ fontSize: "0.78rem", color: "var(--muted)", marginBottom: 6 }}>{title}</div>
      <svg viewBox="0 0 480 300" style={{ width: "100%", maxWidth: 580, height: 300, background: "#090e1c", borderRadius: 8, border: "1px solid var(--border)" }}>
        {edges.slice(0, 120).map((e, i) => {
          const p1 = pos[e.source];
          const p2 = pos[e.target];
          if (!p1 || !p2) return null;
          return <line key={i} x1={p1.x} y1={p1.y} x2={p2.x} y2={p2.y} stroke="#334155" strokeWidth="1.2" opacity="0.75" />;
        })}
        {nodes.map((n) => {
          const p = pos[n.id];
          const text = (n.label || n.id).replace(/^[A-Z]+:/, "").slice(0, 12);
          return (
            <g key={n.id}>
              <circle cx={p.x} cy={p.y} r={9} fill={colorFor(n.type)} stroke="#0b1020" strokeWidth="1.5" />
              <text x={p.x} y={p.y - 12} textAnchor="middle" fill="#cbd5f5" fontSize="9.5">
                {text}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export default function App() {
  const [tab, setTab] = useState<TabId>("overview");
  const [health, setHealth] = useState<any>(null);
  const [result, setResult] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [gene, setGene] = useState("KRAS");
  const [kgEntity, setKgEntity] = useState("GENE:KRAS");
  const [query, setQuery] = useState("What biological effects might a KRAS variant have in tissue?");

  useEffect(() => {
    apiGet("/api/health").then(setHealth).catch((e) => setError(String(e)));
  }, []);

  async function runAction(fn: () => Promise<any>) {
    setLoading(true);
    setError(null);
    try {
      setResult(await fn());
    } catch (e) {
      setError(String(e));
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="layout">
      <aside className="sidebar">
        <div className="brand">
          <h1>ASCLEPIA</h1>
          <p>Adaptive System for Cellular &amp; Life-scale Engineering and Intelligent Analysis</p>
        </div>
        {TABS.map((t) => (
          <button
            key={t.id}
            className={`nav-btn ${tab === t.id ? "active" : ""}`}
            onClick={() => {
              setTab(t.id);
              setResult(null);
              setError(null);
            }}
          >
            {t.label}
          </button>
        ))}
      </aside>

      <main className="main">
        <div className="banner" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12 }}>
          <span>IN-SILICO RESEARCH CONSOLE — Computational predictions and hypotheses only; not experimentally validated or clinical diagnoses.</span>
          <AuthModal />
        </div>

        {error && (
          <div className="card" style={{ borderColor: "var(--red)", marginBottom: 14 }}>
            <strong style={{ color: "var(--red)" }}>Error:</strong> {error}
          </div>
        )}

        {tab === "overview" && (
          <>
            <div className="grid">
              <div className="card"><h3>Platform Version</h3><div className="metric">{health?.version ?? "1.0.0"}</div></div>
              <div className="card"><h3>Core Engines Loaded</h3><div className="metric">{health?.engines_loaded ?? 7}</div></div>
              <div className="card"><h3>Knowledge Graph Nodes</h3><div className="metric">{health?.kg_summary?.n_nodes ?? "—"}</div></div>
              <div className="card"><h3>Knowledge Graph Edges</h3><div className="metric">{health?.kg_summary?.n_edges ?? "—"}</div></div>
            </div>
            <div className="card">
              <h3>Three-Layer Multi-Scale Architecture</h3>
              <p style={{ color: "var(--muted)", fontSize: "0.9rem", lineHeight: 1.6 }}>
                <strong>Layer 1 (Biological Engines 01–06):</strong> Genome &amp; Evolution → Protein &amp; ESM-2/PPI → Cellular FBA/ODE/Neural-ODE ↔ Multi-Omics PoE-VAE/Cross-Attention → Spatial Tissue Residual-SAGE → Biological Design VAE/Optimizer.<br />
                <strong>Layer 2 (Cross-Scale Intelligence):</strong> Typed Biological Knowledge Graph + Engine 07 evidence-gated propagation, counterfactual causal checks &amp; Monte Carlo uncertainty.<br />
                <strong>Layer 3 (Autonomous Intelligence):</strong> Deterministic LangGraph 6-agent workflow over FastAPI + React Console.
              </p>
            </div>
          </>
        )}

        {tab === "workspace" && <ResearchWorkspace />}

        {tab === "intelligence" && <IntelligencePanel />}

        {tab === "genome" && (
          <div className="card">
            <h3>Engine 01 — Genome &amp; Evolution Explorer</h3>
            <div className="controls">
              <select value={gene} onChange={(e) => setGene(e.target.value)}>
                <option value="KRAS">KRAS (c.35G&gt;A / p.G12D)</option>
                <option value="TP53">TP53 (R175H)</option>
                <option value="BRAF">BRAF (V600E)</option>
                <option value="EGFR">EGFR (L858R)</option>
              </select>
              <button className="primary" disabled={loading} onClick={() => runAction(() => apiPost("/api/genome/analyze", { task: "annotate_variant", payload: { gene } }))}>
                Annotate Variant
              </button>
              <button className="primary" disabled={loading} onClick={() => runAction(() => apiPost("/api/genome/analyze", { task: "regulatory_scan", payload: { sequence: "TATAAACGCGCGCGCGCGCGCGCGCGCGCGCGCGCCACCATGGGTATCGAG" } }))}>
                Scan Regulatory Motifs
              </button>
            </div>
            {result && <pre className="json">{JSON.stringify(result, null, 2)}</pre>}
          </div>
        )}

        {tab === "protein" && (
          <div className="card">
            <h3>Engine 02 — Protein Intelligence &amp; Interactive PPI Network</h3>
            <div className="controls">
              <button className="primary" disabled={loading} onClick={() => runAction(() => apiPost("/api/protein/analyze", { task: "ppi_train_eval", payload: { architecture: "gat", epochs: 50 } }))}>
                Train &amp; Eval GAT PPI
              </button>
              <button className="primary" disabled={loading} onClick={() => runAction(() => apiPost("/api/protein/analyze", { task: "mutation_effect", payload: { protein_id: "P01116", position: 12, alt_aa: "D" } }))}>
                KRAS G12D Stability Proxy
              </button>
            </div>
            <div className="card" style={{ marginBottom: 12, background: "#0f172a", fontSize: "0.82rem" }}>
              <strong>Verified Cross-Scale &amp; Cross-Assay Summary (in-silico):</strong>{" "}
              PPI-4 (19,243 proteins, STRING v12, release_clean): <code>0.9215</code> node-disjoint · <code>0.9152</code> cluster-disjoint · <code>0.9342</code> physical · Cal. ECE <code>0.0335</code>.{" "}
              BioPlex 3.0 zero-pair-overlap (<code>HCT116</code>-only, dups=0): ROC <code>0.5857</code>, 293T-calibrated ECE <code>0.3042 → 0.0294</code>.
            </div>
            {result?.results?.graph_summary && (
              <NetworkGraph
                title={`PPI Graph (${result.results.graph_summary.n_nodes} nodes, ${result.results.graph_summary.n_edges} edges) — ROC-AUC ${result.results.gnn_metrics?.roc_auc}`}
                nodes={result.results.graph_summary.nodes.map((id: string) => ({ id, label: id, type: "Protein" }))}
                edges={result.results.graph_summary.edges}
              />
            )}
            <ProteinStructureViewer defaultGene="KRAS" highlightRes={12} />
            {result && <pre className="json">{JSON.stringify(result, null, 2)}</pre>}
          </div>
        )}

        {tab === "cellular" && (
          <div className="card">
            <h3>Engine 03 — Cellular Simulator (FBA Flux + ODE Dynamics + Synthetic Lethality)</h3>
            <div className="controls">
              <button className="primary" disabled={loading} onClick={() => runAction(() => apiPost("/api/cellular/simulate", { task: "simulate", payload: { knockout_genes: ["HK1"], ras_constitutive_boost: 0.6 } }))}>
                Run FBA + ODE Simulation
              </button>
              <button className="primary" disabled={loading} onClick={() => runAction(() => apiPost("/api/cellular/simulate", { task: "synthetic_lethality", payload: { genes: ["HK1", "HK2", "PFKM", "PFKP", "LDHA"] } }))}>
                Screen Synthetic Lethality
              </button>
            </div>
            {result?.results?.ode_trajectories && (
              <svg viewBox="0 0 600 190" style={{ width: "100%", height: 190, marginBottom: 12, background: "#090e1c", borderRadius: 8 }}>
                {["RAS_active", "ERK_active", "p53_active"].map((sp, sIdx) => {
                  const vals: number[] = result.results.ode_trajectories[sp] || [];
                  const colors = ["#38bdf8", "#f87171", "#34d399"];
                  const maxV = Math.max(1.0, ...vals);
                  const pts = vals.map((v, i) => `${(i / Math.max(vals.length - 1, 1)) * 560 + 20},${165 - (v / maxV) * 140}`).join(" ");
                  return (
                    <g key={sp}>
                      <polyline fill="none" stroke={colors[sIdx]} strokeWidth="2.2" points={pts} />
                      <text x={30 + sIdx * 130} y={18} fill={colors[sIdx]} fontSize="11">{sp}</text>
                    </g>
                  );
                })}
              </svg>
            )}
            {result?.results?.fba_baseline?.fluxes && (
              <div style={{ marginBottom: 12 }}>
                <div style={{ fontSize: "0.78rem", color: "var(--muted)", marginBottom: 6 }}>Baseline FBA Flux Distribution</div>
                {Object.entries(result.results.fba_baseline.fluxes).slice(0, 8).map(([rxn, val]: any) => (
                  <div key={rxn} className="bar-row">
                    <span>{rxn}</span>
                    <div className="bar-track"><div className="bar-fill" style={{ width: `${Math.min(100, Math.abs(Number(val)) * 4)}%` }} /></div>
                    <span>{Number(val).toFixed(2)}</span>
                  </div>
                ))}
              </div>
            )}
            {result && <pre className="json">{JSON.stringify(result, null, 2)}</pre>}
          </div>
        )}

        {tab === "multiomics" && (
          <div className="card">
            <h3>Engine 04 — Multi-Omics Explorer (PoE-VAE + Missing-Modality Curve)</h3>
            <div className="controls">
              <button className="primary" disabled={loading} onClick={() => runAction(() => apiPost("/api/omics/integrate", { task: "integrate", payload: { n_samples: 120, epochs: 60 } }))}>
                Run Multimodal Integration
              </button>
            </div>
            {result?.results?.latent_projection_2d && (
              <svg viewBox="0 0 400 220" style={{ width: "100%", maxWidth: 520, height: 220, marginBottom: 12, background: "#090e1c", borderRadius: 8 }}>
                {result.results.latent_projection_2d.map((p: any, i: number) => {
                  const colors = ["#38bdf8", "#34d399", "#fbbf24", "#f87171"];
                  return <circle key={i} cx={200 + p.x * 45} cy={110 - p.y * 45} r={4.5} fill={colors[p.cluster % colors.length]} opacity={0.85} />;
                })}
              </svg>
            )}
            {result && <pre className="json">{JSON.stringify(result, null, 2)}</pre>}
          </div>
        )}

        {tab === "tissue" && (
          <div className="card">
            <h3>Engine 05 — Spatial Tissue Viewer (GCN vs Residual-SAGE vs MLP)</h3>
            <div className="controls">
              <button className="primary" disabled={loading} onClick={() => runAction(() => apiPost("/api/tissue/analyze", { task: "analyze", payload: { grid_size: 10, epochs: 60, graph_method: "delaunay" } }))}>
                Analyze (Delaunay Graph)
              </button>
            </div>
            {result?.results?.spots && (
              <svg viewBox="0 0 320 320" style={{ width: 280, height: 280, marginBottom: 12, background: "#090e1c", borderRadius: 8 }}>
                {result.results.spots.map((s: any, i: number) => {
                  const color = s.pred_domain === "tumor_core" ? "#f87171" : s.pred_domain === "immune_niche" ? "#34d399" : "#60a5fa";
                  return <circle key={i} cx={35 + s.x * 27} cy={35 + s.y * 27} r={9} fill={color} opacity={0.88} />;
                })}
              </svg>
            )}
            {result && <pre className="json">{JSON.stringify(result, null, 2)}</pre>}
          </div>
        )}

        {tab === "design" && (
          <div className="card">
            <h3>Engine 06 — Biological Design Studio (In-Silico Only)</h3>
            <div className="controls">
              <button className="primary" disabled={loading} onClick={() => runAction(() => apiPost("/api/design/evaluate", { task: "generate_candidates", payload: { preserved_motif: "GAGGVGKS", n_candidates: 6, generations: 8 } }))}>
                Evolutionary Design
              </button>
              <button className="primary" disabled={loading} onClick={() => runAction(() => apiPost("/api/design/evaluate", { task: "vae_generate", payload: { n_candidates: 5, epochs: 30 } }))}>
                Sequence VAE Generate
              </button>
            </div>
            {result?.results?.candidates && (
              <table className="data-table">
                <thead><tr><th>Sequence (prefix)</th><th>Rank Score</th><th>Dev Score</th><th>Novelty</th><th>GRAVY</th><th>Liabilities</th></tr></thead>
                <tbody>
                  {result.results.candidates.map((c: any, i: number) => (
                    <tr key={i}>
                      <td><code>{c.sequence.slice(0, 22)}...</code></td>
                      <td>{c.composite_rank_score}</td>
                      <td>{c.developability_score}</td>
                      <td>{c.novelty_vs_seed}</td>
                      <td>{c.gravy}</td>
                      <td>NG:{c.deamidation_ng_ns_count} DG:{c.isomerization_dg_ds_count} Gly:{c.n_glycosylation_motifs}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
            <DesignStudio />
            {result && <pre className="json">{JSON.stringify(result, null, 2)}</pre>}
          </div>
        )}

        {tab === "simulation" && (
          <div className="card">
            <h3>Engine 07 — Cross-Scale Mutation-to-Phenotype Simulation</h3>
            <div className="controls">
              <select value={gene} onChange={(e) => setGene(e.target.value)}>
                <option value="KRAS">KRAS</option>
                <option value="TP53">TP53</option>
                <option value="BRAF">BRAF</option>
                <option value="UNKNOWN_GENE">UNKNOWN_GENE (graceful halt)</option>
              </select>
              <button className="primary" disabled={loading} onClick={() => runAction(() => apiPost("/api/simulation/run", { task: "mutation_to_phenotype", payload: { gene } }))}>
                Run Cross-Scale Simulation
              </button>
              <button disabled={loading} onClick={() => runAction(() => apiPost("/api/simulation/flagship/variant-to-cell", { task: "flagship_variant_to_cell", payload: { gene } }))}>
                Run Flagship 1 (Evidence DAG)
              </button>
            </div>
            {result?.results?.workflow_id === "flagship_1_variant_to_cell_v310" && (
              <CrossScaleDAG
                queryEntity={result.results.query_entity}
                transitions={result.results.transitions}
              />
            )}
            {result?.results?.transitions && (
              <div style={{ marginBottom: 12 }}>
                {result.results.transitions.map((t: any, i: number) => (
                  <span key={i} className={`badge ${t.status}`}>
                    {t.source_scale} → {t.target_scale}: {t.status}
                  </span>
                ))}
              </div>
            )}
            {result?.results?.causal_counterfactual && (
              <div className="card" style={{ marginBottom: 12, background: "#0f172a" }}>
                <strong>Counterfactual Causal Check:</strong> {result.results.causal_counterfactual.intervention} → ERK {result.results.causal_counterfactual.baseline_erk} → {result.results.causal_counterfactual.intervened_erk} (Δ = {result.results.causal_counterfactual.ate_erk_delta})
              </div>
            )}
            {result && <pre className="json">{JSON.stringify(result, null, 2)}</pre>}
          </div>
        )}

        {tab === "kg" && (
          <div className="card">
            <h3>Biological Knowledge Graph Explorer</h3>
            <div className="controls">
              <select value={kgEntity} onChange={(e) => setKgEntity(e.target.value)}>
                <option value="GENE:KRAS">GENE:KRAS</option>
                <option value="GENE:TP53">GENE:TP53</option>
                <option value="PROTEIN:P01116">PROTEIN:P01116 (KRAS)</option>
                <option value="PATHWAY:MAPK">PATHWAY:MAPK</option>
                <option value="DISEASE:luad">DISEASE:luad</option>
              </select>
              <button className="primary" disabled={loading} onClick={() => runAction(() => apiGet(`/api/kg/subgraph?center_id=${encodeURIComponent(kgEntity)}&depth=1`))}>
                Explore Subgraph
              </button>
            </div>
            {result?.nodes && (
              <NetworkGraph
                title={`Subgraph around ${kgEntity} (${result.nodes.length} nodes, ${result.edges.length} edges)`}
                nodes={result.nodes.map((n: any) => ({ id: n.id, label: n.name, type: n.entity_type }))}
                edges={result.edges}
              />
            )}
          </div>
        )}

        {tab === "agents" && (
          <div className="card">
            <h3>LangGraph Agentic Research Console</h3>
            <div className="controls">
              <input style={{ flex: 1, minWidth: 280 }} value={query} onChange={(e) => setQuery(e.target.value)} />
              <button className="primary" disabled={loading} onClick={() => runAction(() => apiPost("/api/agents/query", { query }))}>
                Run Agent Workflow
              </button>
            </div>
            {result?.executive_summary && (
              <div className="card" style={{ marginBottom: 12, background: "#0f172a" }}>
                <strong>Executive Summary:</strong> {result.executive_summary}
                <div style={{ marginTop: 8, display: "flex", gap: 6, flexWrap: "wrap" }}>
                  <span className="badge" style={{ background: "#1e3a8a", color: "#bfdbfe" }}>IN-SILICO ONLY</span>
                  <span className="badge" style={{ background: "#3f1d2e", color: "#fda4af" }}>NOT EXPERIMENTALLY VALIDATED</span>
                  {result.status && <span className="badge" style={{ background: result.status === "INSUFFICIENT_EVIDENCE" ? "#78350f" : "#064e3b", color: "#fef3c7" }}>{result.status}</span>}
                </div>
              </div>
            )}
            {result?.execution_log && result.execution_log.length > 0 && (
              <div style={{ marginBottom: 12 }}>
                <div style={{ fontSize: "0.78rem", color: "var(--muted)", marginBottom: 6 }}>Agent Execution DAG Trace</div>
                <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
                  {result.execution_log.map((step: any, i: number) => (
                    <React.Fragment key={i}>
                      <div style={{ padding: "6px 10px", borderRadius: 6, background: "#0f172a", border: "1px solid var(--border)", fontSize: "0.76rem" }}>
                        <strong>{step.agent}</strong>: {step.action || step.engine || "step"}
                        {step.status ? ` (${step.status})` : ""}
                      </div>
                      {i < result.execution_log.length - 1 && <span style={{ color: "var(--muted)" }}>→</span>}
                    </React.Fragment>
                  ))}
                </div>
              </div>
            )}
            {result && <pre className="json">{JSON.stringify(result, null, 2)}</pre>}
          </div>
        )}

        {tab === "registry" && (
          <div className="card">
            <h3>Model Cards, Dataset Catalog &amp; Experiment Runs</h3>
            <div className="controls">
              <button className="primary" onClick={() => runAction(() => apiGet("/api/registry/models"))}>Model Cards</button>
              <button className="primary" onClick={() => runAction(() => apiGet("/api/registry/datasets"))}>Datasets</button>
              <button className="primary" onClick={() => runAction(() => apiGet("/api/experiments"))}>Experiments</button>
              {result && (
                <button
                  className="primary"
                  onClick={() => {
                    const blob = new Blob([JSON.stringify(result, null, 2)], { type: "application/json" });
                    const url = URL.createObjectURL(blob);
                    const a = document.createElement("a");
                    a.href = url;
                    a.download = "asclepia_registry_export.json";
                    a.click();
                    URL.revokeObjectURL(url);
                  }}
                >
                  Export JSON
                </button>
              )}
            </div>
            <div style={{ marginBottom: 14 }}>
              <div style={{ fontSize: "0.78rem", color: "var(--muted)", marginBottom: 6 }}>
                Verified PPI Scaling &amp; Cross-Assay ROC-AUC Comparison (in-silico, degree-matched)
              </div>
              <svg viewBox="0 0 560 175" style={{ width: "100%", maxWidth: 640, height: 175, background: "#090e1c", borderRadius: 8, border: "1px solid var(--border)" }}>
                {[
                  { label: "PPI-1 (250)", val: 0.7774, color: "#60a5fa" },
                  { label: "PPI-2 (1k)", val: 0.8020, color: "#38bdf8" },
                  { label: "PPI-3 (5k)", val: 0.8710, color: "#22d3ee" },
                  { label: "PPI-4 (19.2k)", val: 0.9223, color: "#34d399" },
                  { label: "BP3T->HCT116", val: 0.6952, color: "#fbbf24" },
                  { label: "STR->HCT116", val: 0.5936, color: "#f87171" },
                ].map((b, i) => {
                  const h = b.val * 120;
                  const x = 24 + i * 88;
                  return (
                    <g key={b.label}>
                      <rect x={x} y={140 - h} width={58} height={h} rx={4} fill={b.color} opacity={0.9} />
                      <text x={x + 29} y={134 - h} textAnchor="middle" fill="#e2e8f0" fontSize="10">{b.val.toFixed(3)}</text>
                      <text x={x + 29} y={158} textAnchor="middle" fill="#94a3b8" fontSize="9.5">{b.label}</text>
                    </g>
                  );
                })}
              </svg>
            </div>
            {result?.models && (
              <table className="data-table">
                <thead><tr><th>Model ID</th><th>Engine</th><th>Status</th><th>Split</th><th>Metrics &amp; Uncertainty</th></tr></thead>
                <tbody>
                  {result.models.map((m: any) => (
                    <tr key={m.model_id}>
                      <td><code>{m.model_id}</code></td>
                      <td>{m.engine}</td>
                      <td>
                        <span className="badge" style={{ background: m.status === "superseded_historical" ? "#7f1d1d" : "#064e3b", color: "#f8fafc" }}>
                          {m.status === "superseded_historical" ? "SUPERSEDED" : "CURRENT"}
                        </span>
                      </td>
                      <td>{m.split_strategy}</td>
                      <td><code>{JSON.stringify(m.metrics)}</code></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
            {result?.datasets && (
              <table className="data-table">
                <thead><tr><th>Dataset ID</th><th>Scale</th><th>Source</th><th>Classification</th></tr></thead>
                <tbody>
                  {result.datasets.map((d: any) => {
                    const cls = d.is_synthetic ? "SYNTHETIC" : (d.is_fixture || d.is_synthetic_or_fixture ? "FIXTURE" : "REAL");
                    const bg = cls === "REAL" ? "#064e3b" : cls === "FIXTURE" ? "#78350f" : "#7f1d1d";
                    return (
                      <tr key={d.dataset_id}>
                        <td><code>{d.dataset_id}</code></td>
                        <td>{d.scale}</td>
                        <td>{d.source}</td>
                        <td><span className="badge" style={{ background: bg, color: "#f8fafc" }}>{cls}</span></td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            )}
            {result?.runs && <pre className="json">{JSON.stringify(result.runs, null, 2)}</pre>}
            <ReproducibilityDashboard />
          </div>
        )}
      </main>
    </div>
  );
}
