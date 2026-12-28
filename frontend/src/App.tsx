import React, { useEffect, useState } from "react";
import { apiGet, apiPost } from "./api";

type TabId =
  | "overview"
  | "genome"
  | "protein"
  | "cellular"
  | "multiomics"
  | "tissue"
  | "design"
  | "simulation"
  | "agents"
  | "registry";

const TABS: { id: TabId; label: string }[] = [
  { id: "overview", label: "System Overview" },
  { id: "genome", label: "01 Genome Explorer" },
  { id: "protein", label: "02 Protein & PPI" },
  { id: "cellular", label: "03 Cellular Simulator" },
  { id: "multiomics", label: "04 Multi-Omics Explorer" },
  { id: "tissue", label: "05 Spatial Tissue" },
  { id: "design", label: "06 Biological Design" },
  { id: "simulation", label: "07 Cross-Scale Sim" },
  { id: "agents", label: "Agentic Console" },
  { id: "registry", label: "Models & Datasets" },
];

export default function App() {
  const [tab, setTab] = useState<TabId>("overview");
  const [health, setHealth] = useState<any>(null);
  const [result, setResult] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [gene, setGene] = useState("KRAS");
  const [query, setQuery] = useState(
    "What biological effects might a KRAS variant have in tissue?"
  );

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
        <div className="banner">
          IN-SILICO RESEARCH PLATFORM — Outputs are computational predictions and hypotheses,
          not experimentally validated or clinical results.
        </div>

        {error && (
          <div className="card" style={{ borderColor: "var(--red)", marginBottom: 14 }}>
            <strong style={{ color: "var(--red)" }}>Error:</strong> {error}
          </div>
        )}

        {tab === "overview" && (
          <>
            <div className="grid">
              <div className="card">
                <h3>Platform Version</h3>
                <div className="metric">{health?.version ?? "1.0.0"}</div>
              </div>
              <div className="card">
                <h3>Core Engines Loaded</h3>
                <div className="metric">{health?.engines_loaded ?? 7}</div>
              </div>
              <div className="card">
                <h3>Knowledge Graph Nodes</h3>
                <div className="metric">{health?.kg_summary?.n_nodes ?? "—"}</div>
              </div>
              <div className="card">
                <h3>Knowledge Graph Edges</h3>
                <div className="metric">{health?.kg_summary?.n_edges ?? "—"}</div>
              </div>
            </div>
            <div className="card">
              <h3>Biological Hierarchy &amp; Engine Stack</h3>
              <p style={{ color: "var(--muted)", fontSize: "0.9rem", lineHeight: 1.6 }}>
                Genome (01) → Proteome (02) → Cell (03) ↔ Multi-Omics (04) → Tissue (05) →
                Biological Design (06) coordinated by System Integration (07), the Biological
                Knowledge Graph, and deterministic LangGraph multi-agent orchestration.
              </p>
            </div>
          </>
        )}

        {tab === "genome" && (
          <div className="card">
            <h3>Engine 01 — Genome &amp; Evolution Explorer</h3>
            <div className="controls">
              <select value={gene} onChange={(e) => setGene(e.target.value)}>
                <option value="KRAS">KRAS (c.35G&gt;A / p.G12D)</option>
                <option value="TP53">TP53 (R175H window)</option>
                <option value="BRAF">BRAF (V600E window)</option>
              </select>
              <button
                className="primary"
                disabled={loading}
                onClick={() =>
                  runAction(() => apiPost("/api/genome/analyze", { task: "annotate_variant", payload: { gene } }))
                }
              >
                {loading ? "Running..." : "Annotate Variant"}
              </button>
            </div>
            {result && <pre className="json">{JSON.stringify(result, null, 2)}</pre>}
          </div>
        )}

        {tab === "protein" && (
          <div className="card">
            <h3>Engine 02 — Protein Intelligence &amp; Node-Disjoint PPI</h3>
            <div className="controls">
              <button
                className="primary"
                disabled={loading}
                onClick={() =>
                  runAction(() =>
                    apiPost("/api/protein/analyze", { task: "ppi_train_eval", payload: { architecture: "graphsage", epochs: 50 } })
                  )
                }
              >
                {loading ? "Training..." : "Train & Evaluate GraphSAGE PPI"}
              </button>
              <button
                className="primary"
                disabled={loading}
                onClick={() =>
                  runAction(() =>
                    apiPost("/api/protein/analyze", { task: "mutation_effect", payload: { protein_id: "P01116", position: 12, alt_aa: "D" } })
                  )
                }
              >
                KRAS G12D Stability Proxy
              </button>
            </div>
            {result && <pre className="json">{JSON.stringify(result, null, 2)}</pre>}
          </div>
        )}

        {tab === "cellular" && (
          <div className="card">
            <h3>Engine 03 — Cellular Simulation (FBA + GPR KO + ODE)</h3>
            <div className="controls">
              <button
                className="primary"
                disabled={loading}
                onClick={() =>
                  runAction(() =>
                    apiPost("/api/cellular/simulate", { task: "simulate", payload: { knockout_genes: ["HK1"], ras_constitutive_boost: 0.6 } })
                  )
                }
              >
                {loading ? "Simulating..." : "Run Combined FBA + ODE Simulation"}
              </button>
            </div>
            {result?.results?.ode_trajectories && (
              <svg viewBox="0 0 600 180" style={{ width: "100%", height: 180, marginBottom: 12, background: "#090e1c", borderRadius: 8 }}>
                {["RAS_active", "ERK_active", "p53_active"].map((sp, sIdx) => {
                  const vals: number[] = result.results.ode_trajectories[sp] || [];
                  const colors = ["#38bdf8", "#f87171", "#34d399"];
                  const maxV = Math.max(1.0, ...vals);
                  const pts = vals.map((v, i) => `${(i / Math.max(vals.length - 1, 1)) * 580 + 10},${165 - (v / maxV) * 145}`).join(" ");
                  return <polyline key={sp} fill="none" stroke={colors[sIdx]} strokeWidth="2.2" points={pts} />;
                })}
              </svg>
            )}
            {result && <pre className="json">{JSON.stringify(result, null, 2)}</pre>}
          </div>
        )}

        {tab === "multiomics" && (
          <div className="card">
            <h3>Engine 04 — Multi-Omics PoE-VAE &amp; Contrastive Alignment</h3>
            <div className="controls">
              <button
                className="primary"
                disabled={loading}
                onClick={() =>
                  runAction(() => apiPost("/api/omics/integrate", { task: "integrate", payload: { n_samples: 120, epochs: 60 } }))
                }
              >
                {loading ? "Integrating..." : "Run Multimodal Integration"}
              </button>
            </div>
            {result?.results?.latent_projection_2d && (
              <svg viewBox="0 0 400 220" style={{ width: "100%", maxWidth: 520, height: 220, marginBottom: 12, background: "#090e1c", borderRadius: 8 }}>
                {result.results.latent_projection_2d.map((p: any, i: number) => {
                  const colors = ["#38bdf8", "#34d399", "#fbbf24", "#f87171"];
                  return (
                    <circle
                      key={i}
                      cx={200 + p.x * 45}
                      cy={110 - p.y * 45}
                      r={4.5}
                      fill={colors[p.cluster % colors.length]}
                      opacity={0.85}
                    />
                  );
                })}
              </svg>
            )}
            {result && <pre className="json">{JSON.stringify(result, null, 2)}</pre>}
          </div>
        )}

        {tab === "tissue" && (
          <div className="card">
            <h3>Engine 05 — Spatial Tissue Microenvironment</h3>
            <div className="controls">
              <button
                className="primary"
                disabled={loading}
                onClick={() =>
                  runAction(() => apiPost("/api/tissue/analyze", { task: "analyze", payload: { grid_size: 10, epochs: 60 } }))
                }
              >
                {loading ? "Analyzing..." : "Analyze Spatial Tissue Grid"}
              </button>
            </div>
            {result?.results?.spots && (
              <svg viewBox="0 0 320 320" style={{ width: 280, height: 280, marginBottom: 12, background: "#090e1c", borderRadius: 8 }}>
                {result.results.spots.map((s: any, i: number) => {
                  const color =
                    s.pred_domain === "tumor_core" ? "#f87171" : s.pred_domain === "immune_niche" ? "#34d399" : "#60a5fa";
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
              <button
                className="primary"
                disabled={loading}
                onClick={() =>
                  runAction(() =>
                    apiPost("/api/design/evaluate", {
                      task: "generate_candidates",
                      payload: { preserved_motif: "GAGGVGKS", n_candidates: 6, generations: 8 },
                    })
                  )
                }
              >
                {loading ? "Optimizing..." : "Generate Ranked Candidates"}
              </button>
            </div>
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
                <option value="UNKNOWN_GENE">UNKNOWN_GENE (test graceful halt)</option>
              </select>
              <button
                className="primary"
                disabled={loading}
                onClick={() =>
                  runAction(() =>
                    apiPost("/api/simulation/run", {
                      task: "mutation_to_phenotype",
                      payload: { gene, include_tissue: false, include_multiomics: false },
                    })
                  )
                }
              >
                {loading ? "Propagating..." : "Run Cross-Scale Simulation"}
              </button>
            </div>
            {result?.results?.transitions && (
              <div style={{ marginBottom: 12 }}>
                {result.results.transitions.map((t: any, i: number) => (
                  <span key={i} className={`badge ${t.status}`}>
                    {t.source_scale} → {t.target_scale}: {t.status}
                  </span>
                ))}
              </div>
            )}
            {result && <pre className="json">{JSON.stringify(result, null, 2)}</pre>}
          </div>
        )}

        {tab === "agents" && (
          <div className="card">
            <h3>LangGraph Agentic Research Console</h3>
            <div className="controls">
              <input
                style={{ flex: 1, minWidth: 280 }}
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Ask a biological research question..."
              />
              <button
                className="primary"
                disabled={loading}
                onClick={() => runAction(() => apiPost("/api/agents/query", { query }))}
              >
                {loading ? "Executing..." : "Run Agent Workflow"}
              </button>
            </div>
            {result?.executive_summary && (
              <div className="card" style={{ marginBottom: 12, background: "#0f172a" }}>
                <strong>Executive Summary:</strong> {result.executive_summary}
              </div>
            )}
            {result && <pre className="json">{JSON.stringify(result, null, 2)}</pre>}
          </div>
        )}

        {tab === "registry" && (
          <div className="card">
            <h3>Model Cards, Datasets &amp; Experiment History</h3>
            <div className="controls">
              <button className="primary" onClick={() => runAction(() => apiGet("/api/registry/models"))}>
                Load Model Cards
              </button>
              <button className="primary" onClick={() => runAction(() => apiGet("/api/registry/datasets"))}>
                Load Dataset Catalog
              </button>
              <button className="primary" onClick={() => runAction(() => apiGet("/api/experiments"))}>
                Load Experiment Runs
              </button>
            </div>
            {result && <pre className="json">{JSON.stringify(result, null, 2)}</pre>}
          </div>
        )}
      </main>
    </div>
  );
}
