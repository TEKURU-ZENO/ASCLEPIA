/**
 * Unified Research Workspace & Project Explorer (ASCLEPIA v4.2.0).
 *
 * Implements the full lifecycle:
 *   Project selection -> Natural-language question -> Plan Preview ->
 *   Explicit User Approval -> Execute -> CrossScaleDAG / Critic Panel ->
 *   Persistent Experiment History & Reproducible JSON Report Download.
 */

import React, { useEffect, useState } from "react";
import { apiGet, apiPost } from "../api";
import { CrossScaleDAG } from "./CrossScaleDAG";

interface Project {
  project_id: string;
  name: string;
  description: string;
}

interface Experiment {
  experiment_id: string;
  title: string;
  workflow_type: string;
  status: string;
  sha256: string;
  created_at: string;
  critic: { passed: boolean; findings: { severity: string; rule: string; message: string }[] };
  result: any;
}

export const ResearchWorkspace: React.FC = () => {
  const [projects, setProjects] = useState<Project[]>([]);
  const [activeProject, setActiveProject] = useState<string>("");
  const [newPrjName, setNewPrjName] = useState<string>("");
  const [question, setQuestion] = useState<string>("Analyze KRAS G12D variant consequence across scales");
  const [plan, setPlan] = useState<any>(null);
  const [approved, setApproved] = useState<boolean>(false);
  const [activeExp, setActiveExp] = useState<Experiment | null>(null);
  const [experiments, setExperiments] = useState<Experiment[]>([]);
  const [busy, setBusy] = useState<boolean>(false);
  const [error, setError] = useState<string>("");

  const loadProjects = async () => {
    try {
      const res: any = await apiGet("/api/v1/projects");
      const list: Project[] = res.projects || [];
      setProjects(list);
      if (list.length > 0 && !activeProject) {
        setActiveProject(list[0].project_id);
      }
    } catch (e: any) {
      setError(String(e));
    }
  };

  const loadExperiments = async (pid: string) => {
    if (!pid) return;
    try {
      const res: any = await apiGet(`/api/v1/projects/${pid}/experiments`);
      setExperiments(res.experiments || []);
    } catch {
      setExperiments([]);
    }
  };

  useEffect(() => {
    loadProjects();
  }, []);

  useEffect(() => {
    if (activeProject) loadExperiments(activeProject);
  }, [activeProject]);

  const handleCreateProject = async () => {
    if (!newPrjName.trim()) return;
    setError("");
    const prj: any = await apiPost("/api/v1/projects", { name: newPrjName.trim(), description: "Research workspace project" });
    setNewPrjName("");
    await loadProjects();
    setActiveProject(prj.project_id);
  };

  const handlePreviewPlan = async () => {
    setBusy(true);
    setError("");
    setApproved(false);
    try {
      const p = await apiPost("/api/v1/research/plan", { question, project_id: activeProject || undefined });
      setPlan(p);
    } catch (e: any) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleExecute = async () => {
    if (!activeProject || !approved) return;
    setBusy(true);
    setError("");
    try {
      const res: any = await apiPost("/api/v1/research/execute", {
        question,
        project_id: activeProject,
        approved: true,
        workflow_type: plan?.workflow_type,
        gene: plan?.detected_gene || "KRAS",
        cohort: plan?.cohort || "tcga_brca",
      });
      setActiveExp(res.experiment);
      await loadExperiments(activeProject);
    } catch (e: any) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  };

  const downloadReport = (exp: Experiment) => {
    const blob = new Blob([JSON.stringify(exp, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${exp.experiment_id}_report.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="card">
      <h3>Unified Research Workspace (v4.2.0)</h3>
      {error && <div style={{ color: "#f87171", marginBottom: 8 }}>{error}</div>}

      <div className="controls" style={{ marginBottom: 14 }}>
        <select value={activeProject} onChange={(e) => setActiveProject(e.target.value)}>
          <option value="">-- Select Project --</option>
          {projects.map((p) => (
            <option key={p.project_id} value={p.project_id}>{p.name}</option>
          ))}
        </select>
        <input
          placeholder="New project name..."
          value={newPrjName}
          onChange={(e) => setNewPrjName(e.target.value)}
          style={{ padding: "6px 10px", borderRadius: 6, background: "#0f172a", color: "#e2e8f0", border: "1px solid #334155" }}
        />
        <button onClick={handleCreateProject}>Create Project</button>
      </div>

      <div style={{ display: "flex", gap: 8, marginBottom: 12 }}>
        <input
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask a biological research question..."
          style={{ flex: 1, padding: "8px 12px", borderRadius: 6, background: "#0f172a", color: "#e2e8f0", border: "1px solid #334155" }}
        />
        <button className="primary" disabled={busy} onClick={handlePreviewPlan}>Preview Plan</button>
      </div>

      {plan && (
        <div style={{ border: "1px solid #334155", borderRadius: 8, padding: 12, marginBottom: 14, fontSize: 13 }}>
          <div><strong>Proposed Workflow:</strong> {plan.workflow_type}</div>
          <div><strong>Scales:</strong> {plan.scales_spanned.join(" → ")}</div>
          <div><strong>Engines:</strong> {plan.engines_selected.join(", ")}</div>
          <div><strong>Datasets:</strong> {plan.datasets.join(", ")}</div>
          <label style={{ display: "flex", gap: 6, alignItems: "center", marginTop: 8 }}>
            <input type="checkbox" checked={approved} onChange={(e) => setApproved(e.target.checked)} />
            Approve plan execution (in-silico only; unsupported hops will halt honestly)
          </label>
          <button
            className="primary"
            disabled={!approved || !activeProject || busy}
            onClick={handleExecute}
            style={{ marginTop: 8 }}
          >
            Execute Approved Plan
          </button>
        </div>
      )}

      {activeExp && (
        <div style={{ marginTop: 14 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <strong>Experiment: {activeExp.experiment_id} · Status: {activeExp.status}</strong>
            <button onClick={() => downloadReport(activeExp)}>Export JSON Report</button>
          </div>
          <div style={{ fontSize: 12, marginTop: 6, color: activeExp.critic.passed ? "#4ade80" : "#f87171" }}>
            ScientificCriticAgent: {activeExp.critic.passed ? "PASSED" : "BLOCKED"} ({activeExp.critic.findings.length} findings) · SHA-256: {activeExp.sha256.slice(0, 16)}…
          </div>
          {activeExp.result?.transitions && (
            <CrossScaleDAG queryEntity={activeExp.result.query_entity || activeExp.title} transitions={activeExp.result.transitions} />
          )}
          {!activeExp.result?.transitions && (
            <pre className="json">{JSON.stringify(activeExp.result, null, 2)}</pre>
          )}
        </div>
      )}

      {experiments.length > 0 && (
        <div style={{ marginTop: 18 }}>
          <h4>Project Experiment History ({experiments.length})</h4>
          <table className="data-table">
            <thead>
              <tr><th>ID</th><th>Title</th><th>Workflow</th><th>Status</th><th>Critic</th><th>SHA</th></tr>
            </thead>
            <tbody>
              {experiments.map((e) => (
                <tr key={e.experiment_id} style={{ cursor: "pointer" }} onClick={() => setActiveExp(e)}>
                  <td>{e.experiment_id}</td>
                  <td>{e.title}</td>
                  <td>{e.workflow_type}</td>
                  <td>{e.status}</td>
                  <td>{e.critic.passed ? "PASS" : "BLOCK"}</td>
                  <td>{e.sha256.slice(0, 10)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
};
