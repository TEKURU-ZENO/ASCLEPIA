/**
 * Offline-safe interactive 3D C-alpha Protein Structure Viewer (ASCLEPIA v5.0.0).
 *
 * Fetches real cached RCSB crystal PDB coordinates from GET /api/v1/protein/structure/{gene}
 * and renders a mouse-draggable, zoomable 3D backbone on HTML5 Canvas (zero external CDN dependency).
 */

import React, { useEffect, useRef, useState } from "react";
import { apiGet } from "../api";

interface CAAtom {
  chain: string;
  resseq: number;
  resname: string;
  x: number;
  y: number;
  z: number;
  bfactor: number;
}

export const ProteinStructureViewer: React.FC<{ defaultGene?: string; highlightRes?: number }> = ({
  defaultGene = "KRAS",
  highlightRes = 12,
}) => {
  const [gene, setGene] = useState(defaultGene);
  const [atoms, setAtoms] = useState<CAAtom[]>([]);
  const [pdbId, setPdbId] = useState("");
  const [rotX, setRotX] = useState(0.35);
  const [rotY, setRotY] = useState(0.45);
  const [zoom, setZoom] = useState(1.0);
  const [drag, setDrag] = useState<{ x: number; y: number } | null>(null);
  const [err, setErr] = useState("");
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    setErr("");
    apiGet(`/api/v1/protein/structure/${gene}`)
      .then((res: any) => {
        setAtoms(res.ca_atoms || []);
        setPdbId(res.pdb_id || "");
      })
      .catch((e: any) => {
        setAtoms([]);
        setErr(String(e));
      });
  }, [gene]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || atoms.length === 0) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const w = canvas.width;
    const h = canvas.height;
    ctx.fillStyle = "#060a14";
    ctx.fillRect(0, 0, w, h);

    // Center coordinates
    const cx = atoms.reduce((s, a) => s + a.x, 0) / atoms.length;
    const cy = atoms.reduce((s, a) => s + a.y, 0) / atoms.length;
    const cz = atoms.reduce((s, a) => s + a.z, 0) / atoms.length;
    const cosY = Math.cos(rotY), sinY = Math.sin(rotY);
    const cosX = Math.cos(rotX), sinX = Math.sin(rotX);
    const maxR = Math.max(10, ...atoms.map((a) => Math.hypot(a.x - cx, a.y - cy, a.z - cz)));
    const scale = (Math.min(w, h) * 0.42 * zoom) / maxR;

    const proj = atoms.map((a) => {
      const dx = a.x - cx, dy = a.y - cy, dz = a.z - cz;
      const rx = dx * cosY - dz * sinY;
      const rz1 = dx * sinY + dz * cosY;
      const ry = dy * cosX - rz1 * sinX;
      const rz = dy * sinX + rz1 * cosX;
      return { ...a, px: w / 2 + rx * scale, py: h / 2 + ry * scale, pz: rz };
    });

    // Draw backbone segments
    for (let i = 1; i < proj.length; i++) {
      if (proj[i].chain !== proj[i - 1].chain) continue;
      const bf = Math.min(1, proj[i].bfactor / 60);
      ctx.strokeStyle = `rgb(${Math.round(56 + 180 * bf)}, ${Math.round(189 - 80 * bf)}, ${Math.round(248 - 140 * bf)})`;
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      ctx.moveTo(proj[i - 1].px, proj[i - 1].py);
      ctx.lineTo(proj[i].px, proj[i].py);
      ctx.stroke();
    }

    // Highlight selected residue
    for (const p of proj) {
      if (p.resseq === highlightRes) {
        ctx.fillStyle = "#f43f5e";
        ctx.beginPath();
        ctx.arc(p.px, p.py, 5.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = "#fde68a";
        ctx.font = "11px monospace";
        ctx.fillText(`${p.resname}${p.resseq} (${p.chain})`, p.px + 7, p.py - 4);
      }
    }
  }, [atoms, rotX, rotY, zoom, highlightRes]);

  return (
    <div style={{ marginTop: 14, borderTop: "1px solid #334155", paddingTop: 12 }}>
      <div className="controls" style={{ justifyContent: "space-between" }}>
        <strong>3D Crystal PDB Viewer (Interactive Cα Backbone)</strong>
        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
          <select value={gene} onChange={(e) => setGene(e.target.value)}>
            <option value="KRAS">KRAS (4OBE)</option>
            <option value="TP53">TP53 (1TUP)</option>
            <option value="BRAF">BRAF (4MNF)</option>
            <option value="EGFR">EGFR (1M17)</option>
          </select>
          <input type="range" min={0.5} max={2.5} step={0.1} value={zoom} onChange={(e) => setZoom(Number(e.target.value))} />
        </div>
      </div>
      {err && <div style={{ color: "#f87171", fontSize: 12 }}>{err}</div>}
      <canvas
        ref={canvasRef}
        width={620}
        height={320}
        style={{ width: "100%", maxWidth: 620, borderRadius: 8, border: "1px solid #334155", cursor: "grab", marginTop: 8 }}
        onMouseDown={(e) => setDrag({ x: e.clientX, y: e.clientY })}
        onMouseUp={() => setDrag(null)}
        onMouseLeave={() => setDrag(null)}
        onMouseMove={(e) => {
          if (!drag) return;
          setRotY((r) => r + (e.clientX - drag.x) * 0.01);
          setRotX((r) => r + (e.clientY - drag.y) * 0.01);
          setDrag({ x: e.clientX, y: e.clientY });
        }}
      />
      <div style={{ fontSize: 11, opacity: 0.75, marginTop: 4 }}>
        Drag to rotate · Slide to zoom · PDB: {pdbId || "—"} ({atoms.length} Cα atoms) · Colored by B-factor (blue=ordered, warm=flexible) · Highlight: res {highlightRes}
      </div>
    </div>
  );
};
