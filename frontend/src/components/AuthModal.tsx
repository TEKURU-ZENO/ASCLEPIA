/**
 * Sign-in / Sign-up modal wired to /api/v1/auth/* (ASCLEPIA v5.0.0).
 * Keeps anonymous local_researcher dev mode when signed out.
 */

import React, { useEffect, useState } from "react";
import { apiGet, apiPost, getAuthToken, setAuthToken } from "../api";

export const AuthModal: React.FC = () => {
  const [open, setOpen] = useState(false);
  const [mode, setMode] = useState<"login" | "register">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [displayName, setDisplayName] = useState("");
  const [user, setUser] = useState<any>(null);
  const [err, setErr] = useState("");

  useEffect(() => {
    if (getAuthToken()) {
      apiGet("/api/v1/auth/me").then(setUser).catch(() => setAuthToken(null));
    }
  }, []);

  const submit = async () => {
    setErr("");
    try {
      const path = mode === "login" ? "/api/v1/auth/login" : "/api/v1/auth/register";
      const body = mode === "login" ? { email, password } : { email, password, display_name: displayName };
      const res: any = await apiPost(path, body);
      setAuthToken(res.token);
      setUser(res);
      setOpen(false);
    } catch (e: any) {
      setErr(String(e));
    }
  };

  const logout = () => {
    setAuthToken(null);
    setUser(null);
  };

  return (
    <>
      <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
        {user ? (
          <>
            <span style={{ fontSize: 12, opacity: 0.85 }}>{user.display_name || user.email}</span>
            <button onClick={logout} style={{ padding: "4px 8px", fontSize: 12 }}>Sign Out</button>
          </>
        ) : (
          <button onClick={() => setOpen(true)} style={{ padding: "4px 10px", fontSize: 12 }}>
            Sign In (Local)
          </button>
        )}
      </div>
      {open && (
        <div
          style={{
            position: "fixed",
            inset: 0,
            background: "rgba(0,0,0,0.65)",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            zIndex: 1000,
          }}
        >
          <div className="card" style={{ width: 340, padding: 20 }}>
            <h3 style={{ marginTop: 0 }}>{mode === "login" ? "Sign In" : "Create Researcher Account"}</h3>
            {err && <div style={{ color: "#f87171", fontSize: 12, marginBottom: 8 }}>{err}</div>}
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              <input placeholder="Email" value={email} onChange={(e) => setEmail(e.target.value)} style={{ padding: 8, borderRadius: 6, background: "#0f172a", color: "#e2e8f0", border: "1px solid #334155" }} />
              {mode === "register" && (
                <input placeholder="Display name" value={displayName} onChange={(e) => setDisplayName(e.target.value)} style={{ padding: 8, borderRadius: 6, background: "#0f172a", color: "#e2e8f0", border: "1px solid #334155" }} />
              )}
              <input placeholder="Password (min 6 chars)" type="password" value={password} onChange={(e) => setPassword(e.target.value)} style={{ padding: 8, borderRadius: 6, background: "#0f172a", color: "#e2e8f0", border: "1px solid #334155" }} />
              <div style={{ display: "flex", gap: 8, marginTop: 6 }}>
                <button className="primary" onClick={submit}>{mode === "login" ? "Login" : "Register"}</button>
                <button onClick={() => setMode(mode === "login" ? "register" : "login")}>
                  {mode === "login" ? "Need account?" : "Have account?"}
                </button>
                <button onClick={() => setOpen(false)}>Close</button>
              </div>
            </div>
          </div>
        </div>
      )}
    </>
  );
};
