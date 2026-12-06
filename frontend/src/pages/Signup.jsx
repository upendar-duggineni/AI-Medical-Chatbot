import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext.jsx";

export default function Signup() {
  const { signup } = useAuth();
  const navigate = useNavigate();

  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [submitting, setSubmitting] = useState(false);

  async function onSubmit(e) {
    e.preventDefault();
    if (submitting) return;
    setError("");
    setSubmitting(true);
    try {
      await signup(email.trim(), password, name.trim());
      navigate("/chat", { replace: true });
    } catch (err) {
      setError(err.message || "Signup failed");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="grid min-h-screen place-items-center px-6 py-10">
      <form
        onSubmit={onSubmit}
        className="w-full max-w-sm flex flex-col gap-4 rounded-2xl border border-line bg-surface/95 p-7 shadow-card backdrop-blur"
      >
        <div>
          <h1 className="font-display text-2xl font-extrabold tracking-tight">
            Create your account
          </h1>
          <p className="mt-1 text-sm text-muted">
            Takes a few seconds. No email verification in local dev.
          </p>
        </div>

        {error && (
          <div className="rounded-lg border border-rose-400/40 bg-rose-900/20 px-3 py-2 text-sm text-rose-200">
            {error}
          </div>
        )}

        <label className="flex flex-col gap-1.5 text-xs text-muted">
          Name
          <input
            type="text"
            value={name}
            required
            maxLength={80}
            autoComplete="name"
            onChange={(e) => setName(e.target.value)}
            className="rounded-lg border border-line bg-bg px-3 py-2.5 text-base text-text focus:border-accent-strong focus:outline-none"
          />
        </label>
        <label className="flex flex-col gap-1.5 text-xs text-muted">
          Email
          <input
            type="email"
            value={email}
            required
            autoComplete="email"
            onChange={(e) => setEmail(e.target.value)}
            className="rounded-lg border border-line bg-bg px-3 py-2.5 text-base text-text focus:border-accent-strong focus:outline-none"
          />
        </label>
        <label className="flex flex-col gap-1.5 text-xs text-muted">
          Password
          <input
            type="password"
            value={password}
            required
            minLength={8}
            autoComplete="new-password"
            onChange={(e) => setPassword(e.target.value)}
            className="rounded-lg border border-line bg-bg px-3 py-2.5 text-base text-text focus:border-accent-strong focus:outline-none"
          />
        </label>

        <button type="submit" disabled={submitting} className="btn-primary mt-1">
          {submitting ? "Creating…" : "Create account"}
        </button>

        <p className="text-center text-sm text-muted">
          Already have an account?{" "}
          <Link to="/login" className="text-accent hover:underline">
            Sign in
          </Link>
        </p>
      </form>
    </div>
  );
}
