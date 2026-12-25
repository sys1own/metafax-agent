"use strict";
/* The one display-formatting layer of the web UI. Its output is screen text only: it is never written into an
   input, never sent to the API and never applied to a sealed file.

     formatMetric    physical quantities: 4 decimals; scientific notation below 1e-3 and from 1e5.
     formatGap       MitM distance: always 4 decimals, an exact zero is "0.0000".
     formatError     residuals and parity deltas: an exact zero is "0" and tiny values are never rounded away.
     formatExact     values the user supplied: up to 12 significant digits, float noise removed.
     formatTick      chart axes: only as many decimals as the tick spacing needs.
     formatUsd       spend: 4 decimals; caps: 2 decimals (4 when 2 would change the value).
     formatPercent   1 decimal.  formatClock: 02:15.  formatLength: nm with 2 decimals. */
(function (root) {
  const DASH = "\u2014";
  const SCI_BELOW = 1e-3;
  const SCI_FROM = 1e5;
  const NOISE = 1e-12;
  const NUMERIC = /^[-+]?(\d+(\.\d*)?|\.\d+)(e[-+]?\d+)?$/i;

  function toNumber(v) {
    if (typeof v === "number") return v;
    if (typeof v === "string" && NUMERIC.test(v.trim())) return Number(v);
    return NaN;
  }
  function special(x) {
    if (Number.isNaN(x)) return DASH;
    if (x === Infinity) return "\u221E";
    if (x === -Infinity) return "-\u221E";
    return null;
  }
  const trimZeros = (s) => (s.includes(".") ? s.replace(/0+$/, "").replace(/\.$/, "") : s);
  const unsignZero = (s) => (Number(s) === 0 ? s.replace(/^-/, "") : s);
  const scientific = (x) => x.toExponential(2);

  function formatMetric(value, opts = {}) {
    let x = toNumber(value);
    const bad = special(x);
    if (bad !== null) return bad;
    if (x === 0 || Math.abs(x) < (opts.noise === undefined ? NOISE : opts.noise)) x = 0;
    const a = Math.abs(x);
    if (x !== 0 && (a < SCI_BELOW || Number(a.toFixed(4)) >= SCI_FROM)) return scientific(x);
    const s = x.toFixed(4);
    return opts.compact ? trimZeros(s) : s;
  }
  function formatGap(value) {
    const x = toNumber(value);
    return special(x) !== null ? special(x) : unsignZero(x.toFixed(4));
  }
  const formatError = (value) => (toNumber(value) === 0 ? "0" : formatMetric(value, { noise: 0 }));
  function formatExact(value) {
    const x = toNumber(value);
    const bad = special(x);
    if (bad !== null) return bad;
    return x === 0 ? "0" : String(Number(x.toPrecision(12)));
  }
  function formatTick(value, step) {
    let x = toNumber(value);
    const bad = special(x);
    if (bad !== null) return bad;
    const s = Math.abs(toNumber(step));
    if (Math.abs(x) < (s > 0 ? Math.min(NOISE, s / 1e6) : NOISE)) x = 0;
    if (x === 0) return "0";
    const a = Math.abs(x);
    if (a >= SCI_FROM || a < SCI_BELOW) return scientific(x);
    let d = 4;
    if (s > 0 && Number.isFinite(s)) {
      d = 0;
      while (d < 6 && Math.abs(s * 10 ** d - Math.round(s * 10 ** d)) > 1e-6) d += 1;
    }
    return unsignZero(x.toFixed(d));
  }
  function formatUsd(value, opts = {}) {
    let x = toNumber(value);
    const bad = special(x);
    if (bad !== null) return bad;
    if (x === 0 || Math.abs(x) < NOISE) x = 0;
    const sign = x < 0 ? "-" : "";
    const a = Math.abs(x);
    if (a !== 0 && a < 0.00005) return `${sign}<$0.0001`;
    const cents = opts.kind === "cap" && Math.abs(a - Math.round(a * 100) / 100) < 1e-9;
    return `${sign}$${a.toFixed(cents ? 2 : 4)}`;
  }
  function formatPercent(value) {
    const x = toNumber(value);
    return special(x) !== null ? special(x) : `${unsignZero((x * 100).toFixed(1))}%`;
  }
  function formatClock(seconds) {
    const x = toNumber(seconds);
    if (!Number.isFinite(x)) return DASH;
    const t = Math.max(0, Math.floor(x));
    const two = (n) => String(n).padStart(2, "0");
    const h = Math.floor(t / 3600);
    return `${h ? `${h}:` : ""}${two(Math.floor((t % 3600) / 60))}:${two(t % 60)}`;
  }
  function formatLength(nm) {
    const x = toNumber(nm);
    return special(x) !== null ? special(x) : `${unsignZero(trimZeros(x.toFixed(2)))} nm`;
  }
  // Display-only tidy-up of server log lines: uniform USD and no float noise. Hashes and ids never match.
  function formatText(text) {
    return String(text ?? "")
      .replace(/\$(\d+(?:\.\d+)?(?:e[-+]?\d+)?)(?![\w$])/gi, (_m, n) => formatUsd(Number(n)))
      .replace(/(?<![\w.$])-?\d+\.\d{10,}(?:e[-+]?\d+)?(?!\w|\.\d)/gi, (m) => formatMetric(Number(m), { compact: true }))
      .replace(/(?<![\w.-])-(0(?:\.0+)?)(?!\w|\.\d)/g, "$1");
  }

  const api = { formatMetric, formatGap, formatError, formatExact, formatTick, formatUsd, formatPercent, formatClock, formatLength, formatText };
  root.MetafaxFormat = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof window !== "undefined" ? window : globalThis);
