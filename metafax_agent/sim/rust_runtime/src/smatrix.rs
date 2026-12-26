//! Balanced-tree Redheffer S-matrix, band certification with bounded sub-box bisection.
use crate::cplx::{C, ONE, ZERO};
use crate::enclosure::{Affine, Field, Taylor};

#[derive(Clone, Copy)]
pub struct Layer {
    pub eta: C,
    /// phase per unit length per unit wavenumber
    pub k: C,
    pub d: f64,
    /// thickness half-width of the tolerance box
    pub h: f64,
    /// Nevot-Croce / Debye-Waller rms roughness of the interface below this layer
    pub sigma: f64,
}

#[derive(Clone)]
pub struct Stack {
    pub eta0: C,
    pub eta_s: C,
    pub layers: Vec<Layer>,
}

type S<F> = [F; 4]; // S11, S12, S21, S22

fn star<F: Field>(p: &S<F>, q: &S<F>) -> Option<S<F>> {
    let [a11, a12, a21, a22] = p;
    let [b11, b12, b21, b22] = q;
    let d = a22.mul(b11).scale(-ONE).plus_one();
    let x = a21.div(&d)?;
    let y = b12.div(&d)?;
    Some([a11.add(&a12.mul(b11).mul(&x)), a12.mul(&y), b21.mul(&x), b22.add(&b21.mul(a22).mul(&y))])
}

fn tree<F: Field>(e: &[S<F>]) -> Option<S<F>> {
    if e.len() == 1 {
        return Some(e[0].clone());
    }
    let m = e.len() / 2;
    star(&tree(&e[..m])?, &tree(&e[m..])?)
}

/// (r, t_forward, t_backward) with Debye-Waller damping of reflection only (keeps passivity).
fn interface(a: C, b: C, ka: C, kb: C, sigma: f64, nu0: f64, dnu: f64) -> (C, C, C, f64) {
    let mut r = (a - b) / (a + b);
    let tab = a.scale(2.0) / (a + b);
    let tba = b.scale(2.0) / (a + b);
    let mut widen = 0.0;
    if sigma > 0.0 {
        let f = |nu: f64| (ka * kb).scale(-2.0 * sigma * sigma * nu * nu).exp();
        widen = r.abs() * (f(nu0 - dnu) - f(nu0)).abs().max((f(nu0 + dnu) - f(nu0)).abs());
        r = r * f(nu0);
    }
    (r, tab, tba, widen)
}

/// Global S-matrix over the whole stack at wavenumber nu0 + dnu*eps_w.
pub fn solve<F: Field>(st: &Stack, nu0: f64, dnu: f64) -> Option<S<F>> {
    let n = st.layers.len();
    let nsym = n + 1;
    let w = n;
    let mut els: Vec<S<F>> = Vec::with_capacity(n + 1);
    let first_eta = st.layers.first().map_or(st.eta_s, |l| l.eta);
    let first_k = st.layers.first().map_or(ZERO, |l| l.k);
    let (r, tab, tba, wd) = interface(st.eta0, first_eta, first_k, first_k, 0.0, nu0, dnu);
    let c = |v: C| F::constant(nsym, v);
    els.push([c(r).widen(wd), c(tba), c(tab), c(-r).widen(wd)]);
    for (j, l) in st.layers.iter().enumerate() {
        let (next_eta, next_k) = st.layers.get(j + 1).map_or((st.eta_s, l.k), |m| (m.eta, m.k));
        let mut linear: Vec<(usize, C)> = Vec::new();
        if l.h > 0.0 {
            linear.push((j, l.k.scale(l.h * nu0)));
        }
        if dnu > 0.0 {
            linear.push((w, l.k.scale(l.d * dnu)));
        }
        let cross = if l.h > 0.0 && dnu > 0.0 { Some((j, w, l.k.scale(l.h * dnu))) } else { None };
        let p = F::expi(nsym, l.k.scale(l.d * nu0), &linear, cross);
        let (r, tab, tba, wd) = interface(l.eta, next_eta, l.k, next_k, l.sigma, nu0, dnu);
        // S_prop(j) * S_int(j, j+1) fused analytically: no division because S22 of propagation is zero
        let rr = c(r).widen(wd);
        els.push([p.mul(&p).mul(&rr), p.scale(tba), p.scale(tab), rr.scale(-ONE)]);
    }
    tree(&els)
}

#[derive(Clone, Copy, PartialEq)]
pub enum Prop {
    Reflectance,
    Transmittance,
    Absorption,
}

impl Stack {
    pub fn t_factor(&self) -> f64 {
        self.eta_s.re / self.eta0.re
    }
    /// Point (R, T); None on a singular interior resonance.
    pub fn nominal(&self, nu: f64, offsets: &[f64]) -> Option<(f64, f64)> {
        let mut st = self.clone();
        for (l, o) in st.layers.iter_mut().zip(offsets) {
            l.d += o;
        }
        for l in st.layers.iter_mut() {
            l.h = 0.0;
        }
        let s: S<C> = solve(&st, nu, 0.0)?;
        Some((s[0].power().0, s[2].power().0 * self.t_factor()))
    }
}

fn pick(prop: Prop, r: (f64, f64), t: (f64, f64)) -> (f64, f64) {
    match prop {
        Prop::Reflectance => (r.0.max(0.0), r.1.min(1.0)),
        Prop::Transmittance => (t.0.max(0.0), t.1.min(1.0)),
        Prop::Absorption => ((1.0 - r.1.min(1.0) - t.1.min(1.0)).max(0.0), (1.0 - r.0.max(0.0) - t.0.max(0.0)).min(1.0)),
    }
}

pub struct Bounds {
    pub r: (f64, f64),
    pub t: (f64, f64),
    pub sens: Vec<f64>,
}

/// Raw (unclipped) enclosure of |S11|^2 and the scaled |S21|^2 over the tolerance box.
pub fn enclose<F: Field>(st: &Stack, nu0: f64, dnu: f64, prop: Prop) -> Option<Bounds> {
    let s: S<F> = solve(st, nu0, dnu)?;
    let (rlo, rhi, rs) = s[0].power();
    let (tlo, thi, ts) = s[2].power();
    let k = st.t_factor();
    let sens: Vec<f64> = (0..st.layers.len())
        .map(|i| match prop {
            Prop::Reflectance => rs[i],
            Prop::Transmittance => ts[i] * k,
            Prop::Absorption => -(rs[i] + ts[i] * k),
        })
        .collect();
    Some(Bounds { r: (rlo, rhi), t: (tlo * k, thi * k), sens })
}

pub fn affine_bounds(st: &Stack, nu0: f64, dnu: f64) -> Option<Bounds> {
    enclose::<Affine>(st, nu0, dnu, Prop::Reflectance)
}
pub fn taylor_bounds(st: &Stack, nu0: f64, dnu: f64, prop: Prop) -> Option<Bounds> {
    enclose::<Taylor>(st, nu0, dnu, prop)
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Status {
    Certified,
    Refuted,
    Inconclusive,
}

pub struct Certificate {
    pub status: Status,
    /// worst certified enclosure bound on the threshold side (only meaningful when Certified)
    pub bound: f64,
    pub nominal_worst: f64,
    pub depth_used: u32,
    pub boxes: u32,
    pub ce_nu: f64,
    pub ce_value: f64,
    pub ce_offsets: Vec<f64>,
    pub sens: Vec<f64>,
}

pub struct Claim {
    pub prop: Prop,
    /// true for property >= threshold
    pub at_least: bool,
    pub threshold: f64,
}

impl Claim {
    fn margin(&self, v: f64) -> f64 {
        if self.at_least {
            v - self.threshold
        } else {
            self.threshold - v
        }
    }
    fn value(&self, st: &Stack, nu: f64, off: &[f64]) -> Option<f64> {
        let (r, t) = st.nominal(nu, off)?;
        Some(match self.prop {
            Prop::Reflectance => r,
            Prop::Transmittance => t,
            Prop::Absorption => 1.0 - r - t,
        })
    }
}

const WAVE_SPLITS: u32 = 3;
/// Above this many layers the Taylor model is slow and loose, so a lossless stack is proved by `polar_bounds`.
const DEEP_LAYERS: usize = 24;
const POLAR_SPLITS: u32 = 10;
const POLAR_PAD: f64 = 1e-12;
const PI: f64 = std::f64::consts::PI;
const TAU: f64 = std::f64::consts::TAU;

/// Real indices, real phases and smooth interfaces: every reflection coefficient is then real.
pub fn polar_applicable(st: &Stack) -> bool {
    st.eta0.im == 0.0
        && st.eta_s.im == 0.0
        && st.eta0.re > 0.0
        && st.eta_s.re >= 0.0
        && st.layers.iter().all(|l| {
            l.eta.im == 0.0 && l.k.im == 0.0 && l.eta.re > 0.0 && l.k.re > 0.0 && l.sigma == 0.0
        })
}

fn wrap(angle: f64) -> f64 {
    angle - TAU * (angle / TAU + 0.5).floor()
}

/// Is some `point + 2 pi k` inside [lo, hi]?
fn holds(lo: f64, hi: f64, point: f64) -> bool {
    point + TAU * ((lo - point) / TAU).ceil() <= hi
}

/// Image of the annular sector |z| in [a, b], arg z in mid +- half under w = (r + z) / (1 + r z), real |r| <= 1.
/// The modulus range is exact. The argument is harmonic on the sector, so its range is reached at the corners and
/// at the stationary points of the two arcs (it is monotone along the radial edges).
fn mobius(a: f64, b: f64, mid: f64, half: f64, r: f64) -> (f64, f64, f64, f64) {
    let s = r.abs();
    if s < 1e-15 {
        return (a, b, mid, half);
    }
    let full = half >= PI;
    let (lo, hi) = (mid - half, mid + half);
    let cmax = if full || holds(lo, hi, 0.0) { 1.0 } else { lo.cos().max(hi.cos()) };
    let cmin = if full || holds(lo, hi, PI) { -1.0 } else { lo.cos().min(hi.cos()) };
    let (low, high) = if r >= 0.0 { (r * cmin, r * cmax) } else { (r * cmax, r * cmin) };
    let square = |rho: f64, rc: f64| {
        let den = 1.0 + r * r * rho * rho + 2.0 * rho * rc;
        if den > 0.0 {
            (r * r + rho * rho + 2.0 * rho * rc) / den
        } else {
            1.0
        }
    };
    let mut floor = square(a, low).min(square(b, low));
    if low < 0.0 {
        // |w| first falls, then rises, as |z| grows
        let t = -low;
        let turn = (1.0 + r * r - ((1.0 + r * r).powi(2) - 4.0 * t * t).max(0.0).sqrt()) / (2.0 * t);
        if a < turn && turn < b {
            floor = floor.min(square(turn, low));
        }
    }
    let new_a = (floor.max(0.0).sqrt() - POLAR_PAD).max(0.0);
    let new_b = (square(a, high).max(square(b, high)).max(0.0).sqrt() + POLAR_PAD).min(1.0);

    let base = if r > 0.0 { 0.0 } else { PI };
    let psi = wrap(mid - base);
    let small = b < s; // |z| < |r|: the argument of r + z stays near that of r for every arg z
    let inside = !full && psi - half > -PI && psi + half < PI; // z cannot point towards -r
    if !(small || inside || (a > s && !full)) {
        return (new_a, new_b, 0.0, PI);
    }
    let (first, last) = if small && full {
        (base - PI, base + PI)
    } else if inside {
        (psi - half + base, psi + half + base)
    } else {
        (lo, hi)
    };
    let inside = inside || small;
    let (mut low_arg, mut high_arg) = (f64::INFINITY, f64::NEG_INFINITY);
    for rho in [a, b] {
        let mut angles = vec![first, last];
        let den = r * (1.0 + rho * rho);
        let turn = if den != 0.0 { -rho * (1.0 + r * r) / den } else { 2.0 };
        if (-1.0..=1.0).contains(&turn) {
            for root in [turn.acos(), -turn.acos()] {
                let at = root + TAU * ((first - root) / TAU).ceil();
                if at <= last {
                    angles.push(at);
                }
            }
        }
        for theta in angles {
            let top = if inside {
                let p = theta - base;
                base + (rho / s * p.sin()).atan2(1.0 + rho / s * p.cos())
            } else {
                theta + (-r / rho * theta.sin()).atan2(1.0 + r / rho * theta.cos())
            };
            let arg = top - (r * rho * theta.sin()).atan2(1.0 + r * rho * theta.cos());
            low_arg = low_arg.min(arg);
            high_arg = high_arg.max(arg);
        }
    }
    (new_a, new_b, wrap((low_arg + high_arg) / 2.0), (high_arg - low_arg) / 2.0 + POLAR_PAD)
}

/// Rigorous range of R over the wavenumber interval and the thickness box of a lossless stack.
/// The input reflection coefficient is carried from the substrate up as modulus and argument intervals. Each layer
/// thickness enters exactly once, so depth does not compound the dependency error.
pub fn polar_bounds(st: &Stack, nu_lo: f64, nu_hi: f64) -> (f64, f64) {
    let mut etas = vec![st.eta0.re];
    etas.extend(st.layers.iter().map(|l| l.eta.re));
    etas.push(st.eta_s.re);
    let n = st.layers.len();
    let r = (etas[n] - etas[n + 1]) / (etas[n] + etas[n + 1]);
    let (mut a, mut b) = (r.abs(), r.abs());
    let (mut mid, mut half) = (if r >= 0.0 { 0.0 } else { PI }, 0.0);
    for j in (1..=n).rev() {
        let l = &st.layers[j - 1];
        let (thin, thick) = (2.0 * l.k.re * (l.d - l.h), 2.0 * l.k.re * (l.d + l.h));
        // bilinear in (nu, d), so the corners bound it; a box wider than a very thin layer may dip below zero
        let low = (thin * nu_lo).min(thin * nu_hi);
        let high = (thick * nu_lo).max(thick * nu_hi);
        mid = wrap(mid + (low + high) / 2.0);
        half += (high - low) / 2.0;
        (a, b, mid, half) = mobius(a, b, mid, half, (etas[j - 1] - etas[j]) / (etas[j - 1] + etas[j]));
    }
    (a * a, b * b)
}

struct Search<'a> {
    st: &'a Stack,
    claim: &'a Claim,
    max_depth: u32,
    worst_bound_margin: f64,
    depth_used: u32,
    boxes: u32,
}

impl Search<'_> {
    fn prove_polar(&mut self, lo: f64, hi: f64, split: u32) -> bool {
        self.boxes += 1;
        if self.boxes > 20_000 {
            return false;
        }
        let (rlo, rhi) = polar_bounds(self.st, lo, hi);
        let (plo, phi) = if self.claim.prop == Prop::Absorption {
            (0.0, 0.0)
        } else {
            pick(self.claim.prop, (rlo, rhi), (1.0 - rhi, 1.0 - rlo))
        };
        let m = self.claim.margin(if self.claim.at_least { plo } else { phi });
        if m >= 0.0 {
            self.worst_bound_margin = self.worst_bound_margin.min(m);
            return true;
        }
        if hi > lo && split < POLAR_SPLITS {
            let mid = (lo + hi) / 2.0;
            return self.prove_polar(lo, mid, split + 1) && self.prove_polar(mid, hi, split + 1);
        }
        false
    }

    fn proven(&mut self, lo: f64, hi: f64, start: &[(f64, f64)]) -> bool {
        let lossless = polar_applicable(self.st);
        if lossless && self.st.layers.len() > DEEP_LAYERS {
            return self.prove_polar(lo, hi, 0);
        }
        let kept = (self.worst_bound_margin, self.depth_used);
        if self.prove(lo, hi, start, 0, 0) {
            return true;
        }
        if !lossless {
            return false;
        }
        (self.worst_bound_margin, self.depth_used) = kept;
        self.prove_polar(lo, hi, 0)
    }

    /// `box_` is (center offset, half-width) per layer.
    fn prove(&mut self, lo: f64, hi: f64, box_: &[(f64, f64)], wave: u32, depth: u32) -> bool {
        let mut sub = self.st.clone();
        for (l, (c, h)) in sub.layers.iter_mut().zip(box_) {
            l.d += c;
            l.h = *h;
        }
        self.boxes += 1;
        if self.boxes > 20_000 {
            return false;
        }
        let (nu0, dnu) = ((lo + hi) / 2.0, (hi - lo) / 2.0);
        let found = taylor_bounds(&sub, nu0, dnu, self.claim.prop);
        let mut order: Vec<usize> = (0..sub.layers.len()).filter(|&i| sub.layers[i].h > 0.0).collect();
        if let Some(b) = &found {
            let (plo, phi) = pick(self.claim.prop, b.r, b.t);
            let side = if self.claim.at_least { plo } else { phi };
            let m = self.claim.margin(side);
            if m >= 0.0 {
                self.worst_bound_margin = self.worst_bound_margin.min(m);
                self.depth_used = self.depth_used.max(depth);
                return true;
            }
            order.sort_by(|&i, &j| b.sens[j].abs().partial_cmp(&b.sens[i].abs()).unwrap_or(std::cmp::Ordering::Equal));
        }
        if dnu > 0.0 && wave < WAVE_SPLITS {
            return self.prove(lo, nu0, box_, wave + 1, depth) && self.prove(nu0, hi, box_, wave + 1, depth);
        }
        if depth >= self.max_depth || order.is_empty() {
            return false;
        }
        let top: Vec<usize> = order.into_iter().take(2).collect();
        (0..(1u32 << top.len())).all(|mask| {
            let mut child = box_.to_vec();
            for (bit, &i) in top.iter().enumerate() {
                let half = child[i].1 / 2.0;
                let dir = if mask & (1 << bit) != 0 { 1.0 } else { -1.0 };
                child[i] = (child[i].0 + dir * half, half);
            }
            self.prove(lo, hi, &child, wave, depth + 1)
        })
    }
}

/// Certify `claim` over wavenumbers [nu_lo, nu_hi] (nsub initial sub-bands) and the whole thickness box.
pub fn certify(st: &Stack, nu_lo: f64, nu_hi: f64, nsub: u32, claim: &Claim, max_depth: u32) -> Certificate {
    let n = st.layers.len();
    let zero = vec![0.0; n];
    let mut out = Certificate {
        status: Status::Certified,
        bound: f64::NAN,
        nominal_worst: f64::INFINITY,
        depth_used: 0,
        boxes: 0,
        ce_nu: nu_lo,
        ce_value: f64::NAN,
        ce_offsets: zero.clone(),
        sens: zero.clone(),
    };
    // 1. concrete point counterexamples: nominal, then the gradient-directed tolerance vertex
    let samples = if nu_hi > nu_lo { 4 * nsub.max(1) } else { 0 };
    let mut worst_margin = f64::INFINITY;
    let mut worst_vertex = f64::INFINITY;
    for s in 0..=samples {
        let nu = if samples == 0 { nu_lo } else { nu_lo + (nu_hi - nu_lo) * f64::from(s) / f64::from(samples) };
        let Some(v) = claim.value(st, nu, &zero) else { continue };
        if claim.margin(v) < worst_margin {
            worst_margin = claim.margin(v);
            out.nominal_worst = v;
        }
        let sens: Vec<f64> = if n > DEEP_LAYERS {
            // central differences over the tolerance box: the same first-order sensitivities, far cheaper
            (0..n)
                .map(|i| {
                    let h = st.layers[i].h;
                    if h == 0.0 {
                        return 0.0;
                    }
                    let mut trial = zero.clone();
                    trial[i] = h;
                    let up = claim.value(st, nu, &trial).unwrap_or(0.0);
                    trial[i] = -h;
                    (up - claim.value(st, nu, &trial).unwrap_or(0.0)) / 2.0
                })
                .collect()
        } else {
            match taylor_bounds(st, nu, 0.0, claim.prop) {
                Some(b) => b.sens,
                None => continue,
            }
        };
        let sign = if claim.at_least { -1.0 } else { 1.0 };
        let mut off: Vec<f64> =
            st.layers.iter().zip(&sens).map(|(l, g)| if *g == 0.0 { 0.0 } else { sign * g.signum() * l.h }).collect();
        for trial in [off.clone(), zero.clone()] {
            if let Some(val) = claim.value(st, nu, &trial) {
                if claim.margin(val) < worst_vertex {
                    worst_vertex = claim.margin(val);
                    out.ce_nu = nu;
                    out.ce_value = val;
                    out.ce_offsets = trial;
                    out.sens = sens.clone();
                }
            }
        }
        // one greedy coordinate pass in case the linear vertex is not the worst one
        if claim.margin(out.ce_value) < 0.05 {
            for i in 0..n {
                if st.layers[i].h == 0.0 {
                    continue;
                }
                for cand in [-st.layers[i].h, st.layers[i].h] {
                    let keep = off[i];
                    off[i] = cand;
                    match claim.value(st, nu, &off) {
                        Some(val) if claim.margin(val) < worst_vertex => {
                            worst_vertex = claim.margin(val);
                            out.ce_nu = nu;
                            out.ce_value = val;
                            out.ce_offsets = off.clone();
                        }
                        _ => off[i] = keep,
                    }
                }
            }
        }
    }
    if worst_vertex < 0.0 {
        out.status = Status::Refuted;
        return out;
    }
    // 2. rigorous enclosure
    let mut search = Search { st, claim, max_depth, worst_bound_margin: f64::INFINITY, depth_used: 0, boxes: 0 };
    let start: Vec<(f64, f64)> = st.layers.iter().map(|l| (0.0, l.h)).collect();
    let pieces = if nu_hi > nu_lo { nsub.max(1) } else { 1 };
    for s in 0..pieces {
        let lo = nu_lo + (nu_hi - nu_lo) * f64::from(s) / f64::from(pieces);
        let hi = nu_lo + (nu_hi - nu_lo) * f64::from(s + 1) / f64::from(pieces);
        if !search.proven(lo, hi, &start) {
            out.status = Status::Inconclusive;
            break;
        }
    }
    out.depth_used = search.depth_used;
    out.boxes = search.boxes;
    if out.status == Status::Certified {
        let m = search.worst_bound_margin;
        out.bound = if claim.at_least { claim.threshold + m } else { claim.threshold - m };
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bragg(pairs: usize, h: f64) -> Stack {
        let tau = std::f64::consts::TAU;
        let layer = |n: f64, d: f64| Layer { eta: C::real(n), k: C::real(tau * n), d, h, sigma: 0.0 };
        let mut layers = Vec::new();
        for _ in 0..pairs {
            layers.push(layer(2.30, 168.48));
            layers.push(layer(1.45, 267.24));
        }
        Stack { eta0: C::real(1.0), eta_s: C::real(1.45), layers }
    }

    #[test]
    fn lossless_energy_is_conserved() {
        let (r, t) = bragg(5, 0.0).nominal(1.0 / 1550.0, &[]).unwrap();
        assert!((r + t - 1.0).abs() < 1e-12);
        assert!((r - 0.973012).abs() < 1e-6);
    }

    #[test]
    fn enclosures_contain_every_vertex() {
        let st = bragg(2, 3.0);
        let nu = 1.0 / 1450.0;
        let a = affine_bounds(&st, nu, 0.0).unwrap();
        let t = taylor_bounds(&st, nu, 0.0, Prop::Reflectance).unwrap();
        for mask in 0..16u32 {
            let off: Vec<f64> = (0..4).map(|i| if mask & (1 << i) != 0 { 3.0 } else { -3.0 }).collect();
            let (r, _) = st.nominal(nu, &off).unwrap();
            assert!(a.r.0 <= r && r <= a.r.1);
            assert!(t.r.0 <= r && r <= t.r.1);
        }
    }

    #[test]
    fn stop_band_edge_certifies_by_bounded_bisection() {
        let claim = Claim { prop: Prop::Reflectance, at_least: true, threshold: 0.95 };
        let nu = 1.0 / 1450.0;
        let c = certify(&bragg(5, 3.0), nu, nu, 1, &claim, 2);
        assert!(c.status == Status::Certified && c.depth_used <= 2);
    }
}
