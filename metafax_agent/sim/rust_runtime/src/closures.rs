//! Analytical effective-medium, acoustic and lattice closures.
use crate::cplx::{C, I, ONE};

/// Maxwell-Garnett mixing of inclusions `ei` (fraction f) in host `eh`.
pub fn maxwell_garnett(ei: C, eh: C, f: f64) -> C {
    let two = eh.scale(2.0);
    let d = ei - eh;
    eh * (ei + two + d.scale(2.0 * f)) / (ei + two - d.scale(f))
}

/// Symmetric Bruggeman (3D); the root with Im >= 0 and the larger real part.
pub fn bruggeman(e1: C, e2: C, f1: f64) -> C {
    let b = e1.scale(3.0 * f1 - 1.0) + e2.scale(2.0 - 3.0 * f1);
    let s = (b * b + (e1 * e2).scale(8.0)).sqrt();
    let (p, m) = ((b + s).scale(0.25), (b - s).scale(0.25));
    let ok = |z: C| z.im >= -1e-12;
    match (ok(p), ok(m)) {
        (true, false) => p,
        (false, true) => m,
        _ => {
            if p.re >= m.re {
                p
            } else {
                m
            }
        }
    }
}

fn young(k: f64, g: f64) -> f64 {
    if 3.0 * k + g <= 0.0 {
        0.0
    } else {
        9.0 * k * g / (3.0 * k + g)
    }
}

/// 3D Hashin-Shtrikman bounds: (K_lo, K_hi, G_lo, G_hi, E_lo, E_hi); phase 1 has fraction f and is the stiffer one.
pub fn hashin_shtrikman(k1: f64, g1: f64, k2: f64, g2: f64, f: f64) -> [f64; 6] {
    let void = k2 == 0.0 && g2 == 0.0;
    let k_hi = if void {
        4.0 * g1 * k1 * f / (4.0 * g1 + 3.0 * k1 * (1.0 - f))
    } else {
        k1 + (1.0 - f) / (1.0 / (k2 - k1) + 3.0 * f / (3.0 * k1 + 4.0 * g1))
    };
    let g_hi = if void {
        let a = 9.0 * k1 + 8.0 * g1;
        f * g1 * a / (a + 6.0 * (1.0 - f) * (k1 + 2.0 * g1))
    } else {
        g1 + (1.0 - f) / (1.0 / (g2 - g1) + 6.0 * f * (k1 + 2.0 * g1) / (5.0 * g1 * (3.0 * k1 + 4.0 * g1)))
    };
    let (k_lo, g_lo) = if void {
        (0.0, 0.0)
    } else {
        let fb = 1.0 - f;
        (
            k2 + f / (1.0 / (k1 - k2) + 3.0 * fb / (3.0 * k2 + 4.0 * g2)),
            g2 + f / (1.0 / (g1 - g2) + 6.0 * fb * (k2 + 2.0 * g2) / (5.0 * g2 * (3.0 * k2 + 4.0 * g2))),
        )
    };
    [k_lo, k_hi, g_lo, g_hi, young(k_lo, g_lo), young(k_hi, g_hi)]
}

pub const RHO_AIR: f64 = 1.204;
pub const C_AIR: f64 = 343.0;
const ETA_AIR: f64 = 1.81e-5;
const GAMMA: f64 = 1.4;
const P0: f64 = 101_325.0;
const PR: f64 = 0.71;

/// Johnson-Champoux-Allard (rho_eff, K_eff) in the exp(+i w t) convention.
pub fn jca(phi: f64, sigma: f64, alpha: f64, lv: f64, lt: f64, freq: f64) -> (C, C) {
    let w = std::f64::consts::TAU * freq;
    let visc = (ONE + I.scale(4.0 * alpha * alpha * ETA_AIR * RHO_AIR * w / (sigma * sigma * lv * lv * phi * phi))).sqrt();
    let rho = (ONE + C::real(sigma * phi) / I.scale(w * RHO_AIR * alpha) * visc).scale(alpha * RHO_AIR / phi);
    let therm = (ONE + I.scale(RHO_AIR * w * PR * lt * lt / (16.0 * ETA_AIR))).sqrt();
    let inner = ONE - I.scale(8.0 * ETA_AIR / (lt * lt * PR * w * RHO_AIR)) * therm;
    let k = C::real(GAMMA * P0 / phi) / (C::real(GAMMA) - C::real(GAMMA - 1.0) / inner);
    (rho, k)
}

#[derive(Clone, Copy)]
pub enum Topology {
    Pyramidal,
    Octet,
    Reentrant,
    Gyroid,
    Foam,
}

/// (E*/Es, elastic buckling strain / design strain, Poisson ratio)
pub fn lattice(t: Topology, rho: f64, inclination_deg: f64, design_strain: f64) -> (f64, f64, f64) {
    let w = inclination_deg.to_radians();
    let pi = std::f64::consts::PI;
    // strut radius over length for a circular-strut truss of this relative density
    let slender = |coeff: f64| (rho / coeff).sqrt();
    let (e, r_over_l, nu) = match t {
        Topology::Pyramidal => (rho * w.sin().powi(4), slender(2.0 * pi / (w.cos().powi(2) * w.sin())), 0.0),
        Topology::Octet => (rho / 9.0, slender(6.0 * std::f64::consts::SQRT_2 * pi), 1.0 / 3.0),
        Topology::Reentrant => {
            // Masters-Evans hinging/flexure ratio with cell aspect h/l = 2 and re-entrant angle -theta
            let th = -(90.0 - inclination_deg).to_radians();
            let asp = 2.0;
            let nu = th.sin() * (asp + th.sin()) / th.cos().powi(2);
            let e = rho.powi(2) * th.cos() / (asp + th.sin()).max(1e-9);
            (e, slender(3.0 * pi), -nu.abs())
        }
        Topology::Gyroid => (0.38 * rho.powf(1.8) + 0.1 * rho, rho / 3.0, 0.3),
        Topology::Foam => (rho * rho, slender(3.0 * pi), 0.3),
    };
    let buckling = pi * pi * r_over_l * r_over_l / design_strain;
    (e, buckling, nu)
}
