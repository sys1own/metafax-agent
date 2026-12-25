//! NSGA-II over quarter-wave stack designs: maximize band-worst reflectance, minimize fabrication steps,
//! peak process temperature and tolerance sensitivity.
use crate::cplx::C;
use crate::smatrix::{Layer, Stack};

pub struct SplitMix64(pub u64);

impl SplitMix64 {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

pub struct Problem {
    pub lam_lo: f64,
    pub lam_hi: f64,
    pub n0: f64,
    pub ns: f64,
    pub n_high: f64,
    pub n_low: f64,
    pub max_pairs: u32,
    /// (thickness tolerance nm, process temperature K)
    pub tools: Vec<(f64, f64)>,
}

/// genes: [pairs, high-index scale, low-index scale, tool]
#[derive(Clone)]
pub struct Design {
    pub genes: [f64; 4],
    /// all minimized: [-worst R, steps, peak T, nominal R minus tolerance-vertex R]
    pub obj: [f64; 4],
}

impl Problem {
    fn decode(&self, g: &[f64; 4]) -> (u32, f64, f64, usize) {
        let pairs = (g[0].round().max(1.0) as u32).min(self.max_pairs);
        let tool = (g[3].round().max(0.0) as usize).min(self.tools.len() - 1);
        (pairs, g[1], g[2], tool)
    }

    pub fn stack(&self, g: &[f64; 4]) -> Stack {
        let (pairs, sh, sl, _) = self.decode(g);
        let lam0 = (self.lam_lo + self.lam_hi) / 2.0;
        let tau = std::f64::consts::TAU;
        let mk = |n: f64, scale: f64| Layer { eta: C::real(n), k: C::real(tau * n), d: scale * lam0 / (4.0 * n), h: 0.0, sigma: 0.0 };
        let mut layers = Vec::new();
        for _ in 0..pairs {
            layers.push(mk(self.n_high, sh));
            layers.push(mk(self.n_low, sl));
        }
        Stack { eta0: C::real(self.n0), eta_s: C::real(self.ns), layers }
    }

    pub fn evaluate(&self, genes: [f64; 4]) -> Design {
        let st = self.stack(&genes);
        let (pairs, _, _, tool) = self.decode(&genes);
        let (tol, temp) = self.tools[tool];
        let off: Vec<f64> = (0..st.layers.len()).map(|i| if i % 2 == 0 { -tol } else { -tol }).collect();
        let mut worst = 1.0f64;
        let mut worst_tol = 1.0f64;
        for s in 0..=8 {
            let lam = self.lam_lo + (self.lam_hi - self.lam_lo) * f64::from(s) / 8.0;
            let nu = 1.0 / lam;
            worst = worst.min(st.nominal(nu, &[]).map_or(0.0, |v| v.0));
            for sign in [1.0, -1.0] {
                let o: Vec<f64> = off.iter().map(|v| v * sign).collect();
                worst_tol = worst_tol.min(st.nominal(nu, &o).map_or(0.0, |v| v.0));
            }
        }
        Design { genes, obj: [-worst, f64::from(2 * pairs), temp, (worst - worst_tol).max(0.0)] }
    }
}

fn dominates(a: &[f64; 4], b: &[f64; 4]) -> bool {
    a.iter().zip(b).all(|(x, y)| x <= y) && a.iter().zip(b).any(|(x, y)| x < y)
}

fn fronts(pop: &[Design]) -> Vec<Vec<usize>> {
    let mut left: Vec<usize> = (0..pop.len()).collect();
    let mut out = Vec::new();
    while !left.is_empty() {
        let front: Vec<usize> = left
            .iter()
            .copied()
            .filter(|&i| !left.iter().any(|&j| dominates(&pop[j].obj, &pop[i].obj)))
            .collect();
        left.retain(|i| !front.contains(i));
        out.push(front);
    }
    out
}

fn crowding(pop: &[Design], front: &[usize]) -> Vec<f64> {
    let mut d = vec![0.0; front.len()];
    for m in 0..4 {
        let mut order: Vec<usize> = (0..front.len()).collect();
        order.sort_by(|&a, &b| pop[front[a]].obj[m].total_cmp(&pop[front[b]].obj[m]));
        let lo = pop[front[order[0]]].obj[m];
        let hi = pop[front[order[order.len() - 1]]].obj[m];
        d[order[0]] = f64::INFINITY;
        d[order[order.len() - 1]] = f64::INFINITY;
        if hi > lo {
            for w in 1..order.len().saturating_sub(1) {
                d[order[w]] += (pop[front[order[w + 1]]].obj[m] - pop[front[order[w - 1]]].obj[m]) / (hi - lo);
            }
        }
    }
    d
}

/// Deterministic NSGA-II; returns the final first front with duplicate designs removed.
pub fn run(p: &Problem, seed: u64, size: usize, generations: u32) -> Vec<Design> {
    let mut rng = SplitMix64(seed);
    let bounds = [(1.0, f64::from(p.max_pairs)), (0.85, 1.15), (0.85, 1.15), (0.0, (p.tools.len() - 1) as f64)];
    let mut pop: Vec<Design> = (0..size)
        .map(|_| {
            let mut g = [0.0; 4];
            for (v, (lo, hi)) in g.iter_mut().zip(&bounds) {
                *v = lo + (hi - lo) * rng.unit();
            }
            g[0] = g[0].round();
            g[3] = g[3].round();
            p.evaluate(g)
        })
        .collect();
    for _ in 0..generations {
        let mut kids = Vec::with_capacity(size);
        for _ in 0..size {
            let pick = |rng: &mut SplitMix64, pop: &[Design]| {
                let (a, b) = (rng.below(pop.len()), rng.below(pop.len()));
                if dominates(&pop[b].obj, &pop[a].obj) {
                    b
                } else {
                    a
                }
            };
            let (a, b) = (pick(&mut rng, &pop), pick(&mut rng, &pop));
            let mut g = [0.0; 4];
            for i in 0..4 {
                let (lo, hi) = bounds[i];
                let mix = rng.unit();
                g[i] = pop[a].genes[i] * mix + pop[b].genes[i] * (1.0 - mix);
                if rng.unit() < 0.25 {
                    g[i] += (rng.unit() - 0.5) * 0.3 * (hi - lo);
                }
                g[i] = g[i].clamp(lo, hi);
            }
            g[0] = g[0].round();
            g[3] = g[3].round();
            kids.push(p.evaluate(g));
        }
        pop.extend(kids);
        let mut next = Vec::with_capacity(size);
        for front in fronts(&pop) {
            if next.len() + front.len() <= size {
                next.extend(front.iter().map(|&i| pop[i].clone()));
            } else {
                let d = crowding(&pop, &front);
                let mut order: Vec<usize> = (0..front.len()).collect();
                order.sort_by(|&a, &b| d[b].total_cmp(&d[a]));
                for &i in order.iter().take(size - next.len()) {
                    next.push(pop[front[i]].clone());
                }
                break;
            }
        }
        pop = next;
    }
    let first = fronts(&pop).swap_remove(0);
    let mut out: Vec<Design> = Vec::new();
    for i in first {
        if !out.iter().any(|d| d.obj == pop[i].obj) {
            out.push(pop[i].clone());
        }
    }
    out.sort_by(|a, b| a.obj[1].total_cmp(&b.obj[1]).then(a.obj[0].total_cmp(&b.obj[0])).then(a.obj[2].total_cmp(&b.obj[2])));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frontier_is_mutually_non_dominated_and_deterministic() {
        let p = Problem {
            lam_lo: 1500.0,
            lam_hi: 1600.0,
            n0: 1.0,
            ns: 1.45,
            n_high: 2.3,
            n_low: 1.45,
            max_pairs: 6,
            tools: vec![(3.0, 620.0), (0.5, 343.0)],
        };
        let a = run(&p, 7, 24, 6);
        let b = run(&p, 7, 24, 6);
        assert!(!a.is_empty());
        assert!(a.iter().zip(&b).all(|(x, y)| x.obj == y.obj));
        assert!(a.iter().all(|x| !a.iter().any(|y| dominates(&y.obj, &x.obj))));
    }
}
