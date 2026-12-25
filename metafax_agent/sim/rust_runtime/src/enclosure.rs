//! Complex enclosures over noise symbols eps_i in [-1, 1].
//! `Affine` is first order (Gate N-AFFINE); `Taylor` keeps the quadratic form (bisection guard).
//! Both use centered division: affine uses Hansen-Rump u/d = q0 + (u - q0 d)/d.
use crate::cplx::{C, I, ONE, ZERO};

/// A wavefield scalar the Redheffer recursion can run on.
pub trait Field: Clone {
    fn constant(nsym: usize, c: C) -> Self;
    fn add(&self, o: &Self) -> Self;
    fn mul(&self, o: &Self) -> Self;
    fn scale(&self, k: C) -> Self;
    /// self + 1
    fn plus_one(&self) -> Self;
    /// None when the denominator enclosure contains zero.
    fn div(&self, d: &Self) -> Option<Self>;
    /// exp(i (phase0 + sum t_k eps_k + cross eps_j eps_w)).
    fn expi(nsym: usize, phase0: C, linear: &[(usize, C)], cross: Option<(usize, usize, C)>) -> Self;
    fn widen(&self, radius: f64) -> Self;
    /// Enclosure of |z|^2 and its linear sensitivity to each symbol.
    fn power(&self) -> (f64, f64, Vec<f64>);
}

impl Field for C {
    fn constant(_: usize, c: C) -> C {
        c
    }
    fn add(&self, o: &C) -> C {
        *self + *o
    }
    fn mul(&self, o: &C) -> C {
        *self * *o
    }
    fn scale(&self, k: C) -> C {
        *self * k
    }
    fn plus_one(&self) -> C {
        *self + ONE
    }
    fn div(&self, d: &C) -> Option<C> {
        if d.abs() == 0.0 {
            None
        } else {
            Some(*self / *d)
        }
    }
    fn expi(_: usize, phase0: C, _: &[(usize, C)], _: Option<(usize, usize, C)>) -> C {
        (I * phase0).exp()
    }
    fn widen(&self, _: f64) -> C {
        *self
    }
    fn power(&self) -> (f64, f64, Vec<f64>) {
        let p = self.re * self.re + self.im * self.im;
        (p, p, Vec::new())
    }
}

#[derive(Clone)]
pub struct Affine {
    pub c: C,
    pub a: Vec<C>,
    pub r: f64,
}

fn sum_abs(v: &[C]) -> f64 {
    v.iter().map(|x| x.abs()).sum()
}

impl Affine {
    pub fn rad(&self) -> f64 {
        sum_abs(&self.a) + self.r
    }
}

impl Field for Affine {
    fn constant(nsym: usize, c: C) -> Self {
        Affine { c, a: vec![ZERO; nsym], r: 0.0 }
    }
    fn add(&self, o: &Self) -> Self {
        Affine { c: self.c + o.c, a: self.a.iter().zip(&o.a).map(|(x, y)| *x + *y).collect(), r: self.r + o.r }
    }
    fn mul(&self, o: &Self) -> Self {
        let a: Vec<C> = self.a.iter().zip(&o.a).map(|(x, y)| *x * o.c + *y * self.c).collect();
        let (sa, oa) = (sum_abs(&self.a), sum_abs(&o.a));
        let mut shift = ZERO;
        let mut diag = 0.0;
        for (x, y) in self.a.iter().zip(&o.a) {
            let p = *x * *y;
            shift = shift + p.scale(0.5);
            diag += p.abs();
        }
        let r = self.c.abs() * o.r + o.c.abs() * self.r + sa * oa - diag / 2.0 + self.r * oa + o.r * sa + self.r * o.r;
        Affine { c: self.c * o.c + shift, a, r }
    }
    fn scale(&self, k: C) -> Self {
        Affine { c: self.c * k, a: self.a.iter().map(|x| *x * k).collect(), r: self.r * k.abs() }
    }
    fn plus_one(&self) -> Self {
        let mut o = self.clone();
        o.c = o.c + ONE;
        o
    }
    fn div(&self, d: &Self) -> Option<Self> {
        let drad = d.rad();
        let mig = d.c.abs() - drad;
        if mig <= 0.0 {
            return None;
        }
        let q0 = self.c / d.c;
        let e = self.add(&d.scale(-q0));
        let lin = e.scale(ONE / d.c);
        let rem = (e.c.abs() + e.rad()) * drad / (mig * d.c.abs());
        Some(Affine { c: q0 + lin.c, a: lin.a, r: lin.r + rem })
    }
    fn expi(nsym: usize, phase0: C, linear: &[(usize, C)], cross: Option<(usize, usize, C)>) -> Self {
        let mut out = Affine::constant(nsym, ONE);
        for &(k, t) in linear {
            let mut f = Affine::constant(nsym, ONE);
            if t.im == 0.0 {
                let x = t.re.abs();
                if x <= std::f64::consts::PI {
                    let h = (1.0 - t.re.cos()) / 2.0;
                    f.c = C::real(1.0 - h);
                    f.a[k] = C::new(0.0, t.re);
                    f.r = h.hypot(x - x.sin());
                } else {
                    f.c = ZERO;
                    f.r = 1.0;
                }
            } else {
                let z = I * t;
                f.a[k] = z;
                f.r = z.abs() * z.abs() / 2.0 * z.abs().exp();
            }
            out = out.mul(&f);
        }
        if let Some((_, _, t)) = cross {
            let mut f = Affine::constant(nsym, ONE);
            f.r = t.abs() * t.abs().exp();
            out = out.mul(&f);
        }
        out.scale((I * phase0).exp())
    }
    fn widen(&self, radius: f64) -> Self {
        let mut o = self.clone();
        o.r += radius;
        o
    }
    fn power(&self) -> (f64, f64, Vec<f64>) {
        let aa = sum_abs(&self.a);
        let sens: Vec<f64> = self.a.iter().map(|v| 2.0 * (self.c.conj() * *v).re).collect();
        let lin: f64 = sens.iter().map(|v| v.abs()).sum();
        let m = self.c.abs();
        let c2 = m * m;
        let lo = c2 - lin - 2.0 * self.r * (m + aa);
        let hi = c2 + lin + aa * aa + 2.0 * self.r * (m + aa) + self.r * self.r;
        let circle_lo = (m - aa - self.r).max(0.0);
        let circle_hi = m + aa + self.r;
        (lo.max(circle_lo * circle_lo), hi.min(circle_hi * circle_hi), sens)
    }
}

/// Second-order Taylor model; `q` is the upper triangle (i <= j) stored row by row.
#[derive(Clone)]
pub struct Taylor {
    pub c: C,
    pub l: Vec<C>,
    pub q: Vec<C>,
    pub r: f64,
}

fn tri(n: usize, i: usize, j: usize) -> usize {
    i * n - i * (i + 1) / 2 + j
}

impl Taylor {
    fn rad(&self) -> f64 {
        sum_abs(&self.l) + sum_abs(&self.q) + self.r
    }
}

impl Field for Taylor {
    fn constant(nsym: usize, c: C) -> Self {
        Taylor { c, l: vec![ZERO; nsym], q: vec![ZERO; nsym * (nsym + 1) / 2], r: 0.0 }
    }
    fn add(&self, o: &Self) -> Self {
        Taylor {
            c: self.c + o.c,
            l: self.l.iter().zip(&o.l).map(|(x, y)| *x + *y).collect(),
            q: self.q.iter().zip(&o.q).map(|(x, y)| *x + *y).collect(),
            r: self.r + o.r,
        }
    }
    fn mul(&self, o: &Self) -> Self {
        let n = self.l.len();
        let l: Vec<C> = self.l.iter().zip(&o.l).map(|(x, y)| *x * o.c + *y * self.c).collect();
        let mut q: Vec<C> = self.q.iter().zip(&o.q).map(|(x, y)| *x * o.c + *y * self.c).collect();
        for i in 0..n {
            let a = self.l[i];
            if a == ZERO {
                continue;
            }
            for j in 0..n {
                let b = o.l[j];
                if b == ZERO {
                    continue;
                }
                let k = if i <= j { tri(n, i, j) } else { tri(n, j, i) };
                q[k] = q[k] + a * b;
            }
        }
        let (sl, ol, sq, oq) = (sum_abs(&self.l), sum_abs(&o.l), sum_abs(&self.q), sum_abs(&o.q));
        let r = self.c.abs() * o.r + o.c.abs() * self.r + sl * oq + ol * sq + sq * oq + self.r * (ol + oq)
            + o.r * (sl + sq)
            + self.r * o.r;
        Taylor { c: self.c * o.c, l, q, r }
    }
    fn scale(&self, k: C) -> Self {
        Taylor {
            c: self.c * k,
            l: self.l.iter().map(|x| *x * k).collect(),
            q: self.q.iter().map(|x| *x * k).collect(),
            r: self.r * k.abs(),
        }
    }
    fn plus_one(&self) -> Self {
        let mut o = self.clone();
        o.c = o.c + ONE;
        o
    }
    fn div(&self, d: &Self) -> Option<Self> {
        if d.c.abs() - d.rad() <= 0.0 {
            return None;
        }
        // 1/d = (1/dc) (1 - x + x^2 - x^3/(1+x)), x = (d - dc)/dc
        let mut x = d.scale(ONE / d.c);
        x.c = ZERO;
        let xm = x.rad();
        let one = Taylor::constant(d.l.len(), ONE);
        let mut inv = one.add(&x.scale(-ONE)).add(&x.mul(&x)).scale(ONE / d.c);
        inv.r += xm * xm * xm / (1.0 - xm) / d.c.abs();
        Some(self.mul(&inv))
    }
    fn expi(nsym: usize, phase0: C, linear: &[(usize, C)], cross: Option<(usize, usize, C)>) -> Self {
        let mut out = Taylor::constant(nsym, ONE);
        for &(k, t) in linear {
            let mut f = Taylor::constant(nsym, ONE);
            let z = I * t;
            f.l[k] = z;
            f.q[tri(nsym, k, k)] = (z * z).scale(0.5);
            let x = z.abs();
            f.r = x * x * x / 6.0 * if t.im == 0.0 { 1.0 } else { x.exp() };
            out = out.mul(&f);
        }
        if let Some((j, w, t)) = cross {
            let mut f = Taylor::constant(nsym, ONE);
            let (a, b) = if j <= w { (j, w) } else { (w, j) };
            f.q[tri(nsym, a, b)] = I * t;
            let x = t.abs();
            f.r = x * x / 2.0 * x.exp();
            out = out.mul(&f);
        }
        out.scale((I * phase0).exp())
    }
    fn widen(&self, radius: f64) -> Self {
        let mut o = self.clone();
        o.r += radius;
        o
    }
    fn power(&self) -> (f64, f64, Vec<f64>) {
        let n = self.l.len();
        let conj = Taylor {
            c: self.c.conj(),
            l: self.l.iter().map(|v| v.conj()).collect(),
            q: self.q.iter().map(|v| v.conj()).collect(),
            r: self.r,
        };
        let p = self.mul(&conj);
        let sens: Vec<f64> = p.l.iter().map(|v| v.re).collect();
        let (mut lo, mut hi) = (p.c.re, p.c.re);
        for v in &sens {
            lo -= v.abs();
            hi += v.abs();
        }
        for i in 0..n {
            for j in i..n {
                let v = p.q[tri(n, i, j)].re;
                if i == j {
                    lo += v.min(0.0);
                    hi += v.max(0.0);
                } else {
                    lo -= v.abs();
                    hi += v.abs();
                }
            }
        }
        let m = self.c.abs();
        let rad = self.rad();
        let circle_lo = (m - rad).max(0.0);
        ((lo - p.r).max(circle_lo * circle_lo), (hi + p.r).min((m + rad) * (m + rad)), sens)
    }
}
