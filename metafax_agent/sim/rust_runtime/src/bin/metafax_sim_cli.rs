//! Line protocol: one whitespace-separated request per stdin line, one reply line each.
use std::io::{BufRead, Write};

use metafax_sim::closures::{self, Topology};
use metafax_sim::cplx::C;
use metafax_sim::nsga;
use metafax_sim::smatrix::{self, Claim, Layer, Prop, Stack, Status};

struct Tokens<'a>(std::str::SplitAsciiWhitespace<'a>);

impl Tokens<'_> {
    fn word(&mut self) -> Result<&str, String> {
        self.0.next().ok_or_else(|| "truncated request".to_string())
    }
    fn f(&mut self) -> Result<f64, String> {
        let w = self.word()?;
        w.parse::<f64>().map_err(|_| format!("bad number {w}"))
    }
    fn u(&mut self) -> Result<u32, String> {
        let w = self.word()?;
        w.parse::<u32>().map_err(|_| format!("bad integer {w}"))
    }
    fn c(&mut self) -> Result<C, String> {
        Ok(C::new(self.f()?, self.f()?))
    }
    fn stack(&mut self) -> Result<Stack, String> {
        let n = self.u()?;
        if n > 200 {
            return Err("more than 200 layers".into());
        }
        let eta0 = self.c()?;
        let eta_s = self.c()?;
        let mut layers = Vec::with_capacity(n as usize);
        for _ in 0..n {
            layers.push(Layer { eta: self.c()?, k: self.c()?, d: self.f()?, h: self.f()?, sigma: self.f()? });
        }
        Ok(Stack { eta0, eta_s, layers })
    }
    fn prop(&mut self) -> Result<Prop, String> {
        match self.word()? {
            "R" => Ok(Prop::Reflectance),
            "T" => Ok(Prop::Transmittance),
            "A" => Ok(Prop::Absorption),
            w => Err(format!("bad property {w}")),
        }
    }
}

fn join(v: &[f64]) -> String {
    v.iter().map(|x| format!("{x:.17e}")).collect::<Vec<_>>().join(" ")
}

fn handle(line: &str) -> Result<String, String> {
    let mut t = Tokens(line.split_ascii_whitespace());
    match t.word()? {
        "NOM" => {
            let st = t.stack()?;
            let (r, tr) = st.nominal(t.f()?, &[]).ok_or("singular")?;
            Ok(join(&[r, tr]))
        }
        cmd @ ("AFF" | "TAY") => {
            let cmd_is_affine = cmd == "AFF";
            let st = t.stack()?;
            let (nu0, dnu) = (t.f()?, t.f()?);
            let b = if cmd_is_affine {
                smatrix::affine_bounds(&st, nu0, dnu)
            } else {
                smatrix::taylor_bounds(&st, nu0, dnu, Prop::Reflectance)
            };
            match b {
                None => Ok("STRADDLE".into()),
                Some(b) => {
                    let mut v = vec![b.r.0, b.r.1, b.t.0, b.t.1];
                    v.extend(b.sens);
                    Ok(join(&v))
                }
            }
        }
        "POL" => {
            let st = t.stack()?;
            let (lo, hi) = (t.f()?, t.f()?);
            if !smatrix::polar_applicable(&st) {
                return Ok("LOSSY".into());
            }
            let (r_lo, r_hi) = smatrix::polar_bounds(&st, lo, hi);
            Ok(join(&[r_lo, r_hi]))
        }
        "CERT" => {
            let st = t.stack()?;
            let (lo, hi, nsub) = (t.f()?, t.f()?, t.u()?);
            let prop = t.prop()?;
            let at_least = t.word()? == ">=";
            let claim = Claim { prop, at_least, threshold: t.f()? };
            let c = smatrix::certify(&st, lo, hi, nsub, &claim, t.u()?);
            let status = match c.status {
                Status::Certified => "CERTIFIED",
                Status::Refuted => "REFUTED",
                Status::Inconclusive => "INCONCLUSIVE",
            };
            let mut v = vec![c.bound, c.nominal_worst, f64::from(c.depth_used), f64::from(c.boxes), c.ce_nu, c.ce_value];
            v.extend(&c.ce_offsets);
            v.extend(&c.sens);
            Ok(format!("{status} {}", join(&v)))
        }
        "HS" => {
            let (k1, g1, k2, g2, f) = (t.f()?, t.f()?, t.f()?, t.f()?, t.f()?);
            Ok(join(&closures::hashin_shtrikman(k1, g1, k2, g2, f)))
        }
        "MG" => {
            let (a, b) = (t.c()?, t.c()?);
            let z = closures::maxwell_garnett(a, b, t.f()?);
            Ok(join(&[z.re, z.im]))
        }
        "BRUGG" => {
            let (a, b) = (t.c()?, t.c()?);
            let z = closures::bruggeman(a, b, t.f()?);
            Ok(join(&[z.re, z.im]))
        }
        "JCA" => {
            let (p, s, a, lv, lt, fr) = (t.f()?, t.f()?, t.f()?, t.f()?, t.f()?, t.f()?);
            let (rho, k) = closures::jca(p, s, a, lv, lt, fr);
            Ok(join(&[rho.re, rho.im, k.re, k.im]))
        }
        "LAT" => {
            let topo = match t.word()? {
                "PYRAMIDAL" => Topology::Pyramidal,
                "OCTET" => Topology::Octet,
                "REENTRANT" => Topology::Reentrant,
                "GYROID_TPMS" => Topology::Gyroid,
                "ISOTROPIC_FOAM" => Topology::Foam,
                w => return Err(format!("bad topology {w}")),
            };
            let (e, b, nu) = closures::lattice(topo, t.f()?, t.f()?, t.f()?);
            Ok(join(&[e, b, nu]))
        }
        "NSGA" => {
            let seed = u64::from(t.u()?);
            let (size, gens) = (t.u()? as usize, t.u()?);
            let (lam_lo, lam_hi, n0, ns) = (t.f()?, t.f()?, t.f()?, t.f()?);
            let (n_high, n_low, max_pairs) = (t.f()?, t.f()?, t.u()?);
            let ntools = t.u()?;
            let mut tools = Vec::new();
            for _ in 0..ntools {
                tools.push((t.f()?, t.f()?));
            }
            if tools.is_empty() || size < 2 || size > 500 || gens > 500 || max_pairs == 0 || max_pairs > 60 {
                return Err("NSGA parameters out of range".into());
            }
            let p = nsga::Problem { lam_lo, lam_hi, n0, ns, n_high, n_low, max_pairs, tools };
            let front = nsga::run(&p, seed, size, gens);
            let mut v = vec![front.len() as f64];
            for d in &front {
                v.extend(d.genes);
                v.extend(d.obj);
            }
            Ok(join(&v))
        }
        w => Err(format!("unknown command {w}")),
    }
}

fn main() {
    let stdin = std::io::stdin();
    let mut out = std::io::stdout().lock();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { std::process::exit(1) };
        if line.trim().is_empty() {
            continue;
        }
        let reply = handle(&line).unwrap_or_else(|e| format!("ERR {e}"));
        if writeln!(out, "{reply}").is_err() {
            std::process::exit(1);
        }
    }
}
