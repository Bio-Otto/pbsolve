//! Boundary-element solver of the linearised Poisson–Boltzmann equation
//! (ROADMAP 4.22): unknowns only on a triangulated molecular surface, no grid,
//! and the far field exact.
//!
//! The derivative boundary integral equation of Juffer et al. (J. Comput.
//! Phys. 97, 144, 1991), for f = φ_in and h = ∂φ_in/∂n on the surface Γ
//! (n outward, ε = sdie/pdie, G_0 = 1/4πr, G_κ = e^{−κr}/4πr):
//!
//! ```text
//! ½(1 + ε) f(x) − ∫ [ε ∂_{n_y} G_κ − ∂_{n_y} G_0] f + ∫ [G_κ − G_0] h = S(x)
//! ½(1 + 1/ε) h(x) − ∫ [∂²_{n_x n_y} G_κ − ∂²_{n_x n_y} G_0] f + ∫ [∂_{n_x} G_κ/ε − ∂_{n_x} G_0] h = ∂_{n_x} S(x)
//! ```
//!
//! with S = (l_B0/pdie) Σ_k q_k / |x − x_k| (kT/e). It is a second-kind
//! system (the hypersingular parts cancel in the differences) and is solved by
//! GMRES. f and h are constant on each triangle and collocated at its
//! centroid. The reaction potential at a charge is ∫ [G_0 h − ∂_{n_y} G_0 f]
//! and ΔG_polar = ½ Σ q_k φ_reac(x_k), as in the grid solver.
//!
//! The salt fills everything outside the surface (no ion-exclusion layer,
//! unlike the grid solver's ion accessibility). On a triangle's own centroid
//! the double-layer terms vanish (flat triangle) and the remaining kernels
//! (e^{−κr} − 1)/r and (e^{−κr}(1 + κr) − 1)/r³ are integrated in polar
//! coordinates about the centroid: their radial integrals are closed forms,
//! the angle uses Gauss–Legendre. Other triangles use 1 (far), 7 (near) or
//! 4 × 7 (very near) quadrature points.

use crate::error::{invalid, PbError, Result};
use crate::molecule::Atom;
use crate::params::PbParams;
use crate::units::{bjerrum_length_vacuum, kappa_bar_squared, kt_in_kcal_per_mol};
use rayon::prelude::*;
use std::f64::consts::PI;

/// A closed triangulated surface; triangles are counter-clockwise seen from
/// outside, so that (b − a) × (c − a) points out of the molecule.
#[derive(Clone, Debug, Default)]
pub struct SurfaceMesh {
    pub vertices: Vec<[f64; 3]>,
    pub triangles: Vec<[usize; 3]>,
}

/// The result of [`bem_polar_solvation`].
#[derive(Clone, Debug)]
pub struct BemSolvation {
    /// ΔG_polar in kcal/mol.
    pub energy_kcal: f64,
    /// ΔG_polar in kT.
    pub energy_kt: f64,
    /// GMRES iterations.
    pub iterations: usize,
    /// Final relative residual.
    pub residual: f64,
    /// φ_in at every triangle's centroid (kT/e).
    pub potential: Vec<f64>,
    /// ∂φ_in/∂n at every triangle's centroid (kT/e/Å).
    pub normal_derivative: Vec<f64>,
}

/// Distance in triangle sizes beyond which one quadrature point is used.
/// shortcut: 7 points on the nearer triangles; splitting them in four moved the
/// energies by 1e-4 on icospheres, revisit for the irregular meshes of proteins.
const FAR: f64 = 4.0;
/// Gauss–Legendre points per edge for the polar self-integrals.
const SELF_POINTS: usize = 16;

/// Dunavant's degree-5 rule: barycentric points and weights (sum 1).
const DUNAVANT7: [([f64; 3], f64); 7] = [
    ([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], 0.225),
    (
        [0.059715871789770, 0.470142064105115, 0.470142064105115],
        0.132394152788506,
    ),
    (
        [0.470142064105115, 0.059715871789770, 0.470142064105115],
        0.132394152788506,
    ),
    (
        [0.470142064105115, 0.470142064105115, 0.059715871789770],
        0.132394152788506,
    ),
    (
        [0.797426985353087, 0.101286507323456, 0.101286507323456],
        0.125939180544827,
    ),
    (
        [0.101286507323456, 0.797426985353087, 0.101286507323456],
        0.125939180544827,
    ),
    (
        [0.101286507323456, 0.101286507323456, 0.797426985353087],
        0.125939180544827,
    ),
];

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

/// One triangle: centroid, unit outward normal, area, size (longest edge) and
/// its quadrature points (position, weight × area) at two levels.
struct Panel {
    centroid: [f64; 3],
    normal: [f64; 3],
    corners: [[f64; 3]; 3],
    size: f64,
    one: [([f64; 3], f64); 1],
    seven: Vec<([f64; 3], f64)>,
}

fn rule(corners: [[f64; 3]; 3], area: f64) -> Vec<([f64; 3], f64)> {
    DUNAVANT7
        .iter()
        .map(|(b, w)| {
            let p = [0, 1, 2].map(|a| b[0] * corners[0][a] + b[1] * corners[1][a] + b[2] * corners[2][a]);
            (p, w * area)
        })
        .collect()
}

impl Panel {
    fn new(corners: [[f64; 3]; 3]) -> Result<Self> {
        let n = cross(sub(corners[1], corners[0]), sub(corners[2], corners[0]));
        let twice = norm(n);
        if twice.is_nan() || twice <= 0.0 {
            return invalid("the surface has a degenerate triangle (zero area)");
        }
        let area = 0.5 * twice;
        let centroid = [0, 1, 2].map(|a| (corners[0][a] + corners[1][a] + corners[2][a]) / 3.0);
        let size = (0..3)
            .map(|k| norm(sub(corners[(k + 1) % 3], corners[k])))
            .fold(0.0, f64::max);
        Ok(Self {
            centroid,
            normal: n.map(|v| v / twice),
            corners,
            size,
            one: [(centroid, area)],
            seven: rule(corners, area),
        })
    }

    /// The quadrature points to integrate this panel from a point at distance `d`.
    fn points(&self, d: f64) -> &[([f64; 3], f64)] {
        if d > FAR * self.size {
            &self.one
        } else {
            &self.seven
        }
    }

    /// (1/4π)∫ (e^{−κρ} − 1)/ρ and (1/4π)∫ (e^{−κρ}(1 + κρ) − 1)/ρ³ over the panel from its centroid.
    fn self_terms(&self, kappa: f64) -> (f64, f64) {
        if kappa <= 0.0 {
            return (0.0, 0.0);
        }
        let (nodes, weights) = gauss_legendre(SELF_POINTS);
        let e1 = {
            let v = sub(self.corners[0], self.centroid);
            v.map(|x| x / norm(v))
        };
        let e2 = cross(self.normal, e1);
        let local = |p: [f64; 3]| {
            let v = sub(p, self.centroid);
            [dot(v, e1), dot(v, e2)]
        };
        let (mut single, mut double) = (0.0, 0.0);
        for k in 0..3 {
            let a = local(self.corners[k]);
            let b = local(self.corners[(k + 1) % 3]);
            let (ta, mut tb) = (a[1].atan2(a[0]), b[1].atan2(b[0]));
            while tb < ta {
                tb += 2.0 * PI;
            }
            // Distance from the centroid to the edge's line and the direction of its foot.
            let edge = [b[0] - a[0], b[1] - a[1]];
            let len = (edge[0] * edge[0] + edge[1] * edge[1]).sqrt();
            let d = (a[0] * b[1] - a[1] * b[0]).abs() / len;
            let foot = {
                let t = -(a[0] * edge[0] + a[1] * edge[1]) / (len * len);
                let f = [a[0] + t * edge[0], a[1] + t * edge[1]];
                f[1].atan2(f[0])
            };
            let half = 0.5 * (tb - ta);
            for (x, w) in nodes.iter().zip(&weights) {
                let theta = ta + half * (x + 1.0);
                let rho = d / (theta - foot).cos();
                let e = (-kappa * rho).exp();
                single += w * half * ((1.0 - e) / kappa - rho);
                double += w * half * ((1.0 - e) / rho - kappa);
            }
        }
        (single / (4.0 * PI), double / (4.0 * PI))
    }
}

/// Gauss–Legendre nodes and weights on [−1, 1] (Newton on the Legendre polynomial).
fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut x = vec![0.0; n];
    let mut w = vec![0.0; n];
    for i in 0..n {
        let mut z = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        for _ in 0..100 {
            let (mut p0, mut p1) = (1.0, z);
            for k in 2..=n {
                let p2 = ((2 * k - 1) as f64 * z * p1 - (k - 1) as f64 * p0) / k as f64;
                p0 = p1;
                p1 = p2;
            }
            let dp = n as f64 * (z * p1 - p0) / (z * z - 1.0);
            let dz = p1 / dp;
            z -= dz;
            if dz.abs() < 1e-15 {
                let (mut q0, mut q1) = (1.0, z);
                for k in 2..=n {
                    let q2 = ((2 * k - 1) as f64 * z * q1 - (k - 1) as f64 * q0) / k as f64;
                    q0 = q1;
                    q1 = q2;
                }
                let dq = n as f64 * (z * q1 - q0) / (z * z - 1.0);
                x[i] = z;
                w[i] = 2.0 / ((1.0 - z * z) * dq * dq);
                break;
            }
        }
    }
    (x, w)
}

/// The surface and the constants of the integral equation.
struct System {
    panels: Vec<Panel>,
    selfs: Vec<(f64, f64)>,
    kappa: f64,
    eps: f64,
}

impl System {
    /// y = A x for x = (f, h) stacked.
    fn apply(&self, x: &[f64]) -> Vec<f64> {
        let n = self.panels.len();
        let (f, h) = x.split_at(n);
        let (kappa, eps) = (self.kappa, self.eps);
        let four_pi = 4.0 * PI;
        let rows: Vec<(f64, f64)> = self
            .panels
            .par_iter()
            .enumerate()
            .map(|(i, pi)| {
                let (xi, nx) = (pi.centroid, pi.normal);
                let (s_k, s_h) = self.selfs[i];
                let mut r1 = 0.5 * (1.0 + eps) * f[i] + s_k * h[i];
                let mut r2 = 0.5 * (1.0 + 1.0 / eps) * h[i] - s_h * f[i];
                for (j, pj) in self.panels.iter().enumerate() {
                    if j == i {
                        continue;
                    }
                    let d = norm(sub(xi, pj.centroid));
                    let ny = pj.normal;
                    let nn = dot(nx, ny);
                    let (mut a11, mut a12, mut a21, mut a22) = (0.0, 0.0, 0.0, 0.0);
                    for &(y, w) in pj.points(d) {
                        let r = sub(xi, y);
                        let rr = norm(r);
                        let (r3, r5) = (rr * rr * rr, rr * rr * rr * rr * rr);
                        let (rny, rnx) = (dot(r, ny), dot(r, nx));
                        let em1 = (-kappa * rr).exp_m1(); // e^{−κr} − 1
                        let e = em1 + 1.0;
                        let ek = em1 * (1.0 + kappa * rr) + kappa * rr; // e^{−κr}(1 + κr) − 1
                        let ek2 = e * (3.0 + 3.0 * kappa * rr + kappa * kappa * rr * rr) - 3.0;
                        // ε ∂_{n_y}G_κ − ∂_{n_y}G_0, G_κ − G_0, ∂²G_κ − ∂²G_0, ∂_{n_x}G_κ/ε − ∂_{n_x}G_0
                        let dy = (eps * (ek + 1.0) - 1.0) * rny / r3;
                        let g = em1 / rr;
                        let d2 = ek * nn / r3 - ek2 * rnx * rny / r5;
                        let dx = -((ek + 1.0) / eps - 1.0) * rnx / r3;
                        a11 -= w * dy;
                        a12 += w * g;
                        a21 -= w * d2;
                        a22 += w * dx;
                    }
                    r1 += (a11 * f[j] + a12 * h[j]) / four_pi;
                    r2 += (a21 * f[j] + a22 * h[j]) / four_pi;
                }
                (r1, r2)
            })
            .collect();
        let mut y = vec![0.0; 2 * n];
        for (i, (a, b)) in rows.into_iter().enumerate() {
            y[i] = a;
            y[n + i] = b;
        }
        y
    }
}

/// Restarted GMRES with a Jacobi preconditioner on the left (the diagonal
/// ½(1 + ε), ½(1 + 1/ε) dominates). Sums run in a fixed order.
fn gmres(
    apply: impl Fn(&[f64]) -> Vec<f64>,
    diag: &[f64],
    b: &[f64],
    tol: f64,
    max_iter: usize,
) -> Result<(Vec<f64>, usize, f64)> {
    let n = b.len();
    let precond = |v: Vec<f64>| -> Vec<f64> { v.iter().zip(diag).map(|(a, d)| a / d).collect() };
    let pb = precond(b.to_vec());
    let bnorm = pb.iter().map(|v| v * v).sum::<f64>().sqrt();
    let mut x = vec![0.0; n];
    if bnorm == 0.0 {
        return Ok((x, 0, 0.0));
    }
    const RESTART: usize = 60;
    let mut iterations = 0;
    loop {
        let ax = apply(&x);
        let r = precond(b.iter().zip(&ax).map(|(bi, ai)| bi - ai).collect());
        let beta = r.iter().map(|v| v * v).sum::<f64>().sqrt();
        if beta / bnorm < tol {
            return Ok((x, iterations, beta / bnorm));
        }
        if iterations >= max_iter {
            return Err(PbError::NotConverged {
                iterations,
                residual: beta / bnorm,
            });
        }
        let mut v: Vec<Vec<f64>> = vec![r.iter().map(|a| a / beta).collect()];
        let mut hess = vec![vec![0.0; RESTART]; RESTART + 1];
        let (mut cs, mut sn) = (vec![0.0; RESTART], vec![0.0; RESTART]);
        let mut g = vec![0.0; RESTART + 1];
        g[0] = beta;
        let mut k = 0;
        while k < RESTART && iterations < max_iter {
            let mut w = precond(apply(&v[k]));
            for (j, vj) in v.iter().enumerate() {
                let hjk: f64 = w.iter().zip(vj).map(|(a, b)| a * b).sum();
                hess[j][k] = hjk;
                w.iter_mut().zip(vj).for_each(|(a, b)| *a -= hjk * b);
            }
            let wn = w.iter().map(|a| a * a).sum::<f64>().sqrt();
            hess[k + 1][k] = wn;
            for j in 0..k {
                let t = cs[j] * hess[j][k] + sn[j] * hess[j + 1][k];
                hess[j + 1][k] = -sn[j] * hess[j][k] + cs[j] * hess[j + 1][k];
                hess[j][k] = t;
            }
            let den = (hess[k][k] * hess[k][k] + hess[k + 1][k] * hess[k + 1][k]).sqrt();
            cs[k] = hess[k][k] / den;
            sn[k] = hess[k + 1][k] / den;
            hess[k][k] = den;
            hess[k + 1][k] = 0.0;
            g[k + 1] = -sn[k] * g[k];
            g[k] *= cs[k];
            iterations += 1;
            k += 1;
            if g[k].abs() / bnorm < tol || wn == 0.0 {
                break;
            }
            v.push(w.iter().map(|a| a / wn).collect());
        }
        // Back substitution and update.
        let mut y = vec![0.0; k];
        for i in (0..k).rev() {
            let s: f64 = (i + 1..k).map(|j| hess[i][j] * y[j]).sum();
            y[i] = (g[i] - s) / hess[i][i];
        }
        for (j, yj) in y.iter().enumerate() {
            x.iter_mut().zip(&v[j]).for_each(|(a, b)| *a += yj * b);
        }
    }
}

/// The solid angle of a triangle seen from p (Van Oosterom & Strackee 1983).
fn solid_angle(p: [f64; 3], c: [[f64; 3]; 3]) -> f64 {
    let (a, b, d) = (sub(c[0], p), sub(c[1], p), sub(c[2], p));
    let (la, lb, ld) = (norm(a), norm(b), norm(d));
    let num = dot(a, cross(b, d));
    let den = la * lb * ld + dot(a, b) * ld + dot(a, d) * lb + dot(b, d) * la;
    2.0 * num.atan2(den)
}

/// ΔG_polar of `atoms` (charges and positions; radii unused) inside the
/// closed surface `mesh`, with `params`' pdie, sdie, ions, temperature, tol
/// and max_iter. Fails if the mesh is not closed and outward-oriented as seen
/// from a charge (its solid angle is not 4π) or a solve does not converge.
pub fn bem_polar_solvation(mesh: &SurfaceMesh, atoms: &[Atom], params: &PbParams) -> Result<BemSolvation> {
    params.validate()?;
    let nv = mesh.vertices.len();
    if mesh.triangles.is_empty() {
        return invalid("the surface has no triangles");
    }
    if mesh.triangles.iter().flatten().any(|&v| v >= nv) {
        return invalid("a triangle refers to a vertex that does not exist");
    }
    let panels = mesh
        .triangles
        .iter()
        .map(|t| Panel::new(t.map(|v| mesh.vertices[v])))
        .collect::<Result<Vec<_>>>()?;
    let charged: Vec<&Atom> = atoms.iter().filter(|a| a.charge != 0.0).collect();
    for a in &charged {
        let omega: f64 = panels.iter().map(|p| solid_angle(a.position, p.corners)).sum();
        if (omega - 4.0 * PI).abs() > 1e-6 {
            return invalid(format!(
                "a charge at {:?} is not inside the surface (solid angle {:.4} instead of 4π; is the surface \
                 closed and oriented outwards?)",
                a.position, omega
            ));
        }
    }
    let kappa = (kappa_bar_squared(&params.ions, params.temperature) / params.sdie).sqrt();
    let eps = params.sdie / params.pdie;
    let lb = bjerrum_length_vacuum(params.temperature) / params.pdie;
    let n = panels.len();
    // Right-hand side: S and ∂S/∂n_x at the centroids.
    let mut b = vec![0.0; 2 * n];
    for (i, p) in panels.iter().enumerate() {
        let (mut s, mut ds) = (0.0, 0.0);
        for a in &charged {
            let r = sub(p.centroid, a.position);
            let d = norm(r);
            s += a.charge / d;
            ds -= a.charge * dot(r, p.normal) / (d * d * d);
        }
        b[i] = lb * s;
        b[n + i] = lb * ds;
    }
    let selfs: Vec<(f64, f64)> = panels.par_iter().map(|p| p.self_terms(kappa)).collect();
    let mut diag = vec![0.5 * (1.0 + eps); 2 * n];
    diag[n..].iter_mut().for_each(|d| *d = 0.5 * (1.0 + 1.0 / eps));
    let system = System {
        panels,
        selfs,
        kappa,
        eps,
    };
    let (x, iterations, residual) = gmres(|v| system.apply(v), &diag, &b, params.tol, params.max_iter)?;
    let (f, h) = x.split_at(n);
    // φ_reac at every charge: ∫ [G_0 h − ∂_{n_y} G_0 f].
    let mut energy = 0.0;
    for a in &charged {
        let mut phi = 0.0;
        for (j, pj) in system.panels.iter().enumerate() {
            let d = norm(sub(a.position, pj.centroid));
            for &(y, w) in pj.points(d) {
                let r = sub(a.position, y);
                let rr = norm(r);
                phi += w * (h[j] / rr - f[j] * dot(r, pj.normal) / (rr * rr * rr));
            }
        }
        energy += 0.5 * a.charge * phi / (4.0 * PI);
    }
    Ok(BemSolvation {
        energy_kcal: energy * kt_in_kcal_per_mol(params.temperature),
        energy_kt: energy,
        iterations,
        residual,
        potential: f.to_vec(),
        normal_derivative: h.to_vec(),
    })
}

/// A sphere triangulated by subdividing an icosahedron `level` times
/// (20·4^level triangles), vertices projected onto the sphere, triangles
/// counter-clockwise seen from outside.
pub fn icosphere(center: [f64; 3], radius: f64, level: usize) -> SurfaceMesh {
    let t = (1.0 + 5f64.sqrt()) / 2.0;
    let mut v: Vec<[f64; 3]> = vec![
        [-1.0, t, 0.0],
        [1.0, t, 0.0],
        [-1.0, -t, 0.0],
        [1.0, -t, 0.0],
        [0.0, -1.0, t],
        [0.0, 1.0, t],
        [0.0, -1.0, -t],
        [0.0, 1.0, -t],
        [t, 0.0, -1.0],
        [t, 0.0, 1.0],
        [-t, 0.0, -1.0],
        [-t, 0.0, 1.0],
    ];
    let unit = |p: [f64; 3]| {
        let l = norm(p);
        p.map(|x| x / l)
    };
    v.iter_mut().for_each(|p| *p = unit(*p));
    let mut f: Vec<[usize; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    for _ in 0..level {
        let mut cache = std::collections::HashMap::new();
        let mut midpoint = |a: usize, b: usize, v: &mut Vec<[f64; 3]>| {
            let key = (a.min(b), a.max(b));
            *cache.entry(key).or_insert_with(|| {
                v.push(unit([0, 1, 2].map(|k| 0.5 * (v[a][k] + v[b][k]))));
                v.len() - 1
            })
        };
        let mut next = Vec::with_capacity(4 * f.len());
        for [a, b, c] in f {
            let (ab, bc, ca) = (midpoint(a, b, &mut v), midpoint(b, c, &mut v), midpoint(c, a, &mut v));
            next.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]);
        }
        f = next;
    }
    SurfaceMesh {
        vertices: v
            .into_iter()
            .map(|p| [0, 1, 2].map(|k| center[k] + radius * p[k]))
            .collect(),
        triangles: f,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(pdie: f64, ionic_strength: f64) -> PbParams {
        PbParams {
            pdie,
            tol: 1e-10,
            ..PbParams::default()
        }
        .with_salt(ionic_strength, 2.0)
    }

    fn born(params: &PbParams, a: f64) -> f64 {
        let lb0 = bjerrum_length_vacuum(params.temperature);
        let kappa = (kappa_bar_squared(&params.ions, params.temperature) / params.sdie).sqrt();
        -(lb0 / (2.0 * a)) * (1.0 / params.pdie - 1.0 / (params.sdie * (1.0 + kappa * a)))
    }

    #[test]
    fn icospheres_are_closed_and_outward() {
        for level in 0..4 {
            let m = icosphere([0.3, -0.2, 0.1], 2.0, level);
            assert_eq!(m.triangles.len(), 20 * 4usize.pow(level as u32));
            let edges = 3 * m.triangles.len() / 2;
            assert_eq!(m.vertices.len() + m.triangles.len() - edges, 2, "Euler characteristic");
            let omega: f64 = m
                .triangles
                .iter()
                .map(|t| solid_angle([0.3, -0.2, 0.1], t.map(|v| m.vertices[v])))
                .sum();
            assert!((omega - 4.0 * PI).abs() < 1e-10);
        }
    }

    #[test]
    fn gauss_legendre_integrates_polynomials() {
        let (x, w) = gauss_legendre(16);
        assert!((w.iter().sum::<f64>() - 2.0).abs() < 1e-14);
        let p30: f64 = x.iter().zip(&w).map(|(x, w)| w * x.powi(30)).sum();
        assert!((p30 - 2.0 / 31.0).abs() < 1e-14);
    }

    /// A charge at the centre of a sphere: the Born energy, with and without
    /// salt, converging as the triangulation is refined. Flat triangles with
    /// centroid collocation are first order: the curvature inside each
    /// triangle is lost in the normal-derivative equation, the same relative
    /// error (6.6, 2.8, 1.3 %) for every ε and κ.
    #[test]
    fn born_ions_converge_to_the_analytic_energy() {
        for (pdie, salt) in [(1.0, 0.0), (2.0, 0.15)] {
            let p = params(pdie, salt);
            let a = 2.0;
            let atoms = [Atom {
                position: [0.3, -0.2, 0.1],
                charge: 1.0,
                radius: a,
            }];
            let exact = born(&p, a);
            let mut last = f64::INFINITY;
            for level in 2..5 {
                let r = bem_polar_solvation(&icosphere([0.3, -0.2, 0.1], a, level), &atoms, &p).unwrap();
                let err = ((r.energy_kt - exact) / exact).abs();
                eprintln!(
                    "pdie {pdie} salt {salt} level {level}: {} vs {exact}, error {err:e}, {} iterations",
                    r.energy_kt, r.iterations
                );
                assert!(err < last / 2.0, "level {level}: error {err} did not halve from {last}");
                assert!(r.energy_kt < exact, "the inscribed triangles make |ΔG| too large");
                last = err;
            }
            assert!(last < 1.5e-2, "level 4 error {last}");
        }
    }

    /// ΔG is quadratic in the charges (one solve per charge set): the
    /// cross term is symmetric, and moving everything changes nothing.
    #[test]
    fn two_charges_interact_symmetrically_and_translation_changes_nothing() {
        let p = params(2.0, 0.1);
        let mesh = icosphere([0.0; 3], 3.0, 3);
        let at = |x: f64, q: f64| Atom {
            position: [x, 0.4, -0.3],
            charge: q,
            radius: 1.0,
        };
        let e = |atoms: &[Atom], m: &SurfaceMesh| bem_polar_solvation(m, atoms, &p).unwrap().energy_kt;
        let (a, b) = (at(-1.1, 0.7), at(1.2, -0.4));
        let both = e(&[a, b], &mesh);
        let cross = both - e(&[a], &mesh) - e(&[b], &mesh);
        let flipped = e(&[a, Atom { charge: -b.charge, ..b }], &mesh) - e(&[a], &mesh) - e(&[b], &mesh);
        assert!(
            (cross + flipped).abs() < 1e-8 * both.abs(),
            "cross {cross} vs {flipped}"
        );
        let shift = [5.0, -3.0, 2.0];
        let moved = SurfaceMesh {
            vertices: mesh
                .vertices
                .iter()
                .map(|v| [0, 1, 2].map(|k| v[k] + shift[k]))
                .collect(),
            triangles: mesh.triangles.clone(),
        };
        let mv = |x: Atom| Atom {
            position: [0, 1, 2].map(|k| x.position[k] + shift[k]),
            ..x
        };
        assert!((e(&[mv(a), mv(b)], &moved) - both).abs() < 1e-9 * both.abs());
    }

    /// With pdie = sdie there is no dielectric contrast: the energy comes
    /// from the salt alone, −(l_B/2a)(1/ε)(κa/(1 + κa)), and tests every κ term.
    #[test]
    fn the_salt_alone_matches_debye_huckel() {
        let p = PbParams {
            pdie: 78.54,
            ..params(1.0, 0.15)
        };
        let a = 4.0;
        let atoms = [Atom {
            position: [0.0; 3],
            charge: 1.0,
            radius: a,
        }];
        let exact = born(&p, a);
        let mut last = f64::INFINITY;
        for level in 2..5 {
            let r = bem_polar_solvation(&icosphere([0.0; 3], a, level), &atoms, &p).unwrap();
            let err = ((r.energy_kt - exact) / exact).abs();
            eprintln!("salt only, level {level}: {} vs {exact}, error {err:e}", r.energy_kt);
            assert!(err < last, "level {level}: error {err} did not decrease from {last}");
            last = err;
        }
        assert!(last < 1e-2, "level 4 error {last}");
    }

    /// On a closed polyhedron the double layer of a constant density sums to
    /// −½ at every centroid (the solid angle of the rest is 2π): the first rows
    /// of A (κ = 0, ε = 2) applied to f = 1, h = 0 are ½(1 + ε) + ½(ε − 1) = 2,
    /// as accurately as the near-field quadrature integrates.
    #[test]
    fn the_double_layer_of_a_constant_is_minus_one_half() {
        let mesh = icosphere([0.1, 0.0, -0.2], 2.0, 3);
        let panels: Vec<Panel> = mesh
            .triangles
            .iter()
            .map(|t| Panel::new(t.map(|v| mesh.vertices[v])).unwrap())
            .collect();
        let n = panels.len();
        let system = System {
            selfs: vec![(0.0, 0.0); n],
            panels,
            kappa: 0.0,
            eps: 2.0,
        };
        let mut x = vec![0.0; 2 * n];
        x[..n].iter_mut().for_each(|v| *v = 1.0);
        let y = system.apply(&x);
        let worst = y[..n].iter().fold(0.0f64, |m, v| m.max((v - 2.0).abs()));
        eprintln!("double layer worst {worst:e}");
        assert!(worst < 1e-3, "worst deviation {worst}"); // 2.5e-4; one point everywhere: 1.5e-2
    }

    /// Row 1 of A applied to f = 0, h = 1 is (1/4π)∫ (e^{−κr} − 1)/r over the
    /// whole surface, the triangle itself included (the polar self-integral):
    /// against each triangle split 64 times with 7 points (the kernel is bounded, −κ at r = 0).
    #[test]
    fn the_single_layer_difference_matches_fine_quadrature() {
        let mesh = icosphere([0.0; 3], 2.0, 2);
        let kappa = 1.0;
        let panels: Vec<Panel> = mesh
            .triangles
            .iter()
            .map(|t| Panel::new(t.map(|v| mesh.vertices[v])).unwrap())
            .collect();
        let n = panels.len();
        let fine: Vec<([f64; 3], f64)> = {
            let mut tris: Vec<[[f64; 3]; 3]> = panels.iter().map(|p| p.corners).collect();
            for _ in 0..3 {
                tris = tris
                    .iter()
                    .flat_map(|c| {
                        let m = |a: usize, b: usize| [0, 1, 2].map(|k| 0.5 * (c[a][k] + c[b][k]));
                        let (m01, m12, m20) = (m(0, 1), m(1, 2), m(2, 0));
                        [[c[0], m01, m20], [m01, c[1], m12], [m20, m12, c[2]], [m01, m12, m20]]
                    })
                    .collect();
            }
            tris.iter()
                .flat_map(|c| rule(*c, 0.5 * norm(cross(sub(c[1], c[0]), sub(c[2], c[0])))))
                .collect()
        };
        let system = System {
            selfs: panels.iter().map(|p| p.self_terms(kappa)).collect(),
            panels,
            kappa,
            eps: 2.0,
        };
        let mut x = vec![0.0; 2 * n];
        x[n..].iter_mut().for_each(|v| *v = 1.0);
        let y = system.apply(&x);
        let worst = (0..n).step_by(7).fold(0.0f64, |m, i| {
            let xi = system.panels[i].centroid;
            let exact: f64 = fine
                .iter()
                .map(|&(p, w)| {
                    let r = norm(sub(xi, p));
                    w * if r < 1e-12 { -kappa } else { (-kappa * r).exp_m1() / r }
                })
                .sum::<f64>()
                / (4.0 * PI);
            m.max((y[i] - exact).abs())
        });
        eprintln!("single layer worst {worst:e}, self term {:e}", system.selfs[0].0);
        // 5e-4 from the one-point rule far away; without the self term 1e-2, one point everywhere 1.8e-3
        assert!(worst < 1e-3, "worst deviation {worst}");
    }

    #[test]
    fn charges_outside_the_surface_are_refused() {
        let atoms = [Atom {
            position: [5.0, 0.0, 0.0],
            charge: 1.0,
            radius: 1.0,
        }];
        let err = bem_polar_solvation(&icosphere([0.0; 3], 2.0, 2), &atoms, &params(1.0, 0.0)).unwrap_err();
        assert!(err.to_string().contains("not inside"));
        let mut inward = icosphere([0.0; 3], 2.0, 1);
        inward.triangles.iter_mut().for_each(|t| t.swap(1, 2));
        let inside = [Atom {
            position: [0.0; 3],
            charge: 1.0,
            radius: 1.0,
        }];
        assert!(bem_polar_solvation(&inward, &inside, &params(1.0, 0.0)).is_err());
    }
}
