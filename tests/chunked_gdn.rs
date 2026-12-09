//! The chunked gated-delta-rule scan against the serial one, on the host, in f32.
//!
//! `deltanet_seq` walks the T tokens of a chunk one at a time: the state `S` (dk floats per (value head,
//! row)) is decayed, dotted with k, corrected by beta and updated. It measures 2.6 ms a call while its
//! arithmetic corresponds to 0.1 ms of fp32, so it is waiting on that dependency, not on the math.
//!
//! The chunked form from FLA (as written out in Radiance's `libhalo/halo_gdn_chunk_scan.hip` header) turns
//! T serial steps into T/C steps over a C-token block:
//!
//! ```text
//!   ge[j] = e^{g_j}   gg[j] = g_j   gs[j] = e^{g_last - g_j}
//!   U  = K @ S              W = beta * (V - ge * U)      V' = A @ W
//!   P  = Q @ K^T            sA = scale * e^{g_i - g_j} * tril(P)
//!   O  = scale * ge * (Q @ S) + sA @ V'
//!   S  = e^{g_last} * S + V'^T @ (gs * K)
//! ```
//!
//! where `A = (I + tril(diag(beta) * K K^T, -1))^{-1} diag(beta)` is the WY / KKT solve.
//!
//! This file is the guard for that rewrite. It has no GPU code: it computes the serial recurrence and the
//! chunked one over the same random inputs and compares them element by element, so a mistake in the algebra
//! is found here rather than in a kernel that then disagrees with the engine.
//!
//! The numerical rule the Radiance header insists on is asserted too: every decay factor must be <= 1.
//! Splitting the exponent about a per-chunk reference (`e^{g_i - c} * e^{c - g_j}`) is what makes it overflow
//! on one side and underflow on the other, so the test also covers a gate span wide enough to punish that
//! shortcut (their note: 558 nats on real prefill activations).

/// A small deterministic generator: the test needs reproducible inputs without pulling in a crate.
pub struct Rng(u64);

impl Rng {
    fn next_u32(&mut self) -> u32 {
        // xorshift64*, good enough for fixtures.
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }

    /// Uniform in [-1, 1).
    fn sym(&mut self) -> f32 {
        (self.next_u32() as f32 / u32::MAX as f32) * 2.0 - 1.0
    }
}

/// One head's chunk: `t` tokens, key dim `dk`, value dim `dv`.
pub struct Case {
    pub q: Vec<f32>,      // [t][dk]
    pub k: Vec<f32>,      // [t][dk]
    pub v: Vec<f32>,      // [t][dv]
    pub beta: Vec<f32>,   // [t]
    pub g: Vec<f32>,      // [t] log-decay per token
    pub s0: Vec<f32>,     // [dk][dv] initial state
    pub scale: f32,
    pub dk: usize,
    pub dv: usize,
    pub t: usize,
}

impl Case {
    pub fn new(seed: u64, t: usize, dk: usize, dv: usize, gate_span: f32) -> Case {
        let mut r = Rng(seed | 1);
        // Unit-ish vectors: the engine l2-normalises q and k before this point, so their dot products are O(1).
        let unit = |r: &mut Rng, n: usize| -> Vec<f32> {
            let mut v: Vec<f32> = (0..n).map(|_| r.sym()).collect();
            let s = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
            v.iter_mut().for_each(|x| *x /= s);
            v
        };
        let q = (0..t).flat_map(|_| unit(&mut r, dk)).collect();
        let k = (0..t).flat_map(|_| unit(&mut r, dk)).collect();
        let v = (0..t).flat_map(|_| unit(&mut r, dv)).collect();
        let beta: Vec<f32> = (0..t).map(|_| 0.1 + 0.8 * (r.next_u32() as f32 / u32::MAX as f32)).collect();
        // A log-decay that walks from 0 down to -gate_span, which is the shape a real chunk has.
        let g: Vec<f32> = (0..t).map(|i| -(gate_span * i as f32) / (t.max(2) - 1) as f32).collect();
        let s0 = (0..dk * dv).map(|_| 0.05 * r.sym()).collect();
        Case { q, k, v, beta, g, s0, scale: 1.0 / (dk as f32).sqrt(), dk, dv, t }
    }
}

/// The recurrence `deltanet_seq` implements, one token at a time.
///
/// Per token: `S *= e^{g_t}`; `sk = S . k_t`; `d = beta_t * (v_t - sk)`;
/// `S += d k_t^T`; `o_t = scale * (S . q_t)`.
pub fn serial(c: &Case) -> (Vec<f32>, Vec<f32>) {
    let (dk, dv, t) = (c.dk, c.dv, c.t);
    let mut s = c.s0.clone(); // [dk][dv]
    let mut o = vec![0f32; t * dv];
    for i in 0..t {
        let decay = c.g[i].exp();
        for x in s.iter_mut() {
            *x *= decay;
        }
        let kt = &c.k[i * dk..(i + 1) * dk];
        let qt = &c.q[i * dk..(i + 1) * dk];
        let vt = &c.v[i * dv..(i + 1) * dv];
        // sk[j] = sum_d S[d][j] * k[d]
        let mut d = vec![0f32; dv];
        for j in 0..dv {
            let mut sk = 0f32;
            for dd in 0..dk {
                sk += s[dd * dv + j] * kt[dd];
            }
            d[j] = c.beta[i] * (vt[j] - sk);
        }
        // S += k^T d
        for dd in 0..dk {
            let kd = kt[dd];
            for j in 0..dv {
                s[dd * dv + j] += kd * d[j];
            }
        }
        // o_t = scale * S . q
        for j in 0..dv {
            let mut oq = 0f32;
            for dd in 0..dk {
                oq += s[dd * dv + j] * qt[dd];
            }
            o[i * dv + j] = oq * c.scale;
        }
    }
    (o, s)
}

/// The chunked form. `chunk` tokens at a time; the state carries between chunks.
pub fn chunked(c: &Case, chunk: usize) -> (Vec<f32>, Vec<f32>) {
    let (dk, dv, t) = (c.dk, c.dv, c.t);
    let mut s = c.s0.clone(); // [dk][dv]
    let mut o = vec![0f32; t * dv];
    for c0 in (0..t).step_by(chunk) {
        let n = chunk.min(t - c0);
        // `g` here is the per-step log-decay; the chunked form needs the CUMSUM within the chunk (FLA's `g` is
        // already a cumsum). `G[j] = sum_{i<=j} g_i` is the decay from the chunk start to token j, so
        // `ge[j] = e^{G[j]}` is what `U = K @ S` needs, and `gs[j] = e^{G_last - G[j]}` stays in (0, 1].
        let mut gc = Vec::with_capacity(n);
        let mut acc = 0f32;
        for j in 0..n {
            acc += c.g[c0 + j];
            gc.push(acc);
        }
        let glast = gc[n - 1];
        let ge: Vec<f32> = gc.iter().map(|x| x.exp()).collect();
        let gs: Vec<f32> = gc.iter().map(|x| (glast - x).exp()).collect();
        for v in ge.iter().chain(gs.iter()) {
            assert!(*v <= 1.0 + 1e-6, "a decay factor above 1 breaks the invariant: {v}");
        }
        // U = K @ S  -> [n][dv]
        let mut u = vec![0f32; n * dv];
        for i in 0..n {
            for j in 0..dv {
                let mut acc = 0f32;
                for dd in 0..dk {
                    acc += c.k[(c0 + i) * dk + dd] * s[dd * dv + j];
                }
                u[i * dv + j] = acc;
            }
        }
        // W = V - ge * U. **No beta here**: A already ends in diag(beta), so V' = A W carries it once.
        // (With n = 1, A = diag(beta) and the serial step wants beta (V - ge U); a beta in W as well would
        // square it, which is what the first version of this file did.)
        let mut w = vec![0f32; n * dv];
        for i in 0..n {
            for j in 0..dv {
                w[i * dv + j] = c.v[(c0 + i) * dv + j] - ge[i] * u[i * dv + j];
            }
        }
        // A = (I + tril(diag(beta) K K^T, -1))^{-1} diag(beta), then V' = A @ W.
        // Build M = I + tril(diag(beta) K K^T, -1) and solve M X = diag(beta) W forward.
        let mut kk = vec![0f32; n * n]; // beta_i * (k_i . k_j)
        for i in 0..n {
            for j in 0..n {
                let mut acc = 0f32;
                for dd in 0..dk {
                    acc += c.k[(c0 + i) * dk + dd] * c.k[(c0 + j) * dk + dd];
                }
                kk[i * n + j] = acc;
            }
        }
        // M = I + strict_lower, where the strict lower part carries the decay:
        //   M[i][j] = beta_i * e^{G_i - G_j} * (k_i . k_j)   for j < i
        // The decay belongs here (not in W): the state that a token sees has already been decayed from
        // every earlier token's position to its own. e^{G_i - G_j} with j < i is <= 1, which is the safe form.
        let mut m = vec![0f32; n * n];
        for i in 0..n {
            for j in 0..n {
                m[i * n + j] = if i == j {
                    1.0
                } else if j < i {
                    c.beta[c0 + i] * (gc[i] - gc[j]).exp() * kk[i * n + j]
                } else {
                    0.0
                };
            }
        }
        // Forward substitution for each column of the right-hand side diag(beta) W.
        let mut vp = vec![0f32; n * dv];
        for i in 0..n {
            for j in 0..dv {
                let mut acc = c.beta[c0 + i] * w[i * dv + j];
                for kk2 in 0..i {
                    acc -= m[i * n + kk2] * vp[kk2 * dv + j];
                }
                vp[i * dv + j] = acc;
            }
        }
        // P = Q @ K^T, sA = scale * e^{g_i - g_j} * tril(P)
        let mut sa = vec![0f32; n * n];
        for i in 0..n {
            for j in 0..=i {
                let mut acc = 0f32;
                for dd in 0..dk {
                    acc += c.q[(c0 + i) * dk + dd] * c.k[(c0 + j) * dk + dd];
                }
                // e^{g_i - g_j} with j <= i: this is the only safe form (span is a difference, not a split).
                let e = (gc[i] - gc[j]).exp();   // G_i - G_j, the same value, in the safe form
                sa[i * n + j] = c.scale * e * acc;
            }
        }
        // O = scale * ge * (Q @ S) + sA @ V'
        let mut qs = vec![0f32; n * dv];
        for i in 0..n {
            for j in 0..dv {
                let mut acc = 0f32;
                for dd in 0..dk {
                    acc += c.q[(c0 + i) * dk + dd] * s[dd * dv + j];
                }
                qs[i * dv + j] = acc;
            }
        }
        for i in 0..n {
            for j in 0..dv {
                let mut acc = c.scale * ge[i] * qs[i * dv + j];
                for kk2 in 0..=i {
                    acc += sa[i * n + kk2] * vp[kk2 * dv + j];
                }
                o[(c0 + i) * dv + j] = acc;
            }
        }
        // S = e^{g_last} * S + V'^T @ (gs * K)
        let mut ns = vec![0f32; dk * dv];
        for dd in 0..dk {
            for j in 0..dv {
                ns[dd * dv + j] = glast.exp() * s[dd * dv + j];
            }
        }
        for j2 in 0..n {
            let wj = gs[j2];
            for dd in 0..dk {
                let kd = c.k[(c0 + j2) * dk + dd] * wj;
                for j in 0..dv {
                    ns[dd * dv + j] += kd * vp[j2 * dv + j];
                }
            }
        }
        s = ns;
    }
    (o, s)
}

fn max_rel(a: &[f32], b: &[f32]) -> f32 {
    let mut m = 0f32;
    for (x, y) in a.iter().zip(b) {
        let d = (x - y).abs();
        let s = x.abs().max(y.abs()).max(1e-6);
        m = m.max(d / s);
    }
    m
}

#[test]
fn chunked_matches_serial_on_a_short_chunk() {
    let c = Case::new(0x9E37_79B9_7F4A_7C15, 16, 32, 16, 8.0);
    let (o_ref, s_ref) = serial(&c);
    let (o_new, s_new) = chunked(&c, 8);
    let (ro, rs) = (max_rel(&o_ref, &o_new), max_rel(&s_ref, &s_new));
    assert!(ro < 2e-4, "outputs disagree: max rel {ro:e}");
    assert!(rs < 2e-4, "final state disagrees: max rel {rs:e}");
}

#[test]
fn chunked_matches_serial_at_the_full_chunk() {
    let c = Case::new(0x1234_5678_9ABC_DEF1, 32, 64, 32, 16.0);
    let (o_ref, s_ref) = serial(&c);
    let (o_new, s_new) = chunked(&c, 32);
    let (ro, rs) = (max_rel(&o_ref, &o_new), max_rel(&s_ref, &s_new));
    assert!(ro < 5e-4, "outputs disagree at chunk 32: max rel {ro:e}");
    assert!(rs < 5e-4, "final state disagrees at chunk 32: max rel {rs:e}");
}

/// The case the Radiance header warns about: a chunk whose gate span reaches hundreds of nats. A form that
/// split the exponent about a per-chunk reference would overflow on one side and underflow on the other;
/// `e^{g_i - g_j}` and `e^{g_last - g_j}` must still agree with the serial walk.
#[test]
fn chunked_survives_a_wide_gate_span() {
    let c = Case::new(0xDEAD_BEEF_CAFE_1234, 16, 32, 16, 558.0);
    let (o_ref, s_ref) = serial(&c);
    let (o_new, s_new) = chunked(&c, 8);
    for (i, v) in o_new.iter().chain(s_new.iter()).enumerate() {
        assert!(v.is_finite(), "value {i} is not finite with a 558-nat span");
    }
    let (ro, rs) = (max_rel(&o_ref, &o_new), max_rel(&s_ref, &s_new));
    assert!(ro < 1e-3, "outputs disagree across a wide span: max rel {ro:e}");
    assert!(rs < 1e-3, "state disagrees across a wide span: max rel {rs:e}");
}

/// Chunking must not depend on where the boundaries fall: 1-token chunks are the serial walk.
#[test]
fn chunk_of_one_is_the_serial_walk() {
    let c = Case::new(0xABCD_1234_5678_9EF0, 12, 32, 16, 4.0);
    let (o_ref, s_ref) = serial(&c);
    let (o_new, s_new) = chunked(&c, 1);
    // 1e-4, not 1e-5: the chunked path forms e^{G_i - G_j} from a cumsum where the walk multiplies the
    // per-step factors, so the two differ in the last f32 bits. Measured 1.06e-5.
    let (ro, rs) = (max_rel(&o_ref, &o_new), max_rel(&s_ref, &s_new));
    assert!(ro < 1e-4, "chunk 1 should reproduce the walk: max rel {ro:e}");
    assert!(rs < 1e-4, "chunk 1 state should reproduce the walk: max rel {rs:e}");
}

/// The initial state is carried, not zeroed: a non-trivial `s0` must survive both forms identically.
#[test]
fn initial_state_is_carried() {
    let mut c = Case::new(0x5555_AAAA_5555_AAAA, 8, 32, 16, 2.0);
    c.s0.iter_mut().for_each(|x| *x *= 10.0);
    let (o_ref, s_ref) = serial(&c);
    let (o_new, s_new) = chunked(&c, 4);
    let (ro, rs) = (max_rel(&o_ref, &o_new), max_rel(&s_ref, &s_new));
    assert!(ro < 1e-4, "outputs with a carried state: max rel {ro:e}");
    assert!(rs < 1e-4, "state with a carried state: max rel {rs:e}");
}