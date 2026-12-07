//! `attn_prefill_gather` (Vulkan) against an fp32 CPU reference, and against the tile sweep on the same cells.
//!
//! The counterpart of `hip::attn_prefill_gather_matches`: same inputs (f16 cache, cell lists of whole 4-cell blocks,
//! dense rows as `count = -1`), same fp32 accumulation order, same 1e-4 ceiling on the max absolute difference.

use rusting_strata::backend::Backend;
use rusting_strata::vulkan::Vk;

fn half_q8(f: f32) -> u16 { half::f16::from_f32(f).to_bits() }

#[test]
fn vulkan_attn_prefill_gather_matches_fp32() {
    let gpu = match Vk::new(0) {
        Ok(g) => g,
        Err(e) => return eprintln!("skipping: no Vulkan device ({e})"),
    };
    let g: &dyn Backend = &gpu;
    // (heads, KV heads, positions before the chunk, output gate): G 12 and G 4 at the first chunk, G 8 (this model)
    // and G 16 at a later one, where dense rows count step + qi + 1.
    for (nh, nkv, step0, gated) in [(24, 2, 0, false), (8, 2, 0, false), (16, 2, 40, false), (32, 2, 40, true)] {
        gather_case(g, nh, nkv, step0, gated);
    }
}

fn gather_case(g: &dyn Backend, nh: usize, nkv: usize, step0: usize, gated: bool) {
    let (hd, t) = (256usize, 64usize);
    let scale = 1.0 / (hd as f32).sqrt();
    let mut st = 11u32 + (nh * 131 + step0) as u32;
    let mut rnd = || {
        st = st.wrapping_mul(1664525).wrapping_add(1013904223);
        (st >> 9) as f32 / 8388608.0 - 0.5
    };
    let q: Vec<f32> = (0..t * nh * hd).map(|_| rnd()).collect();
    // The gate rows as prefill lays them out: per head hd query values, then hd gate values.
    let qg: Vec<f32> = if gated { (0..t * nh * 2 * hd).map(|_| 4.0 * rnd()).collect() } else { vec![] };
    // f16 cache, the layout the shader reads when KV_MODE is 0.
    let rows = (step0 + t) * nkv;
    let mut kc = vec![0u16; rows * hd];
    let mut vc = vec![0u16; rows * hd];
    for dst in [&mut kc, &mut vc] {
        for r in 0..rows {
            for d in 0..hd {
                dst[r * hd + d] = half_q8(rnd() * 0.1);
            }
        }
    }
    let h2 = |buf: &[u16], r: usize, kh: usize, d: usize| -> f32 {
        half::f16::from_bits(buf[(r * nkv + kh) * hd + d]).to_f32()
    };
    // Cell lists of row r (position step0 + r): whole 4-cell blocks, ascending, up to sst's 2052 cells; block 0 stays so
    // no row has an empty list (qsa_select never writes one). Every 16th row is dense (`count = -1`).
    let sst = 1 + 2052 + 4;
    let mut sel = vec![0i32; t * sst];
    for r in 0..t {
        let p = (step0 + r) as i32;
        if r % 16 == 15 {
            sel[r * sst] = -1;
            continue;
        }
        let cells: Vec<i32> = (0..=p / 4)
            .filter(|&b| b == 0 || b % 5 != 0)
            .flat_map(|b| [4 * b, 4 * b + 1, 4 * b + 2, 4 * b + 3])
            .filter(|&c| c <= p)
            .take(2052)
            .collect();
        sel[r * sst] = cells.len() as i32;
        sel[r * sst + 1..r * sst + 1 + cells.len()].copy_from_slice(&cells);
    }
    // CPU reference: fp32 dots in the gather's order, then the softmax normalization and the gate.
    let mut cpu = vec![0f32; q.len()];
    for r in 0..t {
        let dense = sel[r * sst] < 0;
        let n = if dense { step0 + r + 1 } else { sel[r * sst] as usize };
        let own: Vec<i32> = (0..=(step0 + r) as i32).collect();
        let cells: &[i32] = if dense { &own } else { &sel[r * sst + 1..r * sst + 1 + n] };
        for h in 0..nh {
            let kh = h / (nh / nkv);
            let qrow = &q[r * nh * hd + h * hd..r * nh * hd + (h + 1) * hd];
            let mut sc = vec![0f32; n];
            for (j, &c) in cells.iter().enumerate() {
                let mut a = 0f32;
                for d in 0..hd {
                    a += qrow[d] * h2(&kc, c as usize, kh, d);
                }
                sc[j] = a * scale;
            }
            let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = sc.iter().map(|&s| (s - mx).exp()).collect();
            let den: f32 = e.iter().sum();
            for d in 0..hd {
                let mut a = 0f32;
                for (j, &c) in cells.iter().enumerate() {
                    a += e[j] * h2(&vc, c as usize, kh, d);
                }
                let gate = if gated { 1.0 / (1.0 + (-qg[r * nh * 2 * hd + h * 2 * hd + hd + d]).exp()) } else { 1.0 };
                cpu[r * nh * hd + h * hd + d] = a / den * gate;
            }
        }
    }
    let (gq, gk, gv) = (g.alloc(4 * q.len()).unwrap(), g.alloc(2 * kc.len()).unwrap(), g.alloc(2 * vc.len()).unwrap());
    let (go, gsel) = (g.alloc(4 * q.len()).unwrap(), g.alloc(4 * sel.len()).unwrap());
    let gs = g.alloc(4).unwrap();
    let gg = g.alloc(4 * qg.len().max(1)).unwrap();
    g.put(&q, &gq, 0).unwrap();
    g.put(&kc, &gk, 0).unwrap();
    g.put(&vc, &gv, 0).unwrap();
    g.put(&sel, &gsel, 0).unwrap();
    g.put(&[step0 as i32], &gs, 0).unwrap();
    if gated {
        g.put(&qg, &gg, 0).unwrap();
    }
    let qga = if gated { gg.addr() } else { 0 };
    g.attn_prefill_gather(gq.addr(), gk.addr(), gv.addr(), qga, go.addr(), gs.addr(), t, nh, nkv, hd, scale, gsel.addr(), sst).unwrap();
    g.sync().unwrap();
    let gather: Vec<f32> = g.get(&go, 0, q.len()).unwrap();
    let rel = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    // The tile sweep on the same cells (a mask bit per 4-cell block), the path this kernel replaces.
    let mut mask = vec![0u32; t.next_multiple_of(64) * (t + 8).div_ceil(32)];
    let mw = (t + 8).div_ceil(32);
    for r in 0..t {
        if sel[r * sst] < 0 {
            for c in 0..=step0 + r {
                mask[r * mw + (c >> 7)] |= 1u32 << ((c >> 2) & 31);
            }
            continue;
        }
        for j in 0..sel[r * sst] as usize {
            let c = sel[r * sst + 1 + j] as usize;
            mask[r * mw + (c >> 7)] |= 1u32 << ((c >> 2) & 31);
        }
    }
    let (gm, gt) = (g.alloc(4 * mask.len()).unwrap(), g.alloc(4 * q.len()).unwrap());
    g.put(&mask, &gm, 0).unwrap();
    g.attn_prefill_m(gq.addr(), gk.addr(), gv.addr(), qga, gt.addr(), gs.addr(), t, nh, nkv, hd, scale, gm.addr(), mw, 0, 0).unwrap();
    g.sync().unwrap();
    let tile: Vec<f32> = g.get(&gt, 0, q.len()).unwrap();
    let (wg, wt) = (rel(&gather, &cpu), rel(&tile, &cpu));
    eprintln!(
        "G {} step {step0} gate {gated}: gather vs the fp32 reference: {wg:e}; the f16 tile path vs it: {wt:e}; gather vs tile: {:e}",
        nh / nkv,
        rel(&gather, &tile)
    );
    assert!(wg < 1e-4, "G {} step {step0} gate {gated}: gather vs the fp32 reference: max |diff| = {wg} (the tile path is {wt})", nh / nkv);
}
