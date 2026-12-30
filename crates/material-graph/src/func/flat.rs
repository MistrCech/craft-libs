// SPDX-License-Identifier: MIT OR Apache-2.0
//! Runs what a function computes at each pixel as a straight list of operations on single numbers, [`WIDE`] pixels
//! through each together. [`super::trace`] works the list out for one binding; the [`super::vm`], which decides on demand
//! what to compute and keeps every value as a [`Value`], runs what has none. Each operation computes exactly what the
//! interpreter's computes, rounding included.

use super::code::NONE;
use super::{B, FnEnv, HUGE, Num, U, Value, clean, div_large, engine_atan2, engine_sin, gpu_turn, sample_filtered_as};
use crate::lcg_rand as sr;
use crate::math;
use crate::noise::rnd;
use crate::tex::{GreyIn, ImgRef, Texels, lum};

/// What a value's lanes hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Int,
    Float,
    /// a truth value, 1 or 0 in one lane
    Truth,
}

/// An operation giving one number of up to three.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum K {
    Add,
    Sub,
    Mul,
    DivLarge,
    Min,
    Max,
    Bin(B),
    Un(U),
    Lerp,
    /// `a * b + c`, rounded once
    Fma,
    Clamp,
    Smooth,
    /// the operations of whole numbers, which single precision doesn't round
    BinInt(B),
    UnInt(U),
    ClampInt,
    Trunc,
    /// to single precision
    Round,
    /// a comparison of two numbers: 1 where it holds, else 0
    Cmp(B),
    Or,
    And,
    Not,
    /// the second where the first (1 or 0) holds, else the third
    Select,
    PosX,
    PosY,
    /// the plain random number of a pixel: what its position is mixed with, and the seed
    Noise {
        x: i32,
        y: i32,
        seed: u32,
    },
    /// the generator's state (`lcg_rand`) from a seed: at the pixel, at position 0, and the seed itself
    Start,
    StartAtZero,
    Low24,
    /// the generator's next state, by a multiplier and an increment
    Step(u32, u32),
    /// the random number of a state
    Output,
}

impl K {
    /// Whether it gives something else at each pixel, whatever it is given.
    pub(super) fn by_pixel(self) -> bool {
        matches!(self, K::PosX | K::PosY | K::Noise { .. } | K::Start)
    }

    /// Whether single precision holds what it gives (`single`: in a program that computes in single precision). A choice
    /// gives what it is given.
    pub(super) fn short(self, single: bool) -> bool {
        match self {
            K::BinInt(_) | K::UnInt(_) | K::ClampInt | K::Trunc | K::Select => false,
            K::Round | K::Cmp(_) | K::Or | K::And | K::Not | K::Noise { .. } => true,
            K::Start | K::StartAtZero | K::Low24 | K::Step(..) | K::Output => true,
            _ => single,
        }
    }

    /// How many numbers it reads.
    fn reads(self) -> usize {
        match self {
            K::PosX | K::PosY | K::Noise { .. } => 0,
            K::Un(_) | K::UnInt(_) | K::Trunc | K::Round | K::Not => 1,
            K::Start | K::StartAtZero | K::Low24 | K::Step(..) | K::Output => 1,
            K::Lerp | K::Fma | K::Clamp | K::Smooth | K::ClampInt | K::Select => 3,
            _ => 2,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum FOp {
    /// `k` of the slots `a` (as many as it reads) into slot `d`
    One { k: K, d: u32, a: [u32; 3] },
    /// an image read at (`u`, `v`) into the slots `d` (`NONE`: a lane nothing reads)
    Sample { d: [u32; 4], u: u32, v: u32, image: u32, filter: Option<u32>, grey: bool },
}

impl FOp {
    fn reads(&self) -> impl Iterator<Item = u32> + use<> {
        let (a, n) = match *self {
            FOp::One { k, a, .. } => (a, k.reads()),
            FOp::Sample { u, v, .. } => ([u, v, NONE], 2),
        };
        a.into_iter().take(n)
    }

    fn writes(&self) -> impl Iterator<Item = u32> + use<> {
        let d = match *self {
            FOp::One { d, .. } => [d, NONE, NONE, NONE],
            FOp::Sample { d, .. } => d,
        };
        d.into_iter().filter(|d| *d != NONE)
    }

    /// The same operation with `f` of each slot it reads, then `g` of each it writes.
    fn moved(self, mut f: impl FnMut(u32) -> u32, mut g: impl FnMut(u32) -> u32) -> FOp {
        match self {
            FOp::One { k, d, a } => {
                let mut to = [0; 3];
                for (to, a) in to.iter_mut().zip(a).take(k.reads()) {
                    *to = f(a);
                }
                FOp::One { k, d: g(d), a: to }
            }
            FOp::Sample { d, u, v, image, filter, grey } => {
                let (u, v) = (f(u), f(v));
                FOp::Sample { d: d.map(|d| if d == NONE { NONE } else { g(d) }), u, v, image, filter, grey }
            }
        }
    }
}

/// What a comparison gives of `p` and `q`, as the interpreter compares two single numbers.
#[inline(always)]
fn holds(op: B, p: f64, q: f64) -> bool {
    match op {
        B::Lt => p < q,
        B::Le => p <= q,
        B::Gt => p > q,
        B::Ge => p >= q,
        B::Eq => p == q,
        _ => p != q,
    }
}

/// How many pixels [`Flat::run_many`] takes through each operation together.
const WIDE: usize = 64;

/// A program made straight for one binding of one frame.
pub(super) struct Flat {
    ops: Vec<FOp>,
    /// how many slots the operations use, and the first of them, which hold for the binding
    slots: usize,
    held: Vec<f64>,
    out: [u32; 4],
    lanes: u8,
    kind: Kind,
    single: bool,
    /// the slots for [`WIDE`] pixels, slot by slot, made by the first run
    wide: Vec<f64>,
}

/// Slot `i` of the wide slots at every pixel.
#[inline(always)]
fn row(s: &[f64], i: u32) -> [f64; WIDE] {
    let at = i as usize * WIDE;
    s.get(at..at + WIDE).and_then(|r| r.try_into().ok()).unwrap_or([0.0; WIDE])
}

/// Slot `i` of the wide slots at the first `m` pixels set to `r`'s.
#[inline(always)]
fn put_row(s: &mut [f64], i: u32, r: &[f64; WIDE], m: usize) {
    let at = i as usize * WIDE;
    if let Some(d) = s.get_mut(at..at + m) {
        d.copy_from_slice(r.get(..m).unwrap_or(&[]));
    }
}

/// A value as a slot holds it: rounded to single precision with `SINGLE`.
#[inline(always)]
fn held<const SINGLE: bool>(x: f64) -> f64 {
    if SINGLE { f64::from(x as f32) } else { x }
}

/// Slot `i` at the first `m` pixels set to `f` of `x` there, as [`held`] holds it.
#[inline(always)]
fn put1<const SINGLE: bool>(s: &mut [f64], i: u32, m: usize, x: &[f64; WIDE], f: impl Fn(f64) -> f64) {
    let at = i as usize * WIDE;
    if let Some(d) = s.get_mut(at..at + m) {
        for (o, &x) in d.iter_mut().zip(x) {
            *o = held::<SINGLE>(f(x));
        }
    }
}

/// Slot `i` at the first `m` pixels set to `f` of `x` and `y` there, as [`held`] holds it.
#[inline(always)]
fn put2<const SINGLE: bool>(s: &mut [f64], i: u32, m: usize, (x, y): (&[f64; WIDE], &[f64; WIDE]), f: impl Fn(f64, f64) -> f64) {
    let at = i as usize * WIDE;
    if let Some(d) = s.get_mut(at..at + m) {
        for ((o, &x), &y) in d.iter_mut().zip(x).zip(y) {
            *o = held::<SINGLE>(f(x, y));
        }
    }
}

/// Slot `i` at the first `m` pixels set to `f` of `x`, `y` and `z` there, as [`held`] holds it.
#[inline(always)]
fn put3<const SINGLE: bool>(
    s: &mut [f64],
    i: u32,
    m: usize,
    (x, y, z): (&[f64; WIDE], &[f64; WIDE], &[f64; WIDE]),
    f: impl Fn(f64, f64, f64) -> f64,
) {
    let at = i as usize * WIDE;
    if let Some(d) = s.get_mut(at..at + m) {
        for (((o, &x), &y), &z) in d.iter_mut().zip(x).zip(y).zip(z) {
            *o = held::<SINGLE>(f(x, y, z));
        }
    }
}

/// Operation `k` of the slots `a` at each of the pixels `pos` together, among the wide slots `s`, into slot `d`.
fn wide_op<const SINGLE: bool>(k: K, d: u32, a: [u32; 3], s: &mut [f64], pos: &[[f64; 2]]) {
    let m = pos.len();
    let [x, y, z] = a;
    match k {
        K::Add => put2::<SINGLE>(s, d, m, (&row(s, x), &row(s, y)), |p, q| clean(p + q)),
        K::Sub => put2::<SINGLE>(s, d, m, (&row(s, x), &row(s, y)), |p, q| clean(p - q)),
        K::Mul => put2::<SINGLE>(s, d, m, (&row(s, x), &row(s, y)), |p, q| clean(p * q)),
        K::DivLarge => put2::<SINGLE>(s, d, m, (&row(s, x), &row(s, y)), |p, q| clean(div_large(p, q))),
        K::Min => put2::<SINGLE>(s, d, m, (&row(s, x), &row(s, y)), |p, q| clean(p.min(q))),
        K::Max => put2::<SINGLE>(s, d, m, (&row(s, x), &row(s, y)), |p, q| clean(p.max(q))),
        K::Bin(op) => put2::<SINGLE>(s, d, m, (&row(s, x), &row(s, y)), |p, q| clean(bin_lane(op, p, q))),
        K::Un(op) => put1::<SINGLE>(s, d, m, &row(s, x), |x| clean(un_lane(op, x))),
        K::Lerp => put3::<SINGLE>(s, d, m, (&row(s, x), &row(s, y), &row(s, z)), |p, q, t| clean(p + (q - p) * t)),
        K::Fma => put3::<SINGLE>(s, d, m, (&row(s, x), &row(s, y), &row(s, z)), |p, q, r| clean(p * q + r)),
        K::Clamp => put3::<SINGLE>(s, d, m, (&row(s, x), &row(s, y), &row(s, z)), clamp_lane),
        K::Smooth => put3::<SINGLE>(s, d, m, (&row(s, x), &row(s, y), &row(s, z)), |lo, hi, v| {
            let t = if (hi - lo).abs() < 1e-12 { if v < lo { 0.0 } else { 1.0 } } else { ((v - lo) / (hi - lo)).clamp(0.0, 1.0) };
            t * t * (3.0 - 2.0 * t)
        }),
        K::BinInt(op) => put2::<false>(s, d, m, (&row(s, x), &row(s, y)), |p, q| clean(int_lane(op, p, q)).trunc()),
        K::UnInt(op) => put1::<false>(s, d, m, &row(s, x), |x| clean(un_lane(op, x)).trunc()),
        K::ClampInt => put3::<false>(s, d, m, (&row(s, x), &row(s, y), &row(s, z)), clamp_lane),
        K::Trunc => put1::<false>(s, d, m, &row(s, x), f64::trunc),
        K::Round => put1::<true>(s, d, m, &row(s, x), |x| x),
        K::Cmp(op) => put2::<false>(s, d, m, (&row(s, x), &row(s, y)), |p, q| truth(holds(op, p, q))),
        K::Or => put2::<false>(s, d, m, (&row(s, x), &row(s, y)), |p, q| truth(p != 0.0 || q != 0.0)),
        K::And => put2::<false>(s, d, m, (&row(s, x), &row(s, y)), |p, q| truth(p != 0.0 && q != 0.0)),
        K::Not => put1::<false>(s, d, m, &row(s, x), |x| truth(x == 0.0)),
        K::Select => put3::<false>(s, d, m, (&row(s, x), &row(s, y), &row(s, z)), |c, p, q| if c != 0.0 { p } else { q }),
        K::Low24 => put1::<false>(s, d, m, &row(s, x), |x| f64::from(seed_of(x) & 0xff_ffff)),
        K::StartAtZero => put1::<false>(s, d, m, &row(s, x), |x| f64::from(sr::pixel_state(seed_of(x), 0.0, 0.0))),
        K::Step(mul, add) => put1::<false>(s, d, m, &row(s, x), |x| f64::from(sr::step((mul, add), x as u32))),
        K::Output => put1::<false>(s, d, m, &row(s, x), |x| sr::output(x as u32)),
        K::PosX => put_at::<SINGLE>(s, d, pos, |_, p| p[0]),
        K::PosY => put_at::<SINGLE>(s, d, pos, |_, p| p[1]),
        K::Noise { x, y, seed } => put_at::<false>(s, d, pos, |_, p| f64::from(rnd((p[0] * 4096.0) as i32 ^ x, (p[1] * 4096.0) as i32 ^ y, seed))),
        K::Start => {
            let seeds = row(s, x);
            put_at::<false>(s, d, pos, |k, p| f64::from(sr::pixel_state(seed_of(seeds.get(k).copied().unwrap_or(0.0)), p[0] as f32, p[1] as f32)));
        }
    }
}

/// Slot `i` at each of the pixels `pos` set to `f` of its number among them and its position.
#[inline(always)]
fn put_at<const SINGLE: bool>(s: &mut [f64], i: u32, pos: &[[f64; 2]], f: impl Fn(usize, [f64; 2]) -> f64) {
    let at = i as usize * WIDE;
    if let Some(d) = s.get_mut(at..at + pos.len()) {
        for (k, (o, &p)) in d.iter_mut().zip(pos).enumerate() {
            *o = held::<SINGLE>(f(k, p));
        }
    }
}

#[inline(always)]
fn truth(x: bool) -> f64 {
    if x { 1.0 } else { 0.0 }
}

/// A random number's seed as the generator takes it.
#[inline(always)]
fn seed_of(x: f64) -> u32 {
    x as i64 as u32
}

#[inline(always)]
fn clamp_lane(x: f64, l: f64, h: f64) -> f64 {
    clean(x.max(l.min(h)).min(l.max(h)))
}

/// What `k` gives of the numbers `a`, for an operation that gives the same at every pixel.
pub(super) fn fold(k: K, a: [f64; 3], single: bool) -> f64 {
    let mut s: Vec<f64> = [0.0].iter().chain(&a).flat_map(|&x| [x; WIDE]).collect();
    if single {
        wide_op::<true>(k, 0, [1, 2, 3], &mut s, &[[0.0; 2]]);
    } else {
        wide_op::<false>(k, 0, [1, 2, 3], &mut s, &[[0.0; 2]]);
    }
    s.first().copied().unwrap_or(0.0)
}

/// The pixels of `t` at the first `m` of a row's (u, v), as [`sample_px`] reads them, a lane for each channel (grey:
/// their luminance in lane 0), the kind of image chosen once for the row.
fn sample_image_row(t: ImgRef, uv: (&[f64; WIDE], &[f64; WIDE]), m: usize, filter: Option<u32>, grey: bool) -> [[f64; WIDE]; 4] {
    match t {
        ImgRef::Rgba(t) => sample_row(t, |p| p, uv, m, filter, grey),
        ImgRef::Grey(GreyIn::F(g, a)) => sample_row(g, |x| [x, x, x, a], uv, m, filter, grey),
        ImgRef::Grey(GreyIn::Q(g)) => sample_row(g, |x| [x, x, x, g.alpha], uv, m, filter, grey),
    }
}

/// [`sample_image_row`] of an image of one kind; `rgba` makes a pixel of it the RGBA one [`sample_px`] gives.
#[inline(always)]
fn sample_row<T: Texels>(
    t: &T,
    rgba: impl Fn(T::P) -> [f32; 4],
    uv: (&[f64; WIDE], &[f64; WIDE]),
    m: usize,
    filter: Option<u32>,
    grey: bool,
) -> [[f64; WIDE]; 4] {
    let mut out = [[0.0; WIDE]; 4];
    for (k, (&u, &v)) in uv.0.iter().zip(uv.1).take(m).enumerate() {
        let px = rgba(sample_filtered_as(t, u as f32, v as f32, filter));
        let px = if grey { [lum(px), 0.0, 0.0, 0.0] } else { px };
        for (o, x) in out.iter_mut().zip(px) {
            if let Some(o) = o.get_mut(k) {
                *o = f64::from(x);
            }
        }
    }
    out
}

/// One lane of [`super::unary`] on a float, before `clean`.
#[inline(always)]
fn un_lane(op: U, x: f64) -> f64 {
    match op {
        U::Neg => -x,
        U::Abs => x.abs(),
        U::Sign => {
            if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            }
        }
        U::Floor => x.floor(),
        U::Ceil => x.ceil(),
        U::Round => x.round(),
        U::Sqrt => x.max(0.0).sqrt(),
        U::Exp => math::exp(x.min(80.0)),
        U::Log => {
            if x > 0.0 {
                math::ln(x)
            } else {
                0.0
            }
        }
        U::LogFloor => {
            if x > 0.0 {
                math::ln(x)
            } else {
                -HUGE
            }
        }
        U::Log2 => {
            if x > 0.0 {
                math::log2(x)
            } else {
                0.0
            }
        }
        U::Sin => math::sin(x),
        U::Cos => math::cos(x),
        U::SinPoly => engine_sin(x),
        U::CosPoly => engine_sin(std::f64::consts::FRAC_PI_2 - x),
        U::SinF32Turns => math::sin(std::f64::consts::TAU * gpu_turn(x)),
        U::CosF32Turns => math::cos(std::f64::consts::TAU * gpu_turn(x)),
        U::Tan => math::tan(x),
        U::Asin => math::asin(x.clamp(-1.0, 1.0)),
        U::Acos => math::acos(x.clamp(-1.0, 1.0)),
        U::Atan => math::atan(x),
        U::Rad => x.to_radians(),
        U::Deg => x.to_degrees(),
        U::Fract => x - x.floor(),
        U::Sat => x.clamp(0.0, 1.0),
        // not made straight (see `trace`)
        U::Not | U::Length | U::Normalize => x,
    }
}

/// One lane of [`super::binary`] when not both operands are integers, before `clean`.
#[inline(always)]
fn bin_lane(op: B, p: f64, q: f64) -> f64 {
    match op {
        B::Add => p + q,
        B::Sub => p - q,
        B::Mul => p * q,
        B::DivLarge => div_large(p, q),
        B::Div => {
            if q == 0.0 {
                0.0
            } else {
                p / q
            }
        }
        B::Mod => {
            if q == 0.0 {
                0.0
            } else {
                let (p, q) = (p as f32, q as f32);
                f64::from(p - q * (p / q).floor())
            }
        }
        B::Pow => {
            let r = math::powf(p, q);
            if p < 0.0 && q.fract() != 0.0 { 0.0 } else { r }
        }
        B::Min => p.min(q),
        B::Max => p.max(q),
        B::Atan2 => math::atan2(p, q),
        B::Atan2Approx => engine_atan2(p, q),
        B::Step => {
            if q < p {
                0.0
            } else {
                1.0
            }
        }
        // not made straight (see `trace`)
        _ => 0.0,
    }
}

/// One lane of [`super::binary`] when both operands are integers, before `clean` and `trunc`.
#[inline(always)]
fn int_lane(op: B, p: f64, q: f64) -> f64 {
    match op {
        B::Div | B::DivLarge => {
            if q == 0.0 {
                0.0
            } else {
                (p / q).trunc()
            }
        }
        B::Mod => {
            if q == 0.0 {
                0.0
            } else {
                p - q * (p / q).floor()
            }
        }
        _ => bin_lane(op, p, q),
    }
}

impl Flat {
    /// The program of `ops`, whose slots `known` says which hold for the binding, giving `lanes` lanes of `kind` from the
    /// slots `out`. Each slot is written by one operation before others read it; here only what the result needs is kept,
    /// and slots are used again once nothing reads them any more, so that a long program's fit the processor's cache.
    pub(super) fn new(ops: Vec<FOp>, known: &[Option<f64>], kind: Kind, lanes: u8, out: [u32; 4], single: bool) -> Option<Flat> {
        // the last operation that reads each slot, seen from the end (`NONE`: none does, `ops.len()`: the result)
        let mut last = vec![NONE; known.len()];
        let end = ops.len() as u32;
        for i in out.into_iter().take(lanes.into()) {
            *last.get_mut(i as usize)? = end;
        }
        let mut keep = Vec::with_capacity(ops.len());
        for (at, op) in (0..end).zip(&ops).rev() {
            if op.writes().all(|i| last.get(i as usize).is_none_or(|l| *l == NONE)) {
                continue;
            }
            for i in op.reads() {
                let l = last.get_mut(i as usize)?;
                if *l == NONE {
                    *l = at;
                }
            }
            keep.push((at, *op));
        }
        keep.reverse();
        let mut to = vec![NONE; known.len()];
        let mut held = Vec::new();
        for ((to, x), l) in to.iter_mut().zip(known).zip(&last) {
            if let (Some(x), true) = (x, *l != NONE) {
                *to = held.len() as u32;
                held.push(*x);
            }
        }
        let mut slots = held.len();
        let mut free: Vec<u32> = Vec::new();
        let mut made = Vec::with_capacity(keep.len());
        for (at, op) in keep {
            let mut written = Vec::new();
            for i in op.writes() {
                if last.get(i as usize).is_some_and(|l| *l != NONE) {
                    let slot = free.pop().unwrap_or_else(|| {
                        slots += 1;
                        slots as u32 - 1
                    });
                    written.push((i, slot));
                }
            }
            let place = |to: &[u32], i: u32| to.get(i as usize).copied().unwrap_or(NONE);
            if op.reads().any(|i| place(&to, i) == NONE) {
                return None;
            }
            made.push(op.moved(|i| place(&to, i), |i| written.iter().find(|w| w.0 == i).map_or(NONE, |w| w.1)));
            for (i, slot) in written {
                *to.get_mut(i as usize)? = slot;
            }
            for i in op.reads() {
                let (l, slot) = (last.get_mut(i as usize)?, place(&to, i));
                if *l == at && slot as usize >= held.len() {
                    free.push(slot);
                    // (an operation that reads it twice frees it once)
                    *l = NONE;
                }
            }
        }
        let mut from = [0; 4];
        for (from, i) in from.iter_mut().zip(out).take(lanes.into()) {
            *from = to.get(i as usize).copied().filter(|i| *i != NONE)?;
        }
        Some(Flat { ops: made, slots, held, out: from, lanes, kind, single, wide: Vec::new() })
    }

    #[cfg(test)]
    pub(super) fn ops(&self) -> usize {
        self.ops.len()
    }

    /// The function's value at each of `pos` in the environment the frame is bound to, giving `each(k, value)` for the
    /// `k`-th in turn.
    pub(super) fn run_many(&mut self, env: &FnEnv, pos: &[[f64; 2]], mut each: impl FnMut(usize, Value)) {
        if self.wide.is_empty() {
            self.wide = self.held.iter().flat_map(|&x| [x; WIDE]).collect();
            self.wide.resize(self.slots * WIDE, 0.0);
        }
        let s = &mut self.wide;
        for (first, chunk) in (0..).step_by(WIDE).zip(pos.chunks(WIDE)) {
            for op in &self.ops {
                match *op {
                    FOp::One { k, d, a } if self.single => wide_op::<true>(k, d, a, s, chunk),
                    FOp::One { k, d, a } => wide_op::<false>(k, d, a, s, chunk),
                    FOp::Sample { d, u, v, image, filter, grey } => {
                        let at = (&row(s, u), &row(s, v));
                        let out = match env.images.get(image as usize) {
                            None => [[0.0; WIDE]; 4],
                            Some((_, t)) => sample_image_row(*t, at, chunk.len(), filter, grey),
                        };
                        // (an image's numbers are single precision's already)
                        for (d, r) in d.into_iter().zip(&out).filter(|(d, _)| *d != NONE) {
                            put_row(s, d, r, chunk.len());
                        }
                    }
                }
            }
            for k in 0..chunk.len() {
                let mut v = [0.0; 4];
                for (o, i) in v.iter_mut().zip(self.out).take(self.lanes.into()) {
                    *o = s.get(i as usize * WIDE + k).copied().unwrap_or(0.0);
                }
                each(
                    first + k,
                    match self.kind {
                        Kind::Truth => Value::Bool(v[0] != 0.0),
                        kind => Value::Num(Num { lanes: self.lanes, int: kind == Kind::Int, v }),
                    },
                );
            }
        }
    }

    /// The function's value at `pos`.
    pub(super) fn run(&mut self, env: &FnEnv, pos: [f64; 2]) -> Option<Value> {
        let mut out = None;
        self.run_many(env, &[pos], |_, v| out = Some(v));
        out
    }
}

#[cfg(test)]
mod sample_tests {
    use super::{WIDE, sample_image_row};
    use crate::func::{sample_filtered, sample_px};
    use crate::tex::{Grey, Grey16, GreyIn, Image, ImgRef, Tex, lum};

    /// A pixel read as the programs read it before: the kind of image matched for each pixel and each texel.
    fn px_by_pixel(t: ImgRef, u: f32, v: f32, filter: Option<u32>) -> [f32; 4] {
        match filter {
            Some(f) => sample_filtered(t, u, v, f),
            None => t.sample(u, v),
        }
    }

    /// A row read as the wide programs read it before, a pixel at a time.
    fn row_by_pixel(t: ImgRef, uv: (&[f64; WIDE], &[f64; WIDE]), m: usize, filter: Option<u32>, grey: bool) -> [[f64; WIDE]; 4] {
        let mut out = [[0.0; WIDE]; 4];
        for (k, (&u, &v)) in uv.0.iter().zip(uv.1).take(m).enumerate() {
            let px = px_by_pixel(t, u as f32, v as f32, filter);
            let px = if grey { [lum(px), 0.0, 0.0, 0.0] } else { px };
            for (o, x) in out.iter_mut().zip(px) {
                o[k] = f64::from(x);
            }
        }
        out
    }

    fn bits(r: &[[f64; WIDE]; 4]) -> Vec<u64> {
        r.iter().flatten().map(|x| x.to_bits()).collect()
    }

    /// Reading with the kind of image chosen once, a pixel or a row at a time, reads what matching it for each pixel
    /// and texel did: RGBA, grey floats with either alpha and grey steps of 8 and 16 bits, small and thin images,
    /// positions outside 0..1, on the edges, none and infinite ones, every filter and none, grey and colour.
    #[test]
    fn reading_an_image_of_one_kind_is_reading_it_by_pixels() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) as u32
        };
        let special = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0, 0.0, 1.0, 1e30, -1e30, 1e-30, 0.5, -0.5, 2.0];
        let filters = [None, Some(0), Some(1), Some(2), Some(3), Some(5), Some(6)];
        let mut cases = 0;
        for (w, h) in [(1, 1), (3, 5), (16, 16), (7, 1), (2, 9)] {
            let value = |i: usize, r: u32| match i % 13 {
                3 => f32::NAN,
                7 => f32::INFINITY,
                9 => -0.0,
                11 => 1e30,
                _ => r as f32 / u32::MAX as f32 * 2.0 - 0.5,
            };
            let tex: Tex = Image {
                w,
                h,
                px: (0..w * h).map(|i| [value(i, next()), value(i + 1, next()), value(i + 5, next()), value(i + 2, next())]).collect(),
            };
            let grey: Grey = Image { w, h, px: (0..w * h).map(|i| value(i, next())).collect() };
            let q8 = Grey16 { w, h, px: (0..w * h).map(|_| (next() % 256) as u16).collect(), div: 255.0, alpha: 1.0 };
            let q16 = Grey16 { w, h, px: (0..w * h).map(|_| (next() % 65536) as u16).collect(), div: 65535.0, alpha: 0.0 };
            let images = [
                ImgRef::Rgba(&tex),
                ImgRef::Grey(GreyIn::F(&grey, 1.0)),
                ImgRef::Grey(GreyIn::F(&grey, 0.0)),
                ImgRef::Grey(GreyIn::Q(&q8)),
                ImgRef::Grey(GreyIn::Q(&q16)),
            ];
            let edges = [0.5 / w as f32, 1.0 - 0.5 / w as f32, 0.5 / h as f32, 1.0 - 0.5 / h as f32];
            for round in 0..40 {
                let mut position = |k: usize| -> f64 {
                    match next() % 8 {
                        0 => f64::from(special[k % special.len()]),
                        1 => f64::from(edges[k % edges.len()]),
                        2 => f64::from(next()) / f64::from(u32::MAX) * 1e-3 + 0.1,
                        _ => f64::from(next()) / f64::from(u32::MAX) * 6.0 - 3.0,
                    }
                };
                let us: [f64; WIDE] = std::array::from_fn(&mut position);
                let vs: [f64; WIDE] = std::array::from_fn(&mut position);
                let m = [WIDE, 1, 37, 0][round % 4];
                for t in images {
                    for filter in filters {
                        for (&u, &v) in us.iter().zip(&vs) {
                            let (u, v) = (u as f32, v as f32);
                            let (one, by_pixel) = (sample_px(t, u, v, filter), px_by_pixel(t, u, v, filter));
                            assert_eq!(one.map(f32::to_bits), by_pixel.map(f32::to_bits), "{w}x{h} at ({u}, {v}), filter {filter:?}");
                            cases += 1;
                        }
                        for grey in [false, true] {
                            let (row, by_pixel) = (sample_image_row(t, (&us, &vs), m, filter, grey), row_by_pixel(t, (&us, &vs), m, filter, grey));
                            assert_eq!(bits(&row), bits(&by_pixel), "{w}x{h} row of {m}, filter {filter:?}, grey {grey}");
                        }
                    }
                }
            }
        }
        assert!(cases > 400_000, "{cases} pixels read");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VALUES: [f64; 22] = [
        0.0, -0.0, 1.0, -1.0, 0.5, -0.25, 2.75, -3.5, 0.1, 1e-13, 7.0, 1e30, -1e30, 3.0e38, 16777217.0, 123.456, -0.7, 0.999, 1e-40, 80.5, 6.3,
        -100.0,
    ];

    fn same(x: f64, v: &Value) -> bool {
        matches!(v, Value::Num(Num { lanes: 1, int: false, v }) if v[0].to_bits() == x.to_bits())
    }

    #[test]
    fn a_lane_computes_what_the_interpreter_computes() {
        use U::*;
        for op in [
            Neg,
            Abs,
            Sqrt,
            Exp,
            Log,
            LogFloor,
            Log2,
            Sin,
            Cos,
            SinPoly,
            CosPoly,
            SinF32Turns,
            CosF32Turns,
            Tan,
            Asin,
            Acos,
            Atan,
            Rad,
            Deg,
            Floor,
            Ceil,
            Round,
            Fract,
            Sign,
            Sat,
        ] {
            for x in VALUES {
                let want = super::super::unary(op, &Value::float(x));
                let got = clean(un_lane(op, x));
                assert!(want.as_ref().is_ok_and(|w| same(got, w)), "{op:?}({x}): {want:?}, {got}");
            }
        }
        use B::*;
        for op in [Add, Sub, Mul, Div, DivLarge, Mod, Pow, Min, Max, Atan2, Atan2Approx, Step] {
            for p in VALUES {
                for q in VALUES {
                    let want = super::super::binary(op, &Value::float(p), &Value::float(q));
                    let got = clean(bin_lane(op, p, q));
                    assert!(want.as_ref().is_ok_and(|w| same(got, w)), "{op:?}({p}, {q}): {want:?}, {got}");
                }
            }
        }
    }
}
