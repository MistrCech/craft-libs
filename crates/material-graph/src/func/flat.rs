// SPDX-License-Identifier: MIT OR Apache-2.0
//! Runs what a function computes at each pixel as a straight list of float operations, for functions whose
//! [`FlatShape`] allows it. The [`super::vm`] decides on demand what to compute and keeps every value as a [`Value`]; once
//! a frame has run a binding, the shape of every value is known and what holds for the whole binding is computed, so the
//! rest of the pixels need neither. Each operation computes exactly what the interpreter's computes, rounding included.

use super::code::{Code, FlatShape, Inst, NONE};
use super::{B, FnEnv, HUGE, Num, Op, Prog, U, Value, clean, div_large, engine_atan2, engine_sin, gpu_turn, sample_filtered_as, sample_px};
use crate::math;
use crate::tex::{GreyIn, ImgRef, Texels, lum};

/// An operand: where its lanes start, and whether it has one lane that serves every lane of the result.
#[derive(Clone, Copy)]
struct Src {
    at: u32,
    one: bool,
}

impl Src {
    #[inline(always)]
    fn lane(self, s: &[f64], k: usize) -> f64 {
        let i = if self.one { self.at as usize } else { self.at as usize + k };
        s.get(i).copied().unwrap_or(0.0)
    }
}

#[derive(Clone, Copy)]
enum FOp {
    Add {
        d: u32,
        a: u32,
        b: u32,
    },
    Sub {
        d: u32,
        a: u32,
        b: u32,
    },
    Mul {
        d: u32,
        a: u32,
        b: u32,
    },
    DivLarge {
        d: u32,
        a: u32,
        b: u32,
    },
    Min {
        d: u32,
        a: u32,
        b: u32,
    },
    Max {
        d: u32,
        a: u32,
        b: u32,
    },
    Bin {
        op: B,
        d: u32,
        a: Src,
        b: Src,
        n: u8,
    },
    Un {
        op: U,
        d: u32,
        a: u32,
        n: u8,
    },
    Lerp {
        d: u32,
        a: Src,
        b: Src,
        t: Src,
        n: u8,
    },
    Clamp {
        d: u32,
        a: Src,
        lo: Src,
        hi: Src,
        n: u8,
    },
    Smooth {
        d: u32,
        e0: Src,
        e1: Src,
        x: Src,
        n: u8,
    },
    /// a swizzle or a vector made of parts: each lane read from somewhere
    Gather {
        d: u32,
        from: [u32; 4],
        n: u8,
    },
    Sample {
        d: u32,
        at: u32,
        image: u32,
        filter: Option<u32>,
        grey: bool,
    },
    Pos {
        d: u32,
    },
    /// an ordering of two single numbers: 1 where it holds, else 0
    Cmp {
        op: B,
        d: u32,
        a: u32,
        b: u32,
    },
    /// a branch both ways: `a`'s lanes where the condition `c` (1 or 0) holds, else `b`'s
    Select {
        d: u32,
        c: u32,
        a: u32,
        b: u32,
        n: u8,
    },
}

impl FOp {
    /// The slots the operation reads, and the first of those it writes and how many.
    fn slots(&self) -> (Vec<u32>, u32, u32) {
        let lanes = |s: Src, n: u8| (0..u32::from(n)).map(move |k| if s.one { s.at } else { s.at + k });
        match *self {
            FOp::Add { d, a, b }
            | FOp::Sub { d, a, b }
            | FOp::Mul { d, a, b }
            | FOp::DivLarge { d, a, b }
            | FOp::Min { d, a, b }
            | FOp::Max { d, a, b } => (vec![a, b], d, 1),
            FOp::Bin { d, a, b, n, .. } => (lanes(a, n).chain(lanes(b, n)).collect(), d, n.into()),
            FOp::Un { d, a, n, .. } => ((a..a + u32::from(n)).collect(), d, n.into()),
            FOp::Lerp { d, a, b, t: c, n } | FOp::Clamp { d, a, lo: b, hi: c, n } | FOp::Smooth { d, e0: a, e1: b, x: c, n } => {
                (lanes(a, n).chain(lanes(b, n)).chain(lanes(c, n)).collect(), d, n.into())
            }
            FOp::Gather { d, from, n } => (from.into_iter().take(n.into()).collect(), d, n.into()),
            FOp::Sample { d, at, grey, .. } => (vec![at, at + 1], d, if grey { 1 } else { 4 }),
            FOp::Pos { d } => (Vec::new(), d, 2),
            FOp::Cmp { d, a, b, .. } => (vec![a, b], d, 1),
            FOp::Select { d, c, a, b, n } => {
                let n = u32::from(n);
                (std::iter::once(c).chain(a..a + n).chain(b..b + n).collect(), d, n)
            }
        }
    }
}

/// What an ordering gives of `p` and `q`, as the interpreter compares two single numbers.
#[inline(always)]
fn holds(op: B, p: f64, q: f64) -> bool {
    match op {
        B::Lt => p < q,
        B::Le => p <= q,
        B::Gt => p > q,
        _ => p >= q,
    }
}

/// How many pixels [`Flat::run_many`] takes through each operation together.
const WIDE: usize = 64;

/// A program made straight for one binding of one frame.
pub(super) struct Flat {
    ops: Vec<FOp>,
    /// every value's lanes, those that hold for the binding filled in
    slots: Vec<f64>,
    out: u32,
    out_lanes: u8,
    single: bool,
    /// the slots for [`WIDE`] pixels, slot by slot, made by the first [`Flat::run_many`]; empty when they can't be
    /// ([`Flat::widens`])
    wide: Option<Vec<f64>>,
}

/// Slot `i` of the wide slots at every pixel.
#[inline(always)]
fn row(s: &[f64], i: u32) -> [f64; WIDE] {
    let at = i as usize * WIDE;
    s.get(at..at + WIDE).and_then(|r| r.try_into().ok()).unwrap_or([0.0; WIDE])
}

/// Slot `i` of the wide slots at the first `m` pixels set to `r`'s, as [`Flat::run`] puts them (rounded to single
/// precision with `SINGLE`).
#[inline(always)]
fn put_row<const SINGLE: bool>(s: &mut [f64], i: u32, r: &[f64; WIDE], m: usize) {
    let at = i as usize * WIDE;
    if let Some(d) = s.get_mut(at..at + m) {
        for (o, &x) in d.iter_mut().zip(r) {
            *o = held::<SINGLE>(x);
        }
    }
}

/// A value as a slot holds it: rounded to single precision with `SINGLE`.
#[inline(always)]
fn held<const SINGLE: bool>(x: f64) -> f64 {
    if SINGLE { f64::from(x as f32) } else { x }
}

/// Slot `i` at the first `m` pixels set to `f` of `x` there, as [`put_row`] puts it: without a row in between.
#[inline(always)]
fn put1<const SINGLE: bool>(s: &mut [f64], i: u32, m: usize, x: &[f64; WIDE], f: impl Fn(f64) -> f64) {
    let at = i as usize * WIDE;
    if let Some(d) = s.get_mut(at..at + m) {
        for (o, &x) in d.iter_mut().zip(x) {
            *o = held::<SINGLE>(f(x));
        }
    }
}

/// Slot `i` at the first `m` pixels set to `f` of `x` and `y` there, as [`put_row`] puts it: without a row in between.
#[inline(always)]
fn put2<const SINGLE: bool>(s: &mut [f64], i: u32, m: usize, (x, y): (&[f64; WIDE], &[f64; WIDE]), f: impl Fn(f64, f64) -> f64) {
    let at = i as usize * WIDE;
    if let Some(d) = s.get_mut(at..at + m) {
        for ((o, &x), &y) in d.iter_mut().zip(x).zip(y) {
            *o = held::<SINGLE>(f(x, y));
        }
    }
}

/// Slot `i` at the first `m` pixels set to `f` of `x`, `y` and `z` there, as [`put_row`] puts it: without a row in
/// between.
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

/// Lane `k` of an operand among the wide slots, at every pixel.
#[inline(always)]
fn lane_row(s: &[f64], a: Src, k: u32) -> [f64; WIDE] {
    row(s, if a.one { a.at } else { a.at + k })
}

/// One operation of [`Flat::run`] at each of the pixels `pos` together, among the wide slots `s`.
fn wide_op<const SINGLE: bool>(op: &FOp, s: &mut [f64], pos: &[[f64; 2]], env: &FnEnv) {
    let m = pos.len();
    match *op {
        FOp::Add { d, a, b } => put2::<SINGLE>(s, d, m, (&row(s, a), &row(s, b)), |p, q| clean(p + q)),
        FOp::Sub { d, a, b } => put2::<SINGLE>(s, d, m, (&row(s, a), &row(s, b)), |p, q| clean(p - q)),
        FOp::Mul { d, a, b } => put2::<SINGLE>(s, d, m, (&row(s, a), &row(s, b)), |p, q| clean(p * q)),
        FOp::DivLarge { d, a, b } => put2::<SINGLE>(s, d, m, (&row(s, a), &row(s, b)), |p, q| clean(div_large(p, q))),
        FOp::Min { d, a, b } => put2::<SINGLE>(s, d, m, (&row(s, a), &row(s, b)), |p, q| clean(p.min(q))),
        FOp::Max { d, a, b } => put2::<SINGLE>(s, d, m, (&row(s, a), &row(s, b)), |p, q| clean(p.max(q))),
        FOp::Bin { op, d, a, b, n } => {
            for k in 0..u32::from(n) {
                put2::<SINGLE>(s, d + k, m, (&lane_row(s, a, k), &lane_row(s, b, k)), |p, q| clean(bin_lane(op, p, q)));
            }
        }
        FOp::Un { op, d, a, n } => {
            for k in 0..u32::from(n) {
                put1::<SINGLE>(s, d + k, m, &row(s, a + k), |x| clean(un_lane(op, x)));
            }
        }
        FOp::Lerp { d, a, b, t, n } => {
            for k in 0..u32::from(n) {
                put3::<SINGLE>(s, d + k, m, (&lane_row(s, a, k), &lane_row(s, b, k), &lane_row(s, t, k)), |p, q, t| clean(p + (q - p) * t));
            }
        }
        FOp::Clamp { d, a, lo, hi, n } => {
            for k in 0..u32::from(n) {
                put3::<SINGLE>(s, d + k, m, (&lane_row(s, a, k), &lane_row(s, lo, k), &lane_row(s, hi, k)), |x, l, h| {
                    clean(x.max(l.min(h)).min(l.max(h)))
                });
            }
        }
        FOp::Smooth { d, e0, e1, x, n } => {
            for k in 0..u32::from(n) {
                put3::<SINGLE>(s, d + k, m, (&lane_row(s, e0, k), &lane_row(s, e1, k), &lane_row(s, x, k)), |lo, hi, v| {
                    let t = if (hi - lo).abs() < 1e-12 { if v < lo { 0.0 } else { 1.0 } } else { ((v - lo) / (hi - lo)).clamp(0.0, 1.0) };
                    t * t * (3.0 - 2.0 * t)
                });
            }
        }
        FOp::Gather { d, from, n } => {
            for (k, i) in (0..).zip(from).take(n.into()) {
                put_row::<SINGLE>(s, d + k, &row(s, i), m);
            }
        }
        FOp::Sample { d, at, image, filter, grey } => {
            let (us, vs) = (row(s, at), row(s, at + 1));
            let out = match env.images.get(image as usize) {
                None => [[0.0; WIDE]; 4],
                Some((_, t)) => sample_image_row(*t, (&us, &vs), m, filter, grey),
            };
            for (k, r) in (0..).zip(&out).take(if grey { 1 } else { 4 }) {
                put_row::<SINGLE>(s, d + k, r, m);
            }
        }
        FOp::Pos { d } => {
            let (mut x, mut y) = ([0.0; WIDE], [0.0; WIDE]);
            for ((x, y), p) in x.iter_mut().zip(y.iter_mut()).zip(pos) {
                (*x, *y) = (p[0], p[1]);
            }
            put_row::<SINGLE>(s, d, &x, m);
            put_row::<SINGLE>(s, d + 1, &y, m);
        }
        FOp::Cmp { op, d, a, b } => put2::<SINGLE>(s, d, m, (&row(s, a), &row(s, b)), |p, q| if holds(op, p, q) { 1.0 } else { 0.0 }),
        FOp::Select { d, c, a, b, n } => {
            let c = row(s, c);
            for k in 0..u32::from(n) {
                put3::<SINGLE>(s, d + k, m, (&c, &row(s, a + k), &row(s, b + k)), |c, p, q| if c != 0.0 { p } else { q });
            }
        }
    }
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
        // not made straight (see `code::flat_op`)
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
        // not made straight (see `code::flat_op`)
        _ => 0.0,
    }
}

/// The lanes two operands give together, as `lanes_of` has it.
fn lanes2(a: u8, b: u8) -> Option<u8> {
    if a == b || b == 1 {
        Some(a)
    } else if a == 1 {
        Some(b)
    } else {
        None
    }
}

/// What a register holds.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Int,
    Float,
    /// a truth value, 1 or 0 in one lane
    Truth,
}

/// Where each register's lanes start among the slots, how many it has and what it holds.
struct Regs(Vec<(u32, u8, Kind)>);

impl Regs {
    /// A number register.
    fn reg(&self, j: u32) -> Option<(u32, u8)> {
        self.0.get(j as usize).copied().filter(|r| r.0 != NONE && r.2 != Kind::Truth).map(|r| (r.0, r.1))
    }

    /// A register of floats.
    fn float(&self, j: u32) -> Option<(u32, u8)> {
        self.0.get(j as usize).copied().filter(|r| r.0 != NONE && r.2 == Kind::Float).map(|r| (r.0, r.1))
    }

    /// A truth register's slot.
    fn truth(&self, j: u32) -> Option<u32> {
        self.0.get(j as usize).copied().filter(|r| r.0 != NONE && r.2 == Kind::Truth).map(|r| r.0)
    }

    fn src(&self, j: u32) -> Option<(Src, u8)> {
        self.reg(j).map(|(a, n)| (Src { at: a, one: n == 1 }, n))
    }
}

/// Make `p` straight for the binding `frame` last ran (`values`, `images` from it), if its shape allows. Every register the
/// shape names must hold what the last run computed: the result of a successful run in this binding.
pub(super) fn build(p: &Prog, c: &Code, shape: &FlatShape, env: &FnEnv, values: &[Value], images: Option<&[Option<usize>]>) -> Option<Flat> {
    let (regs, mut slots) = registers(c, shape, values)?;
    let mut ops = Vec::with_capacity(shape.order.len());
    for &i in &shape.order {
        let inst = c.insts.get(i as usize)?;
        let [a, b, e, _] = inst.ins;
        if let Op::Bin(op @ (B::Lt | B::Le | B::Gt | B::Ge)) = inst.op {
            let ((x, la), (y, lb)) = (regs.reg(a)?, regs.reg(b)?);
            if la != 1 || lb != 1 {
                return None;
            }
            ops.push(FOp::Cmp { op, d: regs.truth(i)?, a: x, b: y });
            continue;
        }
        let (d, n) = regs.reg(i)?;
        let op = match inst.op {
            Op::Bin(op) => bin_op(&regs, op, d, n, a, b)?,
            Op::Un(op) => {
                let (x, la) = regs.reg(a)?;
                if la != n {
                    return None;
                }
                FOp::Un { op, d, a: x, n }
            }
            Op::Lerp | Op::Clamp | Op::Smooth => three_op(&regs, inst.op, d, n, [a, b, e])?,
            Op::Swizzle => {
                let (idx, len) = c.swizzles.get(inst.x as usize).copied().flatten()?;
                let (x, la) = regs.reg(a)?;
                if len != n {
                    return None;
                }
                let mut from = [0u32; 4];
                for (o, k) in from.iter_mut().zip(idx).take(len as usize) {
                    if k >= la && !(la == 1 && k == 0) {
                        return None;
                    }
                    *o = x + u32::from(k);
                }
                FOp::Gather { d, from, n }
            }
            Op::Vec(lanes, false) if lanes == n => {
                let defaults = c.vec_defaults.get(inst.x as usize).copied().unwrap_or([0.0; 4]);
                FOp::Gather { d, from: vec_from(&regs, inst.ins, lanes, defaults, &mut slots)?, n }
            }
            Op::SampleGray | Op::SampleColor => sample_op(c, inst, &regs, d, n, env, images)?,
            // a sequence the shape lets run straight: its second part's value
            Op::Seq => {
                let (x, lb) = regs.reg(b)?;
                if lb != n {
                    return None;
                }
                FOp::Gather { d, from: [x, x + 1, x + 2, x + 3], n }
            }
            Op::Pos if n == 2 => FOp::Pos { d },
            Op::If => if_op(&regs, shape, values, d, n, [a, b, e])?,
            _ => return None,
        };
        ops.push(op);
    }
    let (out, out_lanes) = regs.reg(c.out)?;
    Some(Flat { ops: needed(ops, slots.len(), out, out_lanes), slots, out, out_lanes, single: p.single, wide: None })
}

/// The registers of `shape` and the slots they start with: those that hold for the binding filled in from `values`.
fn registers(c: &Code, shape: &FlatShape, values: &[Value]) -> Option<(Regs, Vec<f64>)> {
    let mut at = vec![(NONE, 0u8, Kind::Float); c.insts.len()];
    let mut slots = Vec::new();
    for &u in &shape.uniforms {
        let (lanes, kind, v) = match values.get(u as usize) {
            Some(Value::Num(n)) => (n.lanes, if n.int { Kind::Int } else { Kind::Float }, n.v),
            Some(Value::Bool(t)) => (1, Kind::Truth, [if *t { 1.0 } else { 0.0 }; 4]),
            _ => continue,
        };
        *at.get_mut(u as usize)? = (slots.len() as u32, lanes, kind);
        slots.extend(v.iter().take(lanes as usize));
    }
    for &i in &shape.order {
        let (lanes, kind) = match values.get(i as usize)? {
            Value::Num(Num { lanes: lanes @ 1..=4, int: false, .. }) => (*lanes, Kind::Float),
            Value::Bool(_) => (1, Kind::Truth),
            _ => return None,
        };
        *at.get_mut(i as usize)? = (slots.len() as u32, lanes, kind);
        slots.resize(slots.len() + lanes as usize, 0.0);
    }
    Some((Regs(at), slots))
}

/// A branch of floats both ways the same size, into `d` of `n` lanes: the way taken where the condition holds for the
/// binding, else both ways and a choice at each pixel.
fn if_op(regs: &Regs, shape: &FlatShape, values: &[Value], d: u32, n: u8, [c, a, b]: [u32; 3]) -> Option<FOp> {
    let ((x, la), (y, lb)) = (regs.float(a)?, regs.float(b)?);
    if la != n || lb != n {
        return None;
    }
    let t = regs.truth(c)?;
    Some(match values.get(c as usize) {
        Some(Value::Bool(holds)) if shape.uniforms.binary_search(&c).is_ok() => {
            let x = if *holds { x } else { y };
            FOp::Gather { d, from: [x, x + 1, x + 2, x + 3], n }
        }
        _ => FOp::Select { d, c: t, a: x, b: y, n },
    })
}

/// The operations of `ops` the result's lanes (`out`, `lanes` of them) need: none that only a way not taken read.
fn needed(ops: Vec<FOp>, slots: usize, out: u32, lanes: u8) -> Vec<FOp> {
    let mut need = vec![false; slots];
    for i in out..out + u32::from(lanes) {
        if let Some(f) = need.get_mut(i as usize) {
            *f = true;
        }
    }
    let mut keep: Vec<FOp> = Vec::with_capacity(ops.len());
    for op in ops.into_iter().rev() {
        let (reads, d, k) = op.slots();
        if (d..d + k).any(|i| get_flag(&need, i)) {
            for i in reads {
                if let Some(f) = need.get_mut(i as usize) {
                    *f = true;
                }
            }
            keep.push(op);
        }
    }
    keep.reverse();
    keep
}

/// A binary operation into `d` of `n` lanes: the scalar ones of their own, the rest lane by lane.
fn bin_op(regs: &Regs, op: B, d: u32, n: u8, a: u32, b: u32) -> Option<FOp> {
    let ((x, la), (y, lb)) = (regs.src(a)?, regs.src(b)?);
    if lanes2(la, lb)? != n {
        return None;
    }
    Some(match (op, n) {
        (B::Add, 1) => FOp::Add { d, a: x.at, b: y.at },
        (B::Sub, 1) => FOp::Sub { d, a: x.at, b: y.at },
        (B::Mul, 1) => FOp::Mul { d, a: x.at, b: y.at },
        (B::DivLarge, 1) => FOp::DivLarge { d, a: x.at, b: y.at },
        (B::Min, 1) => FOp::Min { d, a: x.at, b: y.at },
        (B::Max, 1) => FOp::Max { d, a: x.at, b: y.at },
        _ => FOp::Bin { op, d, a: x, b: y, n },
    })
}

/// A lerp, clamp or smoothstep into `d` of `n` lanes.
fn three_op(regs: &Regs, op: Op, d: u32, n: u8, [a, b, e]: [u32; 3]) -> Option<FOp> {
    let ((x, la), (y, lb), (z, lc)) = (regs.src(a)?, regs.src(b)?, regs.src(e)?);
    let lanes = match op {
        Op::Clamp => lanes2(la, lanes2(lb, lc)?)?,
        _ => lanes2(lanes2(la, lb)?, lc)?,
    };
    if lanes != n {
        return None;
    }
    Some(match op {
        Op::Lerp => FOp::Lerp { d, a: x, b: y, t: z, n },
        Op::Clamp => FOp::Clamp { d, a: x, lo: y, hi: z, n },
        _ => FOp::Smooth { d, e0: x, e1: y, x: z, n },
    })
}

/// The slots a vector of `lanes` gathers, as `build_vec_ref` fills it: a linked part fills as many lanes as it has, an
/// unlinked one is a default (a constant slot of its own).
fn vec_from(regs: &Regs, parts: [u32; 4], lanes: u8, defaults: [f64; 4], slots: &mut Vec<f64>) -> Option<[u32; 4]> {
    let mut from = [0u32; 4];
    let mut k = 0usize;
    let constant = |k: usize, slots: &mut Vec<f64>| -> u32 {
        slots.push(defaults.get(k).copied().unwrap_or(0.0));
        slots.len() as u32 - 1
    };
    for part in parts {
        if k >= lanes as usize {
            break;
        }
        if part == NONE {
            *from.get_mut(k)? = constant(k, slots);
            k += 1;
        } else {
            let (x, lp) = regs.reg(part)?;
            for m in 0..u32::from(lp) {
                if k < lanes as usize {
                    *from.get_mut(k)? = x + m;
                    k += 1;
                }
            }
        }
    }
    while k < lanes as usize {
        *from.get_mut(k)? = constant(k, slots);
        k += 1;
    }
    Some(from)
}

/// A grey or colour read into `d`, of the image the run binds as the interpreter finds it: the bound index, else the
/// position of the slot's name.
fn sample_op(c: &Code, inst: &Inst, regs: &Regs, d: u32, n: u8, env: &FnEnv, images: Option<&[Option<usize>]>) -> Option<FOp> {
    let [a, ..] = inst.ins;
    let (x, la) = regs.reg(a)?;
    let grey = inst.op == Op::SampleGray;
    if la != 2 || n != if grey { 1 } else { 4 } {
        return None;
    }
    let info = c.samples.get(inst.x as usize);
    let image = match images {
        Some(bound) => bound.get(inst.x as usize).copied().flatten(),
        None => info.and_then(|info| env.images.iter().position(|(name, _)| *name == info.slot)),
    };
    let image = image.filter(|i| *i < env.images.len()).map_or(NONE, |i| i as u32);
    let filter = info.and_then(|info| info.filter);
    Some(FOp::Sample { d, at: x, image, filter, grey })
}

impl Flat {
    #[cfg(test)]
    pub(super) fn ops(&self) -> usize {
        self.ops.len()
    }

    /// The function's value at `pos` in the environment the frame is bound to.
    pub(super) fn run(&mut self, env: &FnEnv, pos: [f64; 2]) -> Value {
        let single = self.single;
        let s = &mut self.slots;
        let put = |s: &mut [f64], d: usize, x: f64| {
            if let Some(o) = s.get_mut(d) {
                *o = if single { f64::from(x as f32) } else { x };
            }
        };
        let get = |s: &[f64], i: u32| s.get(i as usize).copied().unwrap_or(0.0);
        for op in &self.ops {
            match *op {
                FOp::Add { d, a, b } => {
                    let x = clean(get(s, a) + get(s, b));
                    put(s, d as usize, x);
                }
                FOp::Sub { d, a, b } => {
                    let x = clean(get(s, a) - get(s, b));
                    put(s, d as usize, x);
                }
                FOp::Mul { d, a, b } => {
                    let x = clean(get(s, a) * get(s, b));
                    put(s, d as usize, x);
                }
                FOp::DivLarge { d, a, b } => {
                    let x = clean(div_large(get(s, a), get(s, b)));
                    put(s, d as usize, x);
                }
                FOp::Min { d, a, b } => {
                    let x = clean(get(s, a).min(get(s, b)));
                    put(s, d as usize, x);
                }
                FOp::Max { d, a, b } => {
                    let x = clean(get(s, a).max(get(s, b)));
                    put(s, d as usize, x);
                }
                FOp::Bin { op, d, a, b, n } => {
                    for k in 0..n as usize {
                        let r = clean(bin_lane(op, a.lane(s, k), b.lane(s, k)));
                        put(s, d as usize + k, r);
                    }
                }
                FOp::Un { op, d, a, n } => {
                    for k in 0..n {
                        let r = clean(un_lane(op, get(s, a + u32::from(k))));
                        put(s, (d + u32::from(k)) as usize, r);
                    }
                }
                FOp::Lerp { d, a, b, t, n } => {
                    for k in 0..n as usize {
                        let (p, q) = (a.lane(s, k), b.lane(s, k));
                        let r = clean(p + (q - p) * t.lane(s, k));
                        put(s, d as usize + k, r);
                    }
                }
                FOp::Clamp { d, a, lo, hi, n } => {
                    for k in 0..n as usize {
                        let (l, h) = (lo.lane(s, k), hi.lane(s, k));
                        let r = clean(a.lane(s, k).max(l.min(h)).min(l.max(h)));
                        put(s, d as usize + k, r);
                    }
                }
                FOp::Smooth { d, e0, e1, x, n } => {
                    for k in 0..n as usize {
                        let (lo, hi, v) = (e0.lane(s, k), e1.lane(s, k), x.lane(s, k));
                        let t = if (hi - lo).abs() < 1e-12 { if v < lo { 0.0 } else { 1.0 } } else { ((v - lo) / (hi - lo)).clamp(0.0, 1.0) };
                        put(s, d as usize + k, t * t * (3.0 - 2.0 * t));
                    }
                }
                FOp::Gather { d, from, n } => {
                    for (k, i) in from.into_iter().enumerate().take(n as usize) {
                        let x = get(s, i);
                        put(s, d as usize + k, x);
                    }
                }
                FOp::Sample { d, at, image, filter, grey } => {
                    let (u, v) = (get(s, at) as f32, get(s, at + 1) as f32);
                    let px = match env.images.get(image as usize) {
                        None => [0.0; 4],
                        Some((_, t)) => sample_px(*t, u, v, filter),
                    };
                    if grey {
                        put(s, d as usize, f64::from(lum(px)));
                    } else {
                        for (k, x) in px.into_iter().enumerate() {
                            put(s, d as usize + k, f64::from(x));
                        }
                    }
                }
                FOp::Pos { d } => {
                    put(s, d as usize, pos[0]);
                    put(s, d as usize + 1, pos[1]);
                }
                FOp::Cmp { op, d, a, b } => {
                    let x = if holds(op, get(s, a), get(s, b)) { 1.0 } else { 0.0 };
                    put(s, d as usize, x);
                }
                FOp::Select { d, c, a, b, n } => {
                    let from = if get(s, c) != 0.0 { a } else { b };
                    for k in 0..u32::from(n) {
                        let x = get(s, from + k);
                        put(s, (d + k) as usize, x);
                    }
                }
            }
        }
        let mut v = [0.0; 4];
        for (k, o) in v.iter_mut().enumerate().take(self.out_lanes as usize) {
            *o = get(s, self.out + k as u32);
        }
        Value::Num(Num { lanes: self.out_lanes, int: false, v })
    }

    /// Whether pixels can go through each operation together: every slot there, and every slot an operation reads one
    /// that holds for the binding (no operation writes it) or that an earlier operation wrote, never one it writes itself.
    /// Each pixel's operations then read what they read in a run of its own.
    fn widens(&self) -> bool {
        let n = self.slots.len();
        let mut written = vec![false; n];
        for op in &self.ops {
            let (_, d, k) = op.slots();
            for i in d..d + k {
                match written.get_mut(i as usize) {
                    Some(w) => *w = true,
                    None => return false,
                }
            }
        }
        let mut done = vec![false; n];
        for op in &self.ops {
            let (reads, d, k) = op.slots();
            let ok = |i: &u32| (*i as usize) < n && !(d..d + k).contains(i) && (!get_flag(&written, *i) || get_flag(&done, *i));
            if !reads.iter().all(ok) {
                return false;
            }
            for i in d..d + k {
                if let Some(f) = done.get_mut(i as usize) {
                    *f = true;
                }
            }
        }
        n > 0 && (self.out..self.out + u32::from(self.out_lanes)).all(|i| (i as usize) < n)
    }

    /// [`Flat::run`] at each of `pos`, giving `each(k, value)` for the `k`-th in turn: [`WIDE`] pixels through each
    /// operation together where [`Flat::widens`], else one by one. Every pixel's operations are those of a run of its own,
    /// so the values are the same. Whether they went together.
    pub(super) fn run_many(&mut self, env: &FnEnv, pos: &[[f64; 2]], mut each: impl FnMut(usize, Value)) -> bool {
        if self.wide.is_none() {
            let wide = if self.widens() { self.slots.iter().flat_map(|&x| [x; WIDE]).collect() } else { Vec::new() };
            self.wide = Some(wide);
        }
        let (ops, single, out, lanes) = (&self.ops, self.single, self.out, self.out_lanes);
        let Some(s) = self.wide.as_mut().filter(|s| !s.is_empty()) else {
            for (k, &p) in pos.iter().enumerate() {
                each(k, self.run(env, p));
            }
            return false;
        };
        for (first, chunk) in (0..).step_by(WIDE).zip(pos.chunks(WIDE)) {
            for op in ops {
                if single {
                    wide_op::<true>(op, s, chunk, env);
                } else {
                    wide_op::<false>(op, s, chunk, env);
                }
            }
            for k in 0..chunk.len() {
                let mut v = [0.0; 4];
                for (l, o) in (0..).zip(v.iter_mut()).take(lanes.into()) {
                    *o = s.get((out + l) as usize * WIDE + k).copied().unwrap_or(0.0);
                }
                each(first + k, Value::Num(Num { lanes, int: false, v }));
            }
        }
        true
    }
}

/// Flag `i`, false past the end.
fn get_flag(f: &[bool], i: u32) -> bool {
    f.get(i as usize).copied().unwrap_or(false)
}

#[cfg(test)]
mod sample_tests {
    use super::{WIDE, sample_image_row, sample_px};
    use crate::func::sample_filtered;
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
