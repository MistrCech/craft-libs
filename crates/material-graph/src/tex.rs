// SPDX-License-Identifier: MIT OR Apache-2.0
//! Float images with wrapped (tileable) sampling: RGBA ([`Tex`]) or grey ([`Grey`], one value per pixel standing for
//! the opaque RGBA pixel `[v, v, v, 1]`).

/// An image of `w` x `h` pixels of type `P`, row by row.
#[derive(Clone, Debug)]
pub struct Image<P> {
    pub w: usize,
    pub h: usize,
    pub px: Vec<P>,
}

/// A float RGBA image.
pub type Tex = Image<[f32; 4]>;

/// A grey, opaque float image: pixel `v` is the RGBA pixel `[v, v, v, 1]`. Every operation on it applies to `v` the same
/// arithmetic the RGBA form applies to each colour channel, so expanding a grey result gives bit for bit what the RGBA
/// computation gives on the expanded inputs.
pub type Grey = Image<f32>;

/// A pixel of an [`Image`]: RGBA, or a grey value.
pub trait Pixel: Copy + Send + Sync + std::fmt::Debug + 'static {
    /// What a read past the end of an image gives: transparent black (a grey image reads 0).
    const NONE: Self;
    /// The same function on each pair of channels.
    fn zip(self, o: Self, f: impl Fn(f32, f32) -> f32) -> Self;
    /// The same function on each channel.
    fn each(self, f: impl Fn(f32) -> f32) -> Self;
    /// As an RGBA pixel.
    fn rgba(self) -> [f32; 4];
    /// How many channels it has.
    const CH: usize;
    /// Channel `c` (0 past the last).
    fn ch(self, c: usize) -> f32;
    /// A pixel of channels `f(0)`, `f(1)`, ..
    fn from_ch(f: impl Fn(usize) -> f32) -> Self;
}

impl Pixel for [f32; 4] {
    const NONE: Self = [0.0; 4];
    #[inline(always)]
    fn zip(self, o: Self, f: impl Fn(f32, f32) -> f32) -> Self {
        zip4(self, o, f)
    }
    #[inline(always)]
    fn each(self, f: impl Fn(f32) -> f32) -> Self {
        [f(self[0]), f(self[1]), f(self[2]), f(self[3])]
    }
    #[inline(always)]
    fn rgba(self) -> [f32; 4] {
        self
    }
    const CH: usize = 4;
    #[inline(always)]
    fn ch(self, c: usize) -> f32 {
        get(&self, c)
    }
    #[inline(always)]
    fn from_ch(f: impl Fn(usize) -> f32) -> Self {
        [f(0), f(1), f(2), f(3)]
    }
}

impl Pixel for f32 {
    const NONE: Self = 0.0;
    #[inline(always)]
    fn zip(self, o: Self, f: impl Fn(f32, f32) -> f32) -> Self {
        f(self, o)
    }
    #[inline(always)]
    fn each(self, f: impl Fn(f32) -> f32) -> Self {
        f(self)
    }
    #[inline(always)]
    fn rgba(self) -> [f32; 4] {
        [self, self, self, 1.0]
    }
    const CH: usize = 1;
    #[inline(always)]
    fn ch(self, c: usize) -> f32 {
        if c == 0 { self } else { 0.0 }
    }
    #[inline(always)]
    fn from_ch(f: impl Fn(usize) -> f32) -> Self {
        f(0)
    }
}

/// A grey value and its alpha: the RGBA pixel `[v, v, v, a]`, computed with each of the two channels as the RGBA form
/// computes a colour channel and its alpha.
impl Pixel for [f32; 2] {
    const NONE: Self = [0.0; 2];
    #[inline(always)]
    fn zip(self, o: Self, f: impl Fn(f32, f32) -> f32) -> Self {
        [f(self[0], o[0]), f(self[1], o[1])]
    }
    #[inline(always)]
    fn each(self, f: impl Fn(f32) -> f32) -> Self {
        [f(self[0]), f(self[1])]
    }
    #[inline(always)]
    fn rgba(self) -> [f32; 4] {
        [self[0], self[0], self[0], self[1]]
    }
    const CH: usize = 2;
    #[inline(always)]
    fn ch(self, c: usize) -> f32 {
        get(&self, c)
    }
    #[inline(always)]
    fn from_ch(f: impl Fn(usize) -> f32) -> Self {
        [f(0), f(1)]
    }
}

/// The bits of 1.0 and of +0.0: the alphas a grey image can have.
const ONE_BITS: u32 = 0x3f80_0000;
const ZERO_BITS: u32 = 0;

/// The alpha of `p` when it is grey bit for bit (the same three colour channels) with an alpha of exactly 1 or +0.
#[inline(always)]
pub fn grey_alpha(p: [f32; 4]) -> Option<f32> {
    let grey = p[0].to_bits() == p[1].to_bits() && p[1].to_bits() == p[2].to_bits();
    (grey && matches!(p[3].to_bits(), ONE_BITS | ZERO_BITS)).then_some(p[3])
}

/// Whether `a` is an alpha a grey image holds (exactly 1 or +0).
#[inline(always)]
pub fn grey_alpha_ok(a: f32) -> bool {
    matches!(a.to_bits(), ONE_BITS | ZERO_BITS)
}

impl Grey {
    /// As an RGBA image: each pixel `[v, v, v, alpha]`.
    pub fn expand(&self, alpha: f32) -> Tex {
        let mut px = vec![[0.0f32; 4]; self.px.len()];
        crate::par::for_each_run_mut(&mut px, 1 << 15, |first, run| {
            for (i, d) in run.iter_mut().enumerate() {
                let v = get(&self.px, first + i);
                *d = [v, v, v, alpha];
            }
        });
        Tex { w: self.w, h: self.h, px }
    }

    /// `t` as a grey image and its alpha, when every pixel of it is grey with the same alpha of exactly 1 or +0 bit
    /// for bit ([`grey_alpha`]).
    pub fn of(t: &Tex) -> Option<(Grey, f32)> {
        // (the first pixel tells most colour images apart at once)
        let alpha = match t.px.first() {
            Some(p) => grey_alpha(*p)?,
            None => 1.0,
        };
        let mut px = vec![0.0f32; t.px.len()];
        let colour = std::sync::atomic::AtomicBool::new(false);
        crate::par::for_each_run_mut(&mut px, 1 << 15, |first, run| {
            for (i, d) in run.iter_mut().enumerate() {
                let p = t.px_at(first + i);
                if grey_alpha(p).is_none_or(|a| a.to_bits() != alpha.to_bits()) {
                    colour.store(true, std::sync::atomic::Ordering::Relaxed);
                    return;
                }
                *d = p[0];
            }
        });
        (!colour.load(std::sync::atomic::Ordering::Relaxed)).then_some((Grey { w: t.w, h: t.h, px }, alpha))
    }
}

/// floor() without a libm call: the baseline x86-64 target has no SSE4.1 rounding instruction, so `f32::floor` is a
/// function call there. Exact for |x| < 2^31 (callers use texture coordinates).
#[inline(always)]
pub fn ffloor(x: f32) -> f32 {
    let i = x as i32 as f32;
    if i > x { i - 1.0 } else { i }
}

/// `f64::floor` without a libm call (see [`ffloor`]), the same for every input: below 2^62 in size by truncation,
/// anything else (larger, infinite, NaN) through `floor` itself.
#[inline(always)]
pub fn floor64(x: f64) -> f64 {
    if x == 0.0 {
        // keeps the sign of a zero, as floor() does
        x
    } else if x.abs() < 4.611_686_018_427_388e18 {
        let i = x as i64 as f64;
        if i > x { i - 1.0 } else { i }
    } else {
        x.floor()
    }
}

/// `f64::trunc` without a libm call (see [`floor64`]), the same for every input (a zero result may lose its sign, which
/// the callers' comparisons don't see): below 2^62 in size by conversion, anything else through `trunc` itself.
#[inline(always)]
pub fn trunc64(x: f64) -> f64 {
    if x.abs() < 4.611_686_018_427_388e18 { x as i64 as f64 } else { x.trunc() }
}

pub fn lum(p: [f32; 4]) -> f32 {
    0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]
}

fn san(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

/// Item `i` of `s`, the default (zero) past its end: an index that can't panic.
#[inline(always)]
pub fn get<T: Copy + Default>(s: &[T], i: usize) -> T {
    s.get(i).copied().unwrap_or_default()
}

/// `[f(a[0], b[0]), .. f(a[3], b[3])]`: a per-channel operation on two pixels, without indexing by a variable.
#[inline(always)]
pub fn zip4<A: Copy, B: Copy, R>(a: [A; 4], b: [B; 4], f: impl Fn(A, B) -> R) -> [R; 4] {
    [f(a[0], b[0]), f(a[1], b[1]), f(a[2], b[2]), f(a[3], b[3])]
}

impl<P: Pixel> Image<P> {
    pub fn solid(w: usize, h: usize, c: P) -> Image<P> {
        Image { w, h, px: vec![c; w * h] }
    }

    /// Build a texture from a per-pixel function of (u, v) in [0,1). Runs multi-threaded.
    pub fn from_fn<F: Fn(f32, f32) -> P + Sync>(w: usize, h: usize, f: F) -> Image<P> {
        Image::from_fn_with(w, h, || (), |_, u, v| f(u, v))
    }

    /// As [`Tex::from_fn`], with working state: `init` makes it for each band of rows (one per thread), `f` gets it for
    /// each pixel.
    /// What a pixel gets must not depend on the pixels computed with the same state before it.
    pub fn from_fn_with<S, I: Fn() -> S + Sync, F: Fn(&mut S, f32, f32) -> P + Sync>(w: usize, h: usize, init: I, f: F) -> Image<P> {
        Image::from_pixels(w, h, init, |state, _, u, v| f(state, u, v).each(san))
    }

    /// As [`Image::from_fn_with`], `f` filling a row at a time: given the state, the row's v, every column's u and the row,
    /// it puts in each pixel what [`Image::from_fn_with`]'s `f` gives there. The same pieces, states and values.
    pub fn from_rows_with<S, I: Fn() -> S + Sync, F: Fn(&mut S, f32, &[f32], &mut [P]) + Sync>(w: usize, h: usize, init: I, f: F) -> Image<P> {
        Image::from_rows(w, h, init, |state, _, v, us, row| f(state, v, us, row))
    }

    /// The work of [`Image::from_rows_with`]: `f` with the state and the index of the row's first pixel too (counted
    /// row by row), so that it can fill a row as [`Image::from_fn_at`]'s `f` would.
    fn from_rows<S, I: Fn() -> S + Sync, F: Fn(&mut S, usize, f32, &[f32], &mut [P]) + Sync>(w: usize, h: usize, init: I, f: F) -> Image<P> {
        let w = w.max(1);
        let h = h.max(1);
        let mut px = vec![P::NONE; w * h];
        // the pieces, states, cancel checks and centres of `from_pixels`
        let rows_per = h.div_ceil(crate::par::helpers() + 1);
        let cancel = &crate::context::current_cancel();
        let us: Vec<f32> = (0..w).map(|x| (x as f32 + 0.5) / w as f32).collect();
        crate::par::for_each_run_mut(&mut px, rows_per * w, |first, chunk| {
            let mut state = init();
            for (r, row) in chunk.chunks_mut(w).enumerate() {
                if crate::context::is_set(cancel) {
                    return;
                }
                let v = ((first / w + r) as f32 + 0.5) / h as f32;
                f(&mut state, first + r * w, v, &us, row);
                for p in row.iter_mut() {
                    *p = p.each(san);
                }
            }
        });
        Image { w, h, px }
    }

    /// As [`Image::from_fn`], with each pixel's index (counted row by row) too.
    pub(crate) fn from_fn_at<F: Fn(usize, f32, f32) -> P + Sync>(w: usize, h: usize, f: F) -> Image<P> {
        Image::from_pixels(w, h, || (), |_, i, u, v| f(i, u, v).each(san))
    }

    /// As [`Image::from_fn_at`], keeping what `f` gives as it is: values to read back as they came, not an image.
    pub(crate) fn from_fn_at_raw<F: Fn(usize, f32, f32) -> P + Sync>(w: usize, h: usize, f: F) -> Image<P> {
        Image::from_pixels(w, h, || (), |_, i, u, v| f(i, u, v))
    }

    /// The work of [`Image::from_fn_with`]: `f` with the state, index and centre of every pixel, its result kept as it is.
    fn from_pixels<S, I: Fn() -> S + Sync, F: Fn(&mut S, usize, f32, f32) -> P + Sync>(w: usize, h: usize, init: I, f: F) -> Image<P> {
        let w = w.max(1);
        let h = h.max(1);
        let mut px = vec![P::NONE; w * h];
        // one band of whole rows per thread: a state can be costly to make (a function's position-independent part
        // runs once per state), and a cancel check per row
        let rows_per = h.div_ceil(crate::par::helpers() + 1);
        let cancel = &crate::context::current_cancel();
        // each column's u once (the same division for every row)
        let us: Vec<f32> = (0..w).map(|x| (x as f32 + 0.5) / w as f32).collect();
        crate::par::for_each_run_mut(&mut px, rows_per * w, |first, chunk| {
            let mut state = init();
            // (runs are whole rows: each starts at a row's first pixel)
            for (r, row) in chunk.chunks_mut(w).enumerate() {
                if crate::context::is_set(cancel) {
                    return;
                }
                let v = ((first / w + r) as f32 + 0.5) / h as f32;
                let start = first + r * w;
                for ((x, p), &u) in row.iter_mut().enumerate().zip(&us) {
                    *p = f(&mut state, start + x, u, v);
                }
            }
        });
        Image { w, h, px }
    }

    /// Pixel `i` (counted row by row), [`Pixel::NONE`] past the end.
    #[inline]
    pub fn px_at(&self, i: usize) -> P {
        self.px.get(i).copied().unwrap_or(P::NONE)
    }

    /// Sets pixel `i` (counted row by row); past the end, nothing.
    #[inline]
    pub fn set_px(&mut self, i: usize, v: P) {
        if let Some(p) = self.px.get_mut(i) {
            *p = v;
        }
    }

    pub fn at(&self, x: i64, y: i64) -> P {
        Texels::at(self, x, y)
    }

    /// Bilinear, wrapped sampling in uv space.
    #[inline]
    pub fn sample(&self, u: f32, v: f32) -> P {
        Texels::sample(self, u, v)
    }

    pub fn map<F: Fn(P) -> P + Sync>(&self, f: F) -> Image<P> {
        let mut out = self.clone();
        par_rows(&mut out.px, self.w.max(1), |_, chunk| {
            for p in chunk.iter_mut() {
                *p = f(*p);
            }
        });
        out
    }
}

impl Tex {
    pub fn gray_fn<F: Fn(f32, f32) -> f32 + Sync>(w: usize, h: usize, f: F) -> Tex {
        Tex::from_fn(w, h, |u, v| {
            let g = f(u, v);
            [g, g, g, 1.0]
        })
    }

    /// Catmull-Rom (bicubic) wrapped sampling in uv space: sharper than bilinear for rotations, scaling and warps. The
    /// result stays inside the range of the four nearest texels, so it never overshoots.
    pub fn sample_cubic(&self, u: f32, v: f32) -> [f32; 4] {
        let u = if u.is_finite() { u } else { 0.0 };
        let v = if v.is_finite() { v } else { 0.0 };
        let x = u * self.w as f32 - 0.5;
        let y = v * self.h as f32 - 0.5;
        let (x0, y0) = (ffloor(x), ffloor(y));
        let (fx, fy) = (x - x0, y - y0);
        let (xi, yi) = (x0 as i64, y0 as i64);
        let wts = |t: f32| {
            [
                0.5 * (-t * t * t + 2.0 * t * t - t),
                0.5 * (3.0 * t * t * t - 5.0 * t * t + 2.0),
                0.5 * (-3.0 * t * t * t + 4.0 * t * t + t),
                0.5 * (t * t * t - t * t),
            ]
        };
        let (wx, wy) = (wts(fx), wts(fy));
        let mut o = [0.0f32; 4];
        let inside = xi >= 1 && yi >= 1 && xi + 2 < self.w as i64 && yi + 2 < self.h as i64;
        for (j, wyj) in wy.iter().enumerate() {
            for (i, wxi) in wx.iter().enumerate() {
                let p = if inside {
                    self.px_at((yi as usize + j - 1) * self.w + xi as usize + i - 1)
                } else {
                    self.at(xi + i as i64 - 1, yi + j as i64 - 1)
                };
                let w = wxi * wyj;
                for (o, p) in o.iter_mut().zip(p) {
                    *o += p * w;
                }
            }
        }
        let n = [self.at(xi, yi), self.at(xi + 1, yi), self.at(xi, yi + 1), self.at(xi + 1, yi + 1)];
        for (c, o) in o.iter_mut().enumerate() {
            let lo = n.iter().map(|p| get(p, c)).fold(f32::MAX, f32::min);
            let hi = n.iter().map(|p| get(p, c)).fold(f32::MIN, f32::max);
            *o = o.clamp(lo, hi);
        }
        o
    }

    pub fn gray_at(&self, x: i64, y: i64) -> f32 {
        lum(self.at(x, y))
    }
}

/// Run `f(first_index, chunk)` on consecutive pieces of `px` in parallel. Pieces are 16 whole rows of width `w`, and a
/// cancelled evaluation stops between pieces, so it gives the CPU back quickly.
pub fn par_rows<T: Send, F: Fn(usize, &mut [T]) + Sync>(px: &mut [T], w: usize, f: F) {
    let cancel = &crate::context::current_cancel();
    crate::par::for_each_run_mut(px, w.max(1) * 16, |first, piece| {
        if !crate::context::is_set(cancel) {
            f(first, piece);
        }
    });
}

/// Parallel map over 0..n, preserving order.
pub fn par_map<T: Send + Default + Clone, F: Fn(usize) -> T + Sync>(n: usize, f: F) -> Vec<T> {
    let mut out = vec![T::default(); n];
    if n == 0 {
        return out;
    }
    let cancel = &crate::context::current_cancel();
    // runs of at most 4096 items, so a cancelled evaluation stops soon
    let run = n.div_ceil((crate::par::helpers() + 1) * 4).clamp(1, 4096);
    crate::par::for_each_run_mut(&mut out, run, |first, chunk| {
        if crate::context::is_set(cancel) {
            return;
        }
        for (i, slot) in chunk.iter_mut().enumerate() {
            *slot = f(first + i);
        }
    });
    out
}

#[cfg(test)]
mod fast_path_tests {
    use super::*;

    /// The step of a compiled 16-bit node, found directly, is the one the general path finds, for a spread of values
    /// across every exponent and around every step (the `--ignored` test below checks every f32).
    #[test]
    fn a_compiled_16_bit_step_is_the_formats_own() {
        let check = |v: f32| {
            for read_rounding in [false, true] {
                let st = Steps { read_rounding, fmt: crate::measured::COMPILED_16_BIT, div: crate::measured::STEPS_16 as f32 };
                assert_eq!(st.step(v), st.step_through_format(v), "{v:e} ({:#x}), read rounding {read_rounding}", v.to_bits());
            }
        };
        (0..=u32::MAX).step_by(4099).map(f32::from_bits).for_each(check);
        for q in 0..=65536u32 {
            let v = q as f32 / 65535.0;
            [v, f32::from_bits(v.to_bits().wrapping_sub(1)), f32::from_bits(v.to_bits() + 1), v - 0.5 / 65535.0, v + 0.5 / 65535.0]
                .into_iter()
                .for_each(check);
        }
    }

    #[test]
    #[ignore = "every f32: about a minute"]
    fn a_compiled_16_bit_step_is_the_formats_own_for_every_f32() {
        use rayon::prelude::*;
        for read_rounding in [false, true] {
            let st = Steps { read_rounding, fmt: crate::measured::COMPILED_16_BIT, div: crate::measured::STEPS_16 as f32 };
            let bad = (0..=u32::MAX).into_par_iter().filter(|b| st.step(f32::from_bits(*b)) != st.step_through_format(f32::from_bits(*b))).count();
            assert_eq!(bad, 0, "read rounding {read_rounding}");
        }
    }

    /// Values around every kind of edge: zeros of both signs, halves, integers, the cast's limits, specials, and a sweep.
    fn edges() -> Vec<f64> {
        let mut v = vec![
            0.0,
            -0.0,
            0.5,
            -0.5,
            1.0,
            -1.0,
            1e-300,
            -1e-300,
            f64::MIN_POSITIVE,
            f64::EPSILON,
            4.5e15,
            -4.5e15,
            4.611_686_018_427_388e18,
            -9.3e18,
            1e300,
            -1e300,
        ];
        v.extend([f64::INFINITY, f64::NEG_INFINITY, f64::NAN, f64::MAX, f64::MIN]);
        for k in -70i32..70 {
            let p = crate::math::powi(2f64, k);
            v.extend([p, -p, p + 0.5, -p - 0.5, p.next_up(), p.next_down(), -p.next_up(), -p.next_down()]);
        }
        let mut x = 0x1234_5678_9abc_def0u64;
        for _ in 0..200_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            v.push(f64::from_bits(x));
            v.push((x >> 11) as f64 / (1u64 << 40) as f64 - 4096.0);
        }
        v
    }

    #[test]
    fn floor64_is_floor_bit_for_bit() {
        for x in edges() {
            assert_eq!(floor64(x).to_bits(), x.floor().to_bits(), "{x:e}");
        }
    }

    #[test]
    fn trunc64_is_trunc() {
        let p52 = 4_503_599_627_370_496.0f64;
        let mut cases = vec![
            0.0,
            -0.0,
            0.5,
            -0.5,
            1.5,
            -1.5,
            2.5,
            -2.5,
            0.499_999_999_999_999_94,
            -0.499_999_999_999_999_94,
            0.3,
            -0.3,
            p52 - 0.5,
            -(p52 - 0.5),
            p52,
            -p52,
            p52 + 1.0,
            9_007_199_254_740_992.0,
            -9_007_199_254_740_992.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            1e300,
            -1e300,
            4.611_686_018_427_388e18,
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            f64::MAX,
            f64::MIN,
        ];
        for k in 0..2000 {
            let h = k as f64 * 0.5;
            cases.extend([h, -h, h + f64::EPSILON * h, h - f64::EPSILON * h, f64::from_bits(h.to_bits() + 1)]);
        }
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let check = |x: f64| {
            let (a, b) = (trunc64(x), x.trunc());
            assert!(a.to_bits() == b.to_bits() || (a == 0.0 && b == 0.0) || (a.is_nan() && b.is_nan()), "trunc {x:e}");
        };
        cases.into_iter().for_each(check);
        for i in 0..10_000_000u64 {
            let r = next();
            let x = match i % 4 {
                // any bit pattern: every magnitude, NaNs and infinities among them
                0 => f64::from_bits(r),
                // within the 16-bit range, in halves and around them
                1 => ((r >> 11) as f64 / (1u64 << 53) as f64) * 131_072.0 - 65_536.0,
                // halves of whole numbers up to 2^53, and one step either side
                2 => {
                    let h = ((r >> 11) % (1u64 << 53)) as f64 * 0.5;
                    let h = if r & 1 == 0 { h } else { -h };
                    match (r >> 1) % 3 {
                        0 => h,
                        1 => f64::from_bits(h.to_bits().wrapping_add(1)),
                        _ => f64::from_bits(h.to_bits().wrapping_sub(1)),
                    }
                }
                _ => ((r >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * crate::math::powi(10f64, (r % 40) as i32 - 20),
            };
            check(x);
        }
    }

    #[test]
    fn tex_at_wraps_as_rem_euclid() {
        let t = Tex::from_fn(5, 3, |u, v| [u, v, u * v, 1.0]);
        for y in -7..8i64 {
            for x in -11..12i64 {
                assert_eq!(t.at(x, y), t.px[y.rem_euclid(3) as usize * 5 + x.rem_euclid(5) as usize], "{x} {y}");
            }
        }
    }

    /// A grey image made a row at a time is the one made a pixel at a time: each value made finite, then held in the
    /// format's steps when every value is one, else as floats; values past every range and not finite among them (which
    /// held as they are would be no step, or another one).
    #[test]
    fn a_grey_image_by_rows_is_the_image_by_pixels() {
        use crate::measured::{COMPILED_8_BIT, COMPILED_16_BIT, FORMAT_8_BIT, FORMAT_16_BIT, STEPS_8, STEPS_16};
        let odd = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e30, -3.0, -0.0, 0.3, 1.0, 0.5 / 65535.0];
        let value = |i: usize, u: f32, v: f32, odd_ones: bool| if odd_ones && i % 7 == 3 { odd[(i / 7) % odd.len()] } else { u * v };
        let mut steps = vec![None];
        for fmt in [COMPILED_16_BIT, COMPILED_8_BIT, FORMAT_16_BIT, FORMAT_8_BIT] {
            let div = if matches!(fmt, COMPILED_8_BIT | FORMAT_8_BIT) { STEPS_8 as f32 } else { STEPS_16 as f32 };
            steps.extend([false, true].map(|read_rounding| Some(Steps { read_rounding, fmt, div })));
        }
        let (mut stepped, mut floats) = (0, 0);
        for (w, h) in [(13, 9), (1, 1), (0, 4), (300, 2)] {
            for odd_ones in [false, true] {
                // by pixels: their centres as `Image::from_fn_at` gives them
                let px = Image::<f32>::from_fn_at(w, h, |i, u, v| value(i, u, v, odd_ones));
                for st in &steps {
                    let by_rows = grey_from_rows_at(
                        w,
                        h,
                        |start, v, us, row| row.iter_mut().zip(us).enumerate().for_each(|(x, (o, &u))| *o = value(start + x, u, v, odd_ones)),
                        st.as_ref(),
                    );
                    let held = st.and_then(|st| px.px.iter().map(|&v| st.step(v)).collect::<Option<Vec<u16>>>());
                    match (by_rows, held) {
                        (GreyOut::Q(q), Some(k)) => {
                            assert!((q.w, q.h, q.alpha.to_bits()) == (px.w, px.h, 1.0f32.to_bits()) && q.px == k, "{w}x{h} {st:?}");
                            stepped += 1;
                        }
                        (GreyOut::F(g, a), None) => {
                            let same = g.px.iter().zip(&px.px).all(|(a, b)| a.to_bits() == b.to_bits());
                            assert!((g.w, g.h, a.to_bits()) == (px.w, px.h, 1.0f32.to_bits()) && same, "{w}x{h} {st:?}");
                            floats += 1;
                        }
                        (GreyOut::Q(_), None) => panic!("{w}x{h} {st:?}: held in steps, though a value is none"),
                        (GreyOut::F(..), Some(_)) => panic!("{w}x{h} {st:?}: floats, though every value is a step"),
                    }
                }
            }
        }
        // (floats without steps, and where a plain 8- or 16-bit format keeps a -0 as it is, which is no step: two sizes
        // have one, read unrounded)
        assert!(stepped == 60 && floats == 12, "{stepped} stepped, {floats} floats");
    }
}

/// Images read pixel by pixel: [`Image`]s, and grey images held in steps ([`Grey16`]) read as their values. The reads
/// here are the same arithmetic for every kind.
pub trait Texels: Sync {
    type P: Pixel;
    fn width(&self) -> usize;
    fn height(&self) -> usize;
    /// Pixel `i` (counted row by row), [`Pixel::NONE`] past the end.
    fn texel(&self, i: usize) -> Self::P;

    /// Pixel (x, y), wrapped.
    fn at(&self, x: i64, y: i64) -> Self::P {
        // a branch instead of a division when the pixel is inside, as most are
        let wrap = |i: i64, n: usize| if i >= 0 && (i as usize) < n { i as usize } else { i.rem_euclid((n as i64).max(1)) as usize };
        self.texel(wrap(y, self.height()) * self.width() + wrap(x, self.width()))
    }

    /// Bilinear, wrapped sampling in uv space.
    #[inline]
    fn sample(&self, u: f32, v: f32) -> Self::P {
        let u = if u.is_finite() { u } else { 0.0 };
        let v = if v.is_finite() { v } else { 0.0 };
        let x = u * self.width() as f32 - 0.5;
        let y = v * self.height() as f32 - 0.5;
        let x0 = ffloor(x);
        let y0 = ffloor(y);
        let fx = x - x0;
        let fy = y - y0;
        let (w, h) = (self.width() as i64, self.height() as i64);
        // wrap the two columns and the two rows once (a branch instead of a division in the common case)
        let wrap = |i: i64, n: i64| if i >= 0 && i < n { i } else { i.rem_euclid(n.max(1)) };
        let (xa, ya) = (wrap(x0 as i64, w), wrap(y0 as i64, h));
        let xb = if xa + 1 == w { 0 } else { xa + 1 };
        let yb = if ya + 1 == h { 0 } else { ya + 1 };
        let (r0, r1) = ((ya * w) as usize, (yb * w) as usize);
        let a = self.texel(r0 + xa as usize);
        let b = self.texel(r0 + xb as usize);
        let c = self.texel(r1 + xa as usize);
        let d = self.texel(r1 + xb as usize);
        let top = a.zip(b, |a, b| a + (b - a) * fx);
        let bot = c.zip(d, |c, d| c + (d - c) * fx);
        top.zip(bot, |top, bot| top + (bot - top) * fy)
    }
}

impl<P: Pixel> Texels for Image<P> {
    type P = P;
    #[inline(always)]
    fn width(&self) -> usize {
        self.w
    }
    #[inline(always)]
    fn height(&self) -> usize {
        self.h
    }
    #[inline(always)]
    fn texel(&self, i: usize) -> P {
        self.px_at(i)
    }
}

impl Texels for Grey16 {
    type P = f32;
    #[inline(always)]
    fn width(&self) -> usize {
        self.w
    }
    #[inline(always)]
    fn height(&self) -> usize {
        self.h
    }
    #[inline(always)]
    fn texel(&self, i: usize) -> f32 {
        match self.px.get(i) {
            Some(k) => f32::from(*k) / self.div,
            None => 0.0,
        }
    }
}

/// A grey image held in whole steps: pixel `k` is the grey value `k as f32 / div` (an image quantised to 8 or 16 bits
/// holds nothing else, so it is kept in a eighth of the memory of RGBA floats), its alpha `alpha` (1 or +0).
#[derive(Clone, Debug)]
pub struct Grey16 {
    pub w: usize,
    pub h: usize,
    pub px: Vec<u16>,
    pub div: f32,
    pub alpha: f32,
}

impl Grey16 {
    /// `g` in steps of `1 / div`, when every value of it is exactly `k as f32 / div` for a whole `k` (bit for bit).
    pub(crate) fn of(g: &Grey, alpha: f32, div: f32) -> Option<Grey16> {
        let mut px = vec![0u16; g.px.len()];
        let inexact = std::sync::atomic::AtomicBool::new(false);
        crate::par::for_each_run_mut(&mut px, 1 << 15, |first, run| {
            for (i, d) in run.iter_mut().enumerate() {
                let v = get(&g.px, first + i);
                let k = (v * div).round();
                let q = if (0.0..=65535.0).contains(&k) { k as u16 } else { 0 };
                if !(0.0..=65535.0).contains(&k) || (f32::from(q) / div).to_bits() != v.to_bits() {
                    inexact.store(true, std::sync::atomic::Ordering::Relaxed);
                    return;
                }
                *d = q;
            }
        });
        (!inexact.load(std::sync::atomic::Ordering::Relaxed)).then_some(Grey16 { w: g.w, h: g.h, px, div, alpha })
    }

    /// The grey values.
    pub(crate) fn widen(&self) -> Grey {
        let mut px = vec![0.0f32; self.px.len()];
        let div = self.div;
        crate::par::for_each_run_mut(&mut px, 1 << 15, |first, run| {
            for (i, d) in run.iter_mut().enumerate() {
                *d = f32::from(get(&self.px, first + i)) / div;
            }
        });
        Grey { w: self.w, h: self.h, px }
    }

    /// As an RGBA image: each pixel `[v, v, v, alpha]`.
    pub(crate) fn expand(&self) -> Tex {
        let mut px = vec![[0.0f32; 4]; self.px.len()];
        let (div, alpha) = (self.div, self.alpha);
        crate::par::for_each_run_mut(&mut px, 1 << 15, |first, run| {
            for (i, d) in run.iter_mut().enumerate() {
                let v = f32::from(get(&self.px, first + i)) / div;
                *d = [v, v, v, alpha];
            }
        });
        Tex { w: self.w, h: self.h, px }
    }
}

/// A node result as the runtime holds it: RGBA, or grey (a quarter of the memory) when every pixel is grey with one
/// alpha of 1 or +0, in whole 8- or 16-bit steps (an eighth) when its format quantises it.
#[derive(Clone, Debug)]
pub(crate) enum Val {
    Rgba(std::sync::Arc<Tex>),
    /// grey values and their alpha
    Grey(std::sync::Arc<Grey>, f32),
    Grey16(std::sync::Arc<Grey16>),
}

impl Val {
    /// `t`, held grey when it is grey bit for bit.
    pub(crate) fn of(t: Tex) -> Val {
        match Grey::of(&t) {
            Some((g, a)) => Val::Grey(std::sync::Arc::new(g), a),
            None => Val::Rgba(std::sync::Arc::new(t)),
        }
    }

    /// As an RGBA image (a grey one expanded: a new image).
    pub(crate) fn tex(&self) -> std::sync::Arc<Tex> {
        match self {
            Val::Rgba(t) => t.clone(),
            Val::Grey(g, a) => std::sync::Arc::new(g.expand(*a)),
            Val::Grey16(g) => std::sync::Arc::new(g.expand()),
        }
    }

    /// Held in steps of `1 / div` when it is grey and exactly that; else as it is.
    pub(crate) fn quantised(self, div: f32) -> Val {
        match &self {
            Val::Grey(g, a) => match Grey16::of(g, *a, div) {
                Some(q) => Val::Grey16(std::sync::Arc::new(q)),
                None => self,
            },
            _ => self,
        }
    }

    /// As an RGBA image, without a copy when nothing else holds it.
    pub(crate) fn into_tex(self) -> Tex {
        match self {
            Val::Rgba(t) => std::sync::Arc::try_unwrap(t).unwrap_or_else(|rc| (*rc).clone()),
            Val::Grey(g, a) => g.expand(a),
            Val::Grey16(g) => g.expand(),
        }
    }

    pub(crate) fn dims(&self) -> (usize, usize) {
        match self {
            Val::Rgba(t) => (t.w, t.h),
            Val::Grey(g, _) => (g.w, g.h),
            Val::Grey16(g) => (g.w, g.h),
        }
    }

    /// Bytes of pixels held.
    pub(crate) fn bytes(&self) -> usize {
        match self {
            Val::Rgba(t) => t.px.len() * 16,
            Val::Grey(g, _) => g.px.len() * 4,
            Val::Grey16(g) => g.px.len() * 2,
        }
    }

    /// As an image a function reads.
    pub(crate) fn img_ref(&self) -> ImgRef<'_> {
        match self {
            Val::Rgba(t) => ImgRef::Rgba(t),
            Val::Grey(g, a) => ImgRef::Grey(GreyIn::F(g, *a)),
            Val::Grey16(g) => ImgRef::Grey(GreyIn::Q(g)),
        }
    }

    /// The grey values and alpha, however they are held; `None` for RGBA.
    pub(crate) fn grey_in(&self) -> Option<GreyIn<'_>> {
        match self {
            Val::Grey(g, a) => Some(GreyIn::F(g, *a)),
            Val::Grey16(g) => Some(GreyIn::Q(g)),
            Val::Rgba(_) => None,
        }
    }
}

/// An image a function reads: RGBA, or grey (read as `[v, v, v, alpha]`, the same values the expanded image gives).
#[derive(Clone, Copy, Debug)]
pub enum ImgRef<'a> {
    Rgba(&'a Tex),
    Grey(GreyIn<'a>),
}

impl<'a> From<&'a Tex> for ImgRef<'a> {
    fn from(t: &'a Tex) -> ImgRef<'a> {
        ImgRef::Rgba(t)
    }
}

impl ImgRef<'_> {
    pub fn w(&self) -> usize {
        match self {
            ImgRef::Rgba(t) => t.w,
            ImgRef::Grey(t) => t.width(),
        }
    }

    pub fn h(&self) -> usize {
        match self {
            ImgRef::Rgba(t) => t.h,
            ImgRef::Grey(t) => t.height(),
        }
    }

    /// Pixel (x, y), wrapped: [`Image::at`].
    pub fn at(&self, x: i64, y: i64) -> [f32; 4] {
        match self {
            ImgRef::Rgba(t) => t.at(x, y),
            ImgRef::Grey(t) => t.with_alpha(Texels::at(t, x, y)),
        }
    }

    /// Bilinear, wrapped: [`Image::sample`].
    pub fn sample(&self, u: f32, v: f32) -> [f32; 4] {
        match self {
            ImgRef::Rgba(t) => t.sample(u, v),
            ImgRef::Grey(t) => t.with_alpha(Texels::sample(t, u, v)),
        }
    }

    /// Every pixel in order, as RGBA.
    pub fn for_each_px(&self, mut f: impl FnMut([f32; 4])) {
        match self {
            ImgRef::Rgba(t) => t.px.iter().for_each(|p| f(*p)),
            ImgRef::Grey(t) => (0..t.len()).for_each(|i| f(t.with_alpha(t.texel(i)))),
        }
    }

    pub fn len(&self) -> usize {
        match self {
            ImgRef::Rgba(t) => t.px.len(),
            ImgRef::Grey(t) => t.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A grey image as held: floats (with their alpha), or steps.
#[derive(Clone, Copy, Debug)]
pub enum GreyIn<'a> {
    F(&'a Grey, f32),
    Q(&'a Grey16),
}

impl GreyIn<'_> {
    pub fn len(&self) -> usize {
        match self {
            GreyIn::F(g, _) => g.px.len(),
            GreyIn::Q(g) => g.px.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Its alpha: 1 or +0.
    pub fn alpha(&self) -> f32 {
        match self {
            GreyIn::F(_, a) => *a,
            GreyIn::Q(g) => g.alpha,
        }
    }

    /// Grey value `v` as an RGBA pixel of this image.
    #[inline(always)]
    pub fn with_alpha(&self, v: f32) -> [f32; 4] {
        [v, v, v, self.alpha()]
    }

    /// Pixels `start..start + out.len()` (counted row by row) into `out`, as [`Texels::texel`] gives them.
    #[inline]
    pub fn texels_into(&self, start: usize, out: &mut [f32]) {
        let end = start + out.len();
        match self {
            GreyIn::F(g, _) => match g.px.get(start..end) {
                Some(s) => out.copy_from_slice(s),
                None => out.iter_mut().zip(start..).for_each(|(o, i)| *o = g.px_at(i)),
            },
            GreyIn::Q(g) => match g.px.get(start..end) {
                Some(s) => out.iter_mut().zip(s).for_each(|(o, &k)| *o = f32::from(k) / g.div),
                None => out.iter_mut().zip(start..).for_each(|(o, i)| *o = g.texel(i)),
            },
        }
    }

    /// As floats (a new image when held in steps).
    pub fn floats(&self) -> std::borrow::Cow<'_, Grey> {
        match self {
            GreyIn::F(g, _) => std::borrow::Cow::Borrowed(*g),
            GreyIn::Q(g) => std::borrow::Cow::Owned(g.widen()),
        }
    }
}

impl Texels for GreyIn<'_> {
    type P = f32;
    #[inline(always)]
    fn width(&self) -> usize {
        match self {
            GreyIn::F(g, _) => g.w,
            GreyIn::Q(g) => g.w,
        }
    }
    #[inline(always)]
    fn height(&self) -> usize {
        match self {
            GreyIn::F(g, _) => g.h,
            GreyIn::Q(g) => g.h,
        }
    }
    #[inline(always)]
    fn texel(&self, i: usize) -> f32 {
        match self {
            GreyIn::F(g, _) => g.px_at(i),
            GreyIn::Q(g) => g.texel(i),
        }
    }
}

/// How a node holds its values when its format is whole 8- or 16-bit steps: each value read-rounded (warps), through
/// the format, and kept as the step `k` of `k as f32 / div` it is exactly.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Steps {
    pub read_rounding: bool,
    pub fmt: u32,
    pub div: f32,
}

impl Steps {
    /// The step of value `v` as the node holds it; `None` when that value is no whole step.
    #[inline]
    pub(crate) fn step(&self, v: f32) -> Option<u16> {
        // a compiled 16-bit node's format gives its step itself (always a whole one): no second rounding to find it
        if self.fmt == crate::measured::COMPILED_16_BIT {
            return Some(if self.read_rounding { crate::ops::read_rounded_16bit_step(v) } else { crate::ops::compiled_16bit_step(v) });
        }
        self.step_through_format(v)
    }

    /// [`Steps::step`] of each of `vs` into `out`; `false` when one is no whole step (`out` then partly set).
    #[inline]
    pub(crate) fn steps_into(&self, vs: &[f32], out: &mut [u16]) -> bool {
        if self.fmt == crate::measured::COMPILED_16_BIT {
            if self.read_rounding {
                out.iter_mut().zip(vs).for_each(|(o, &v)| *o = crate::ops::read_rounded_16bit_step(v));
            } else {
                out.iter_mut().zip(vs).for_each(|(o, &v)| *o = crate::ops::compiled_16bit_step(v));
            }
            return true;
        }
        for (o, &v) in out.iter_mut().zip(vs) {
            match self.step_through_format(v) {
                Some(q) => *o = q,
                None => return false,
            }
        }
        true
    }

    /// [`Steps::step`] for any format: the value through it, and the step it lands on exactly, if any.
    #[inline]
    fn step_through_format(&self, v: f32) -> Option<u16> {
        let v = if self.read_rounding { crate::ops::read_rounded(v) } else { v };
        let v = crate::ops::format_value(v, self.fmt);
        let k = (v * self.div).round();
        if !(0.0..=65535.0).contains(&k) {
            return None;
        }
        let q = k as u16;
        ((f32::from(q) / self.div).to_bits() == v.to_bits()).then_some(q)
    }
}

/// A grey result: floats (with its alpha), or steps already through the node's format.
pub(crate) enum GreyOut {
    F(Grey, f32),
    Q(Grey16),
}

/// The pixels `pixel(i)` (value, alpha) of a `w` x `h` image, spread over the cores in pieces of rows, as a grey image:
/// `None` when the alphas are not all 1 or all +0. With `steps`, held in steps when every value is one (else as floats).
pub(crate) fn fill_grey(w: usize, h: usize, pixel: impl Fn(usize) -> (f32, f32) + Sync, steps: Option<&Steps>) -> Option<GreyOut> {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    const OPAQUE: u8 = 1;
    const TRANSPARENT: u8 = 2;
    const OTHER_ALPHA: u8 = 4;
    const OFF_STEP: u8 = 8;
    let flags = AtomicU8::new(0);
    let alpha_flag = |a: f32| match a.to_bits() {
        ONE_BITS => OPAQUE,
        ZERO_BITS => TRANSPARENT,
        _ => OTHER_ALPHA,
    };
    let alpha = || match flags.load(Relaxed) {
        0 | OPAQUE => Some(1.0),
        TRANSPARENT => Some(0.0),
        _ => None,
    };
    if let Some(st) = steps {
        let mut px = vec![0u16; w * h];
        par_rows(&mut px, w, |start, chunk| {
            let mut local = 0;
            for (j, d) in chunk.iter_mut().enumerate() {
                let (v, a) = pixel(start + j);
                let Some(q) = st.step(v) else {
                    flags.fetch_or(OFF_STEP, Relaxed);
                    return;
                };
                *d = q;
                local |= alpha_flag(a);
            }
            flags.fetch_or(local, Relaxed);
        });
        if flags.load(Relaxed) & OFF_STEP == 0 {
            let a = alpha()?;
            return Some(GreyOut::Q(Grey16 { w, h, px, div: st.div, alpha: a }));
        }
        flags.store(0, Relaxed);
    }
    let mut px = vec![0.0f32; w * h];
    par_rows(&mut px, w, |start, chunk| {
        let mut local = 0;
        for (j, d) in chunk.iter_mut().enumerate() {
            let (v, a) = pixel(start + j);
            *d = v;
            local |= alpha_flag(a);
        }
        flags.fetch_or(local, Relaxed);
    });
    let a = alpha()?;
    Some(GreyOut::F(Grey { w, h, px }, a))
}

/// [`fill_grey`] for pixels that all have the alpha `alpha`, their values made a run at a time: `values(i, out)` sets
/// `out` to the values of pixels `i..i + out.len()`. The same image as `fill_grey` with `pixel(i)` = (value `i`, `alpha`).
pub(crate) fn fill_grey_one_alpha(
    w: usize,
    h: usize,
    alpha: f32,
    values: impl Fn(usize, &mut [f32]) + Sync,
    steps: Option<&Steps>,
) -> Option<GreyOut> {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    /// How many values are stepped together.
    const RUN: usize = 256;
    // as `fill_grey` finds the alpha from those of the pixels, no pixel counting as opaque
    let a = match alpha.to_bits() {
        _ if w * h == 0 => 1.0,
        ONE_BITS => 1.0,
        ZERO_BITS => 0.0,
        _ => return None,
    };
    if let Some(st) = steps {
        let off = AtomicBool::new(false);
        let mut px = vec![0u16; w * h];
        par_rows(&mut px, w, |start, chunk| {
            let mut vs = [0.0f32; RUN];
            for (k, out) in (0..).zip(chunk.chunks_mut(RUN)) {
                let Some(vs) = vs.get_mut(..out.len()) else { return };
                values(start + k * RUN, vs);
                if !st.steps_into(vs, out) {
                    off.store(true, Relaxed);
                    return;
                }
            }
        });
        if !off.load(Relaxed) {
            return Some(GreyOut::Q(Grey16 { w, h, px, div: st.div, alpha: a }));
        }
    }
    let mut px = vec![0.0f32; w * h];
    par_rows(&mut px, w, |start, chunk| values(start, chunk));
    Some(GreyOut::F(Grey { w, h, px }, a))
}

/// [`Image::from_fn_with`] for a grey image of alpha 1, held in `steps` when every value is one (else as floats): the
/// same pieces, states and values.
pub(crate) fn grey_from_fn_with<S, I: Fn() -> S + Sync, F: Fn(&mut S, f32, f32) -> f32 + Sync>(
    w: usize,
    h: usize,
    init: I,
    f: F,
    steps: Option<&Steps>,
) -> GreyOut {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    let (w, h) = (w.max(1), h.max(1));
    if let Some(st) = steps {
        let off = AtomicBool::new(false);
        let mut px = vec![0u16; w * h];
        let rows_per = h.div_ceil(crate::par::helpers() + 1);
        let cancel = &crate::context::current_cancel();
        // each column's u once, as in `Image::from_fn_with`
        let us: Vec<f32> = (0..w).map(|x| (x as f32 + 0.5) / w as f32).collect();
        crate::par::for_each_run_mut(&mut px, rows_per * w, |first, chunk| {
            let mut state = init();
            // (runs are whole rows)
            for (r, row) in chunk.chunks_mut(w).enumerate() {
                if crate::context::is_set(cancel) || off.load(Relaxed) {
                    return;
                }
                let v = ((first / w + r) as f32 + 0.5) / h as f32;
                for (p, &u) in row.iter_mut().zip(&us) {
                    match st.step(san(f(&mut state, u, v))) {
                        Some(q) => *p = q,
                        None => {
                            off.store(true, Relaxed);
                            return;
                        }
                    }
                }
            }
        });
        if !off.load(Relaxed) {
            return GreyOut::Q(Grey16 { w, h, px, div: st.div, alpha: 1.0 });
        }
    }
    GreyOut::F(Grey::from_fn_with(w, h, init, f), 1.0)
}

/// [`grey_from_fn_with`] with `f` filling a row at a time, as in [`Image::from_rows_with`]: the same pieces, states and
/// values.
pub(crate) fn grey_from_rows_with<S, I: Fn() -> S + Sync, F: Fn(&mut S, f32, &[f32], &mut [f32]) + Sync>(
    w: usize,
    h: usize,
    init: I,
    f: F,
    steps: Option<&Steps>,
) -> GreyOut {
    grey_from_rows(w, h, init, |state, _, v, us, row| f(state, v, us, row), steps)
}

/// [`Image::from_fn_at`] for a grey image of alpha 1 with `f` filling a row at a time, held in `steps` when every value
/// is one (else as floats): `f` is given the index of the row's first pixel (counted row by row), its v, every column's
/// u and the row, and puts in each pixel what [`Image::from_fn_at`]'s `f` gives there. The same pieces and values.
pub(crate) fn grey_from_rows_at<F: Fn(usize, f32, &[f32], &mut [f32]) + Sync>(w: usize, h: usize, f: F, steps: Option<&Steps>) -> GreyOut {
    grey_from_rows(w, h, || (), |_, start, v, us, row| f(start, v, us, row), steps)
}

/// The work of [`grey_from_rows_with`] and [`grey_from_rows_at`], as [`Image::from_rows`] does it.
fn grey_from_rows<S, I: Fn() -> S + Sync, F: Fn(&mut S, usize, f32, &[f32], &mut [f32]) + Sync>(
    w: usize,
    h: usize,
    init: I,
    f: F,
    steps: Option<&Steps>,
) -> GreyOut {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    let (w, h) = (w.max(1), h.max(1));
    if let Some(st) = steps {
        let off = AtomicBool::new(false);
        let mut px = vec![0u16; w * h];
        let rows_per = h.div_ceil(crate::par::helpers() + 1);
        let cancel = &crate::context::current_cancel();
        let us: Vec<f32> = (0..w).map(|x| (x as f32 + 0.5) / w as f32).collect();
        crate::par::for_each_run_mut(&mut px, rows_per * w, |first, chunk| {
            let (mut state, mut vals) = (init(), vec![0.0f32; w]);
            for (r, row) in chunk.chunks_mut(w).enumerate() {
                if crate::context::is_set(cancel) || off.load(Relaxed) {
                    return;
                }
                let v = ((first / w + r) as f32 + 0.5) / h as f32;
                f(&mut state, first + r * w, v, &us, &mut vals);
                vals.iter_mut().for_each(|x| *x = san(*x));
                if !st.steps_into(&vals, row) {
                    off.store(true, Relaxed);
                    return;
                }
            }
        });
        if !off.load(Relaxed) {
            return GreyOut::Q(Grey16 { w, h, px, div: st.div, alpha: 1.0 });
        }
    }
    GreyOut::F(Grey::from_rows(w, h, init, f), 1.0)
}

/// Where a kernel puts the pixels `f(u, v)` of its `w` x `h` result: an image of them ([`Image::from_fn`]), or a grey
/// image in steps ([`grey_from_fn_with`]).
pub(crate) trait Emit<P> {
    type Out;
    fn emit<F: Fn(f32, f32) -> P + Sync>(self, w: usize, h: usize, f: F) -> Self::Out;
    /// As [`Emit::emit`], `f` filling a row at a time: given the row's v and the row, it puts in each pixel what
    /// [`Emit::emit`]'s `f` gives there (u from column `x` of `w` being `(x + 0.5) / w`).
    fn emit_rows<F: Fn(f32, &mut [P]) + Sync>(self, w: usize, h: usize, f: F) -> Self::Out;
}

/// [`Emit`] into an [`Image`].
pub(crate) struct ToImage;

impl<P: Pixel> Emit<P> for ToImage {
    type Out = Image<P>;
    fn emit<F: Fn(f32, f32) -> P + Sync>(self, w: usize, h: usize, f: F) -> Image<P> {
        Image::from_fn(w, h, f)
    }
    fn emit_rows<F: Fn(f32, &mut [P]) + Sync>(self, w: usize, h: usize, f: F) -> Image<P> {
        Image::from_rows_with(w, h, || (), |_, v, _, row| f(v, row))
    }
}

/// [`Emit`] into a grey image of alpha 1, in steps where it can.
pub(crate) struct ToSteps<'a>(pub Option<&'a Steps>);

impl Emit<f32> for ToSteps<'_> {
    type Out = GreyOut;
    fn emit<F: Fn(f32, f32) -> f32 + Sync>(self, w: usize, h: usize, f: F) -> GreyOut {
        grey_from_fn_with(w, h, || (), |_, u, v| f(u, v), self.0)
    }
    fn emit_rows<F: Fn(f32, &mut [f32]) + Sync>(self, w: usize, h: usize, f: F) -> GreyOut {
        grey_from_rows_with(w, h, || (), |_, v, _, row| f(v, row), self.0)
    }
}
