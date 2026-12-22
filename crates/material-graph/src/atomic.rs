// SPDX-License-Identifier: MIT OR Apache-2.0
//! Image operations with the parameter conventions of compiled node graphs (what the importer decompiles from
//! a project's procedurals): levels with a midpoint and per-channel values, HSL shifts centred on 0.5 and
//! transforms given as a 2×2 matrix and an offset. `compute` returns Ok(None) for kinds it does not know.

use crate::graph::{Error, Node, Spec};
use crate::math;
use crate::measured::{COMPILED_8_BIT, COMPILED_16_BIT, COMPILED_HALF, FINE_16, FINE_16_TIE_DOWN, INTENSITY_SPAN, STEPS_8, STEPS_16, WEIGHT_STEPS};
use crate::tex::{Image, Pixel, Tex, get};
use std::collections::BTreeMap;
use std::sync::Arc as Rc;

/// An intensity a node's text leaves out. Blur: 10, measurement "One-effect projects" › "Node rules" ("the intensity silently
/// becomes its default, 10"). Directional warp: 10, measurement "Fx-maps with random numbers, five shared causes" (dir_warp
/// "default 10"). Gradient warp: 1, measurement "Operations identified with it" (0x0e/0x0f "Default intensity 1").
const BLUR_DEFAULT_INTENSITY: f32 = 10.0;
const DIR_WARP_DEFAULT_INTENSITY: f32 = 10.0;
const GRAD_WARP_DEFAULT_INTENSITY: f32 = 1.0;
/// Directional blur and sharpen: no measurement gives these; guesses (the blur's, and the identity scale).
const LINE_BLUR_DEFAULT_INTENSITY: f32 = 10.0;
const SHARPEN_DEFAULT_INTENSITY: f32 = 1.0;

/// A transform's mip code that picks the level from the scale; 30 does the same. Measurement "Fx-map drawing" ("Transforms
/// (V)": bits 0-4 mip level, 31 automatic) and "Fx-map frames, draw order and small rules" › "Images" ("Transform mip
/// code 30 acts as 31").
const MIP_AUTOMATIC: u32 = 31;
const MIP_AUTOMATIC_TOO: u32 = 30;
/// Doubling: each new pixel this much of the nearer pixel and the rest of the next. Measurement "Transforms" ("each new pixel
/// 3/4 nearer + 1/4 next").
const DOUBLING_NEAR: f32 = 0.75;
const DOUBLING_FAR: f32 = 0.25;
/// A compiled box along a row: up to this width (centre and two reads a side) without the pyramid. Measurement "What nodes hold
/// and how they read" ("Up to 5 pixels: centre + one read each side").
const SHORT_BOX_WIDTH: i64 = 5;
/// A row value this close to a whole 16-bit step is that step: single precision brings a step back up to 0.004 off it (a
/// guard, not measured).
const WHOLE_STEP_SLACK: f64 = 0.01;
/// A line blur's line is half a pixel shorter at each end than the intensity, and its box reaches half a pixel past the
/// line. Measurement "Directional blur, exact form" (`max(rx-.5,0)`, `R = .5 + max`).
const LINE_HALF_PIXEL: f32 = 0.5;
/// A sine or cosine this small counts as an exact axis (a guard, not measured).
const AXIS_SLACK: f32 = 1e-4;
/// A line at 45 degrees is a tie: the relative slack that sends it to y. Measurement "Directional blur, exact form" ("tie to
/// y"); the size of the slack is a guard.
const TIE_SLACK: f64 = 1e-6;
/// Levels: the midpoint sets a power of `1 + 16 |mid - 0.5|`. Measurement "Compiled opcodes onto native atomics" (levels:
/// "power 1+16|mid-.5| measured").
const LEVELS_MID_POWER: f32 = 16.0;
/// Levels with low and high this close is a step (a guard; the step itself: measurement "Fx-map frames, draw order and small
/// rules" › "Parameters and levels").
const LEVELS_STEP_SLACK: f32 = 1e-6;
/// HSL: twice a parameter's distance from 0.5 is added. Not measured; from the compiled format's node, a guess.
const HSL_SHIFT_GAIN: f32 = 2.0;

/// Inputs of `pattern_program`: the images its program draws, and the image it draws on.
const PROGRAM_SLOTS: &[&str] = &[
    "in", "in2", "in3", "in4", "in5", "in6", "in7", "in8", "in9", "in10", "in11", "in12", "in13", "in14", "in15", "in16", "in17", "in18", "in19",
    "in20", "in21", "in22", "in23", "in24", "in25", "in26", "in27", "in28", "in29", "in30", "in31", "in32", "bg",
];

pub const SPECS: &[Spec] = &[
    Spec {
        kind: "levels_mid",
        req: &["in"],
        opt: &[],
        doc: "levels with a midpoint: low high mid out_low out_high; per channel with suffix _r _g _b _a (e.g. low_r)",
    },
    Spec {
        kind: "hsl_centered",
        req: &["in"],
        opt: &[],
        doc: "hue, saturation and lightness shifts, 0.5 = unchanged, twice the distance from 0.5 is added: hue (turns) sat lum",
    },
    Spec {
        kind: "transform_matrix",
        req: &["in"],
        opt: &[],
        doc: "transform by a matrix around the centre, reading the input at (m00 x + m10 y + offset_x, m01 x + m11 y + offset_y) from the centre: tile_x tile_y (1 repeat, 0 bg_r bg_g bg_b bg_a outside, default none) filter (1 bilinear, 0 nearest) mip (level, 31 from the scale)",
    },
    Spec {
        kind: "dir_warp",
        req: &["in", "map"],
        opt: &[],
        doc: "move each pixel along a direction by the brightness of map: intensity (1/256 of the image per unit of map), angle (turns), map_offset (brightness that moves nothing), tile_x tile_y (1 repeat, 0 repeat the edge)",
    },
    Spec {
        kind: "grad_warp",
        req: &["in", "map"],
        opt: &[],
        doc: "move each pixel along the slope of map: intensity (default 1; 1/256 of the image per unit of slope in uv), aspect_x, aspect_y (default 1), tile_x tile_y (1 repeat, 0 keep the edge: no slope across it, edge value read)",
    },
    Spec {
        kind: "box_blur",
        req: &["in"],
        opt: &[],
        doc: "blur with a box in both axes reaching intensity pixels of a 256 pixel image each way: intensity aspect_x aspect_y (scale it per axis) tile_x tile_y (1 repeat, 0 repeat the edge)",
    },
    Spec {
        kind: "line_blur",
        req: &["in"],
        opt: &[],
        doc: "average along a line reaching intensity pixels of a 256 pixel image each way, by shearing the image, a box along the longer axis and shearing back: intensity aspect_x aspect_y (scale it per axis) angle (turns) tile_x tile_y (1 repeat, 0 repeat the edge)",
    },
    Spec {
        kind: "laplacian_sharpen",
        req: &["in"],
        opt: &[],
        doc: "add intensity times the difference to the four neighbours, limited to 0..1: intensity aspect_x aspect_y (scale it per axis) tile_x tile_y (1 repeat, 0 repeat the edge)",
    },
    Spec {
        kind: "pattern_program",
        req: &[],
        opt: PROGRAM_SLOTS,
        doc: "run a pattern program: program=\"name\" seed color(0/1); bg is an image the canvas starts from",
    },
];

/// Run a node of this module. Ok(None) = not one of ours.
pub fn compute(kind: &str, id: u32, n: &Node, ins: &BTreeMap<String, Rc<Tex>>, ctx: &crate::patterns::Context) -> Result<Option<Tex>, Error> {
    let f = |k: &str, d: f32| n.nums.get(k).copied().unwrap_or(d);
    let need = |slot: &str| -> Result<&Tex, Error> { ins.get(slot).map(|r| r.as_ref()).ok_or_else(|| Error::MissingInput(id, slot.to_string())) };
    Ok(Some(match kind {
        "levels_mid" => {
            let (params, float) = levels_params(n);
            need("in")?.map(move |p| {
                let mut o = p;
                for (k, v) in o.iter_mut().enumerate() {
                    if let Some(q) = params.get(k) {
                        *v = if float { levels_value_unbounded(*v, q) } else { levels_value(*v, q) };
                    }
                }
                o
            })
        }
        "hsl_centered" => {
            let (h, s, l) = (f("hue", 0.5), f("sat", 0.5), f("lum", 0.5));
            need("in")?.map(move |p| hsl_shift(p, h, s, l))
        }
        "transform_matrix" => {
            let bg = [f("bg_r", 0.0), f("bg_g", 0.0), f("bg_b", 0.0), f("bg_a", 0.0)];
            transform_matrix(n, need("in")?, ctx.size, bg, crate::tex::ToImage)
        }
        "box_blur" => box_blur(n, need("in")?),
        "line_blur" => line_blur_node(id, n, need("in")?)?,
        "laplacian_sharpen" => {
            let (i, tx, ty) = (f("intensity", SHARPEN_DEFAULT_INTENSITY), f("tile_x", 1.0) > 0.5, f("tile_y", 1.0) > 0.5);
            let t = need("in")?;
            let weights = [i * f("aspect_x", 1.0), i * f("aspect_y", 1.0)];
            let [w, h] = ctx.size;
            if (t.w, t.h) == (w, h) {
                laplacian_sharpen(t, weights, tx, ty)
            } else {
                // an input of another size is read at each result pixel, its neighbours one input pixel away
                let (dx, dy) = (1.0 / t.w as f32, 1.0 / t.h as f32);
                Tex::from_fn(w, h, |u, v| {
                    let read = |a: f32, b: f32| sample_edge(t, a, b, tx, ty);
                    let (p, l, r, up, down) = (read(u, v), read(u - dx, v), read(u + dx, v), read(u, v - dy), read(u, v + dy));
                    let mut o = [0.0; 4];
                    for (c, o) in o.iter_mut().enumerate() {
                        let (p, l, r, up, down) = (get(&p, c), get(&l, c), get(&r, c), get(&up, c), get(&down, c));
                        *o = (p + weights[0] * (2.0 * p - l - r) + weights[1] * (2.0 * p - up - down)).clamp(0.0, 1.0);
                    }
                    o
                })
            }
        }
        "dir_warp" => dir_warp(n, need("in")?, need("map")?),
        "grad_warp" => grad_warp(n, need("in")?, need("map")?, ctx.size),
        "pattern_program" => {
            let name = n.strs.get("program").cloned().unwrap_or_default();
            let program = ctx.lib.get(&name).ok_or_else(|| Error::BadParam(id, format!("no pattern program named '{name}'")))?;
            // inputs by position: a missing one leaves a gap so later indices stay right
            let mut images: Vec<&Tex> = Vec::new();
            for (k, slot) in crate::graph::IMAGE_SLOTS.iter().enumerate() {
                if let Some(t) = ins.get(*slot) {
                    images.resize(k, t.as_ref());
                    images.push(t.as_ref());
                }
            }
            crate::patterns::render(program, ctx, f("seed", 0.0) as u32, &images, ins.get("bg").map(|t| t.as_ref()), pattern_frame(n))
                .map_err(|e| if crate::context::cancelled() { Error::Cancelled } else { Error::BadParam(id, e) })?
        }
        other => return crate::compiled_ops::compute(other, id, n, ins, ctx.size),
    }))
}

/// A `pattern_program` node's frame.
pub(crate) fn pattern_frame(n: &Node) -> crate::patterns::Frame {
    let f = |k: &str, d: f32| n.nums.get(k).copied().unwrap_or(d);
    crate::patterns::Frame {
        background: f("background", 0.0),
        roughness: f("roughness", 1.0),
        opacity: f("opacity", 1.0),
        region: [f("frame_x0", 0.0), f("frame_x1", 1.0), f("frame_y0", 0.0), f("frame_y1", 1.0)],
        tile: [f("tile_x", 1.0) > 0.5, f("tile_y", 1.0) > 0.5],
        repeat: [f("repeat_x0", 0.0), f("repeat_x1", 1.0), f("repeat_y0", 0.0), f("repeat_y1", 1.0)],
        color: f("color", 0.0) > 0.5,
        background_color: n
            .nums
            .contains_key("background_r")
            .then(|| [f("background_r", 0.0), f("background_g", 0.0), f("background_b", 0.0), f("background_a", 1.0)]),
    }
}

fn resident_affine(
    n: &Node,
    [w, h]: [usize; 2],
    size: [usize; 2],
    tile: [bool; 2],
    alpha: f32,
) -> Option<crate::accelerator::FilterOperation<'static>> {
    use crate::accelerator::FilterOperation;
    let value = |name, default| n.nums.get(name).copied().unwrap_or(default);
    let (matrix, offset) = transform_matrix_coordinates(n);
    let bilinear = value("filter", 1.0) > 0.5;
    let mip = value("mip", MIP_AUTOMATIC as f32).round() as u32;
    if transform_matrix_bg(n) != [0.0; 4] || matrix.into_iter().chain(offset).any(|v| !(-16.0..=16.0).contains(&v)) {
        return None;
    }
    // Leave per-axis resampling and repeated doubling to their specialized paths.
    if bilinear && mip >= MIP_AUTOMATIC_TOO && offset == [0.0; 2] && is_axis_swap(matrix) {
        let [tw, th] = if matrix[0] == 0.0 { [size[1], size[0]] } else { size };
        if ((w > tw || h > th) && w * th != h * tw) || (mip == MIP_AUTOMATIC && (w < size[0] || h < size[1])) {
            return None;
        }
    }
    let [m00, m01, m10, m11] = matrix;
    let scaled = [m00 * w as f32 / size[0] as f32, m01 * h as f32 / size[0] as f32, m10 * w as f32 / size[1] as f32, m11 * h as f32 / size[1] as f32];
    let level = transform_mip(mip, scaled);
    let mip_side = if level == 0 {
        None
    } else {
        let side = w.checked_shr(level).unwrap_or_default();
        if w != h || side < 2 {
            return None;
        }
        Some(side)
    };
    let reduces = math::hypot(scaled[0], scaled[1]).max(math::hypot(scaled[2], scaled[3])) > 1.0;
    let edge = [mip_side.unwrap_or(w), mip_side.unwrap_or(h)];
    let edge_fade = if mip < MIP_AUTOMATIC_TOO && level > 0 && reduces { edge } else { [edge[0].max(size[0]), edge[1].max(size[1])] };
    if alpha != 0.0 && tile != [true; 2] && !affine_covers_image(matrix, offset, size, tile, bilinear.then_some(edge_fade)) {
        return None;
    }
    Some(FilterOperation::Affine { matrix, offset, bilinear, mip_side, edge_fade })
}

/// The compiled grayscale filter subset that can be evaluated without leaving the GPU.
pub(crate) fn resident_filter<'a>(
    n: &Node,
    size: [usize; 2],
    div: f32,
    source: crate::accelerator::GreyInput<'a>,
    map: Option<crate::accelerator::GreyInput<'a>>,
) -> Option<crate::accelerator::ResidentFilter<'a>> {
    use crate::accelerator::{FilterOperation, ResidentFilter};
    let packed = |input: crate::accelerator::GreyInput<'_>| {
        let (w, h, div, alpha) = input.info();
        w >= 2 && w.is_power_of_two() && h.is_power_of_two() && [STEPS_8 as f32, STEPS_16 as f32].contains(&div) && crate::tex::grey_alpha_ok(alpha)
    };
    if !packed(source) || !size.into_iter().all(usize::is_power_of_two) || size[0] < 2 {
        return None;
    }
    let (w, h, _, alpha) = source.info();
    // The packed shader can run the wider curvature filters at 2K. Keep the work
    // of a direct-tap pass bounded on larger images.
    let max_radius = if w.saturating_mul(h) <= 2048 * 2048 { 48.0 } else { 12.0 };
    if !matches!(n.kind.as_str(), "grad_warp" | "transform_matrix") && size != [w, h] {
        return None;
    }
    let value = |name, default| n.nums.get(name).copied().unwrap_or(default);
    let quantized_blur = matches!(n.nums.get("ofmt").map(|format| format.round() as u32), Some(COMPILED_8_BIT | COMPILED_16_BIT));
    let tile = [value("tile_x", 1.0) > 0.5, value("tile_y", 1.0) > 0.5];
    let aspect = [value("aspect_x", 1.0), value("aspect_y", 1.0)];
    let angle = value("angle", 0.0);
    if !aspect.into_iter().chain([angle]).all(f32::is_finite) {
        return None;
    }
    let radii = |intensity: f32| [intensity * aspect[0] * w as f32 / INTENSITY_SPAN, intensity * aspect[1] * h as f32 / INTENSITY_SPAN];
    let format = if div == STEPS_8 as f32 { COMPILED_8_BIT } else { COMPILED_16_BIT };
    let operation = match n.kind.as_str() {
        // the doubled image is read at its pixel centers, so the alpha stays the source's on every axis (one that holds at
        // the edge goes through RGBA on the CPU, with the same values)
        "transform_matrix" => match resident_doublings(n, [w, h], size, format) {
            Some(steps) => FilterOperation::Doubling { steps },
            None => resident_affine(n, [w, h], size, tile, alpha)?,
        },
        "laplacian_sharpen" => {
            let weights = aspect.map(|axis| value("intensity", SHARPEN_DEFAULT_INTENSITY) * axis);
            if !weights.into_iter().all(f32::is_finite) {
                return None;
            }
            FilterOperation::Sharpen { weights }
        }
        "dir_warp" => {
            let map = map.filter(|input| packed(*input))?;
            let crate::accelerator::DirectionalWarpParams { intensity, offset, direction, aspect, .. } = resident_directional_warp(n)?;
            FilterOperation::DirectionalWarp { map, intensity, offset, direction, aspect }
        }
        "grad_warp" => {
            let map = map.filter(|input| packed(*input))?;
            let intensity = value("intensity", GRAD_WARP_DEFAULT_INTENSITY) / INTENSITY_SPAN;
            let (mw, mh, ..) = map.info();
            let displacement = aspect.map(|axis| intensity * axis);
            if displacement.into_iter().zip([mw, mh]).any(|(axis, width)| !axis.is_finite() || axis.abs() * width as f32 > 8192.0) {
                return None;
            }
            FilterOperation::GradientWarp { map, displacement }
        }
        "box_blur" if quantized_blur => {
            let radius = radii(value("intensity", BLUR_DEFAULT_INTENSITY)).map(f32::abs);
            if radius.into_iter().any(|r| !(0.0..=max_radius).contains(&r)) {
                return None;
            }
            FilterOperation::Box { radius }
        }
        "line_blur" if quantized_blur => {
            let [rx, ry] = radii(value("intensity", LINE_BLUR_DEFAULT_INTENSITY));
            let (sin, cos) = math::sin_cos(angle * std::f32::consts::TAU);
            if ![rx, ry, sin, cos].into_iter().all(f32::is_finite) {
                return None;
            }
            if sin.abs() < AXIS_SLACK || cos.abs() < AXIS_SLACK {
                let radius = if sin.abs() < AXIS_SLACK { [rx.abs(), 0.0] } else { [0.0, ry.abs()] };
                if radius.into_iter().any(|r| r > max_radius) {
                    return None;
                }
                FilterOperation::Box { radius }
            } else {
                let (dx, dy) = ((rx - LINE_HALF_PIXEL).max(0.0) * cos, (ry - LINE_HALF_PIXEL).max(0.0) * sin);
                let longest = dx.abs().max(dy.abs());
                let along_y = f64::from(dx.abs()) * h as f64 <= f64::from(dy.abs()) * w as f64 * (1.0 + TIE_SLACK);
                if longest == 0.0 {
                    FilterOperation::Box { radius: [0.0; 2] }
                } else if longest < 1.0 {
                    let slope = if along_y { dx / dy * h as f32 / w as f32 } else { dy / dx * w as f32 / h as f32 };
                    FilterOperation::ShortLine { major: usize::from(along_y), slope, radius: LINE_HALF_PIXEL + longest }
                } else {
                    let (major, minor, slope, radius, repeat_rows) = if along_y {
                        (h, w, dx / dy, LINE_HALF_PIXEL + dy.abs(), tile[0])
                    } else {
                        (w, h, dy / dx, LINE_HALF_PIXEL + dx.abs(), tile[1])
                    };
                    if radius > max_radius || !slope.is_finite() {
                        return None;
                    }
                    let pad = radius.ceil() as usize + 2;
                    let extra =
                        if repeat_rows { 0 } else { (f64::from(slope.abs()) * (major as f64 / 2.0 + pad as f64 + f64::from(radius))) as usize + 3 };
                    if minor + 2 * extra > MAX_SHEARED_SIDE {
                        return None;
                    }
                    FilterOperation::ShearedLine { major: usize::from(along_y), slope, radius }
                }
            }
        }
        _ => return None,
    };
    Some(ResidentFilter { source, size, tile, div, operation })
}

/// What a `box_blur` node reads, for an image of `w` x `h` pixels: its radius along each axis in pixels, its tiling and format.
struct BoxBlurSettings {
    radius: [f32; 2],
    tile: [bool; 2],
    format: u32,
}

fn box_blur_settings(n: &Node, w: usize, h: usize) -> BoxBlurSettings {
    let f = |k: &str, d: f32| n.nums.get(k).copied().unwrap_or(d);
    let i = f("intensity", BLUR_DEFAULT_INTENSITY);
    BoxBlurSettings {
        radius: [i * f("aspect_x", 1.0) * w as f32 / INTENSITY_SPAN, i * f("aspect_y", 1.0) * h as f32 / INTENSITY_SPAN],
        tile: [f("tile_x", 1.0) > 0.5, f("tile_y", 1.0) > 0.5],
        format: f("ofmt", 0.0).round() as u32,
    }
}

/// Whether a box blur in `format` holds its pass across in that format ([`held_blur`]).
fn holds_the_pass(format: u32) -> bool {
    matches!(format, COMPILED_8_BIT | COMPILED_16_BIT | COMPILED_HALF)
}

/// A `box_blur` node on an image of pixels `P`.
pub(crate) fn box_blur<P: Pixel>(n: &Node, t: &Image<P>) -> Image<P> {
    box_blur_by(&box_blur_settings(n, t.w, t.h), t)
}

fn box_blur_by<P: Pixel>(s: &BoxBlurSettings, t: &Image<P>) -> Image<P> {
    let BoxBlurSettings { radius: [rx, ry], tile: [tx, ty], format } = *s;
    if holds_the_pass(format) {
        // a node holding 8 bits runs across first and holds the pass in 8 bits too (measured on synthetic graphs at radius 0.9 to 2.4:
        // 99 to 100% of pixels exact, where one rounding at the end gets 86 to 92%)
        held_blur(t, rx, ry, tx, ty, format)
    } else {
        box_axis(&box_columns(t, ry, ty), rx, tx)
    }
}

/// A `box_blur` node on the values alone of a grey image whose alpha is `alpha` everywhere, 1 or +0: what [`box_blur`]
/// draws in the first channel of (value, alpha) pairs, each channel blurred apart from the other, and that alpha in the
/// second. `None` where the blur changes the alpha (`box_blurs_keep_a_constant_alpha`).
///
/// The box blurs each column apart and then each row (in the formats that hold the pass, each row and then each column),
/// so a constant alpha comes out everywhere as it does on one column and one row of it: those are blurred and looked at.
pub(crate) fn box_blur_values(n: &Node, t: &Image<f32>, alpha: f32) -> Option<Image<f32>> {
    let s = box_blur_settings(n, t.w, t.h);
    let BoxBlurSettings { radius: [rx, ry], tile: [tx, ty], format } = s;
    let line = |len: usize| Image { w: len, h: 1, px: vec![alpha; len] };
    let kept = |l: &Image<f32>| l.px.iter().all(|a| a.to_bits() == alpha.to_bits());
    let keeps = if holds_the_pass(format) {
        let mut across = compiled_box_axis(&line(t.w), rx, tx, format);
        crate::ops::apply_format(&mut across, format);
        kept(&across) && kept(&compiled_box_axis(&line(t.h), ry, ty, format))
    } else {
        kept(&box_axis(&line(t.h), ry, ty)) && kept(&box_axis(&line(t.w), rx, tx))
    };
    keeps.then(|| box_blur_by(&s, t))
}

/// What a `line_blur` node reads: its intensity, aspect, angle (with its sine and cosine), tiling and format.
struct LineBlurSettings {
    intensity: f32,
    aspect: [f32; 2],
    angle: f32,
    sin_cos: (f32, f32),
    tile: [bool; 2],
    format: u32,
}

fn line_blur_settings(n: &Node) -> LineBlurSettings {
    let f = |k: &str, d: f32| n.nums.get(k).copied().unwrap_or(d);
    let angle = f("angle", 0.0);
    LineBlurSettings {
        intensity: f("intensity", LINE_BLUR_DEFAULT_INTENSITY),
        aspect: [f("aspect_x", 1.0), f("aspect_y", 1.0)],
        angle,
        sin_cos: math::sin_cos(angle * std::f32::consts::TAU),
        tile: [f("tile_x", 1.0) > 0.5, f("tile_y", 1.0) > 0.5],
        format: f("ofmt", 0.0).round() as u32,
    }
}

fn line_blur_too_long(id: u32) -> Error {
    Error::BadParam(id, format!("line blur longer than {MAX_SHEARED_SIDE} pixels"))
}

/// A `line_blur` node on an image of pixels `P`.
pub(crate) fn line_blur_node<P: Pixel>(id: u32, n: &Node, t: &Image<P>) -> Result<Image<P>, Error> {
    let LineBlurSettings { intensity: i, aspect, angle, sin_cos: (sn, cs), tile: [tx, ty], format } = line_blur_settings(n);
    Ok(if sn.abs() < AXIS_SLACK {
        compiled_box_axis(t, i * aspect[0] * t.w as f32 / INTENSITY_SPAN, tx, format)
    } else if cs.abs() < AXIS_SLACK {
        transposed(&compiled_box_axis(&transposed(t), i * aspect[1] * t.h as f32 / INTENSITY_SPAN, ty, format))
    } else {
        line_blur(t, i, aspect, angle, tx, ty).ok_or_else(|| line_blur_too_long(id))?
    })
}

/// A `line_blur` node on the values alone of a grey image whose alpha is `alpha` everywhere, 1 or +0: what
/// [`line_blur_node`] draws in the first channel of (value, alpha) pairs, each channel blurred apart from the other, and
/// that alpha in the second. `None` where the blur changes the alpha or could (`line_blurs_keep_a_constant_alpha`).
///
/// Along an axis the box blurs each row (or column) apart, so the alpha comes out everywhere as it does on one line of
/// it: that line is blurred and looked at. (It came out unchanged on 1.2 million random boxes, all formats, both alphas;
/// an intensity of NaN makes it NaN.) Off the axes the pixels mix by weights that keep a constant: a lerp between equal
/// values is the value, a short line weighs the pixel by 1 and its reads by `r - 0.5`, which with them sums to `2 r`
/// exactly, and a long line's box sums in f64 come within far less than an f32 step of `2 r` times the value. `None`
/// there where the node's numbers are not finite, and where the line is longer than a sheared image can be (past that
/// the shear's integers overflow: at an intensity of 1e30 the alpha came out changed).
pub(crate) fn line_blur_values(id: u32, n: &Node, t: &Image<f32>, alpha: f32) -> Option<Result<Image<f32>, Error>> {
    let LineBlurSettings { intensity, aspect, angle, sin_cos: (sn, cs), tile: [tx, ty], .. } = line_blur_settings(n);
    if sn.abs() < AXIS_SLACK || cs.abs() < AXIS_SLACK {
        // a row along x, a column along y (in the order `line_blur_node` tells the axes apart)
        let line = if sn.abs() < AXIS_SLACK { Image { w: t.w, h: 1, px: vec![alpha; t.w] } } else { Image { w: 1, h: t.h, px: vec![alpha; t.h] } };
        let kept = line_blur_node(id, n, &line).ok()?.px.iter().all(|a| a.to_bits() == alpha.to_bits());
        return kept.then(|| line_blur_node(id, n, t));
    }
    let radii = [intensity * aspect[0] * t.w as f32 / INTENSITY_SPAN, intensity * aspect[1] * t.h as f32 / INTENSITY_SPAN];
    // (a comparison with NaN is false: an angle of NaN is on neither axis and not off them)
    let off_the_axes = sn.abs() >= AXIS_SLACK && cs.abs() >= AXIS_SLACK;
    (off_the_axes && radii.iter().all(|r| r.abs() <= MAX_SHEARED_SIDE as f32))
        .then(|| line_blur(t, intensity, aspect, angle, tx, ty).ok_or_else(|| line_blur_too_long(id)))
}

fn directional_warp_params(n: &Node) -> crate::accelerator::DirectionalWarpParams {
    let f = |k: &str, d: f32| n.nums.get(k).copied().unwrap_or(d);
    let (sn, cs) = math::sin_cos(f("angle", 0.0) * std::f32::consts::TAU);
    // the node's pixel aspect scales the move along each axis (measured by fitting the move to the reference renderer's taps:
    // a constant (2, 2) or (0.5, 1), or `2 * 2^min(size.yx - size, 0)`, is the factor; no aspect moves by 1)
    crate::accelerator::DirectionalWarpParams {
        intensity: f("intensity", DIR_WARP_DEFAULT_INTENSITY) / INTENSITY_SPAN,
        offset: f("map_offset", 0.0),
        direction: [cs, sn],
        aspect: [f("aspect_x", 1.0), f("aspect_y", 1.0)],
        tile: [f("tile_x", 1.0) > 0.5, f("tile_y", 1.0) > 0.5],
    }
}

pub(crate) fn resident_directional_warp(n: &Node) -> Option<crate::accelerator::DirectionalWarpParams> {
    let settings = directional_warp_params(n);
    let crate::accelerator::DirectionalWarpParams { intensity, offset, direction, aspect, .. } = settings;
    ([intensity, offset].into_iter().chain(direction).all(f32::is_finite)
        && aspect.into_iter().all(|axis| axis.is_finite() && intensity.abs() * (1.0 + offset.abs()) * axis.abs() <= 8192.0))
    .then_some(settings)
}

/// A `dir_warp` node: image `t` of pixels `P` moved along a direction by the luminance of `map`.
pub(crate) fn dir_warp<P: Pixel, M: crate::tex::Texels>(n: &Node, t: &Image<P>, map: &M) -> Image<P> {
    let crate::accelerator::DirectionalWarpParams { intensity, offset, direction: [cs, sn], aspect: [ax, ay], tile: [tx, ty] } =
        directional_warp_params(n);
    Image::from_fn(t.w, t.h, |u, v| {
        let d = intensity * (crate::tex::lum(map.sample(u, v).rgba()) - offset);
        sample_edge_stepped(t, u + d * cs * ax, v + d * sn * ay, tx, ty)
    })
}

/// [`dir_warp`] of the values of a grey image whose alpha is one value everywhere: as in [`grad_warp_grey`], a bilinear
/// read of one value at a finite position gives that value, so its alpha stays its own. Held in `steps` where every
/// value is one ([`crate::tex::grey_from_rows_at`], an alpha of 1 only); `None` when a position isn't finite.
pub(crate) fn dir_warp_grey<M: crate::tex::Texels>(
    n: &Node,
    t: &crate::tex::Grey,
    map: &M,
    steps: Option<&crate::tex::Steps>,
) -> Option<crate::tex::GreyOut> {
    let crate::accelerator::DirectionalWarpParams { intensity, offset, direction: [cs, sn], aspect: [ax, ay], tile: [tx, ty] } =
        directional_warp_params(n);
    let odd = std::sync::atomic::AtomicBool::new(false);
    let out = crate::tex::grey_from_rows_at(
        t.w,
        t.h,
        |_, v, us, row| {
            for (o, &u) in row.iter_mut().zip(us) {
                let d = intensity * (crate::tex::lum(map.sample(u, v).rgba()) - offset);
                let (x, y) = (u + d * cs * ax, v + d * sn * ay);
                if !(x.is_finite() && y.is_finite()) {
                    odd.store(true, std::sync::atomic::Ordering::Relaxed);
                }
                *o = sample_edge_stepped(t, x, y, tx, ty);
            }
        },
        steps,
    );
    (!odd.into_inner()).then_some(out)
}

/// A `grad_warp` node: image `t` of pixels `P` moved along the slopes of the luminance of `map`, to `size`.
pub(crate) fn grad_warp<P: Pixel, M: crate::tex::Texels>(n: &Node, t: &Image<P>, map: &M, size: [usize; 2]) -> Image<P> {
    grad_warp_along(n, t, &grad_warp_slopes(n, map, size))
}

/// The slopes a `grad_warp` node moves its input along, as each pixel of its result of `size` reads them: all of the
/// node that depends on its map, so warps along one map (a chain of them, as slope blurs are) can share them.
pub(crate) fn grad_warp_slopes<M: crate::tex::Texels>(n: &Node, map: &M, size: [usize; 2]) -> Image<[f32; 2]> {
    let f = |k: &str, d: f32| n.nums.get(k).copied().unwrap_or(d);
    let (mw, mh) = (map.width(), map.height());
    let (tx, ty) = (f("tile_x", 1.0) > 0.5, f("tile_y", 1.0) > 0.5);
    let at = |x: usize, y: usize| crate::tex::lum(map.texel(y * mw + x).rgba());
    // slopes in uv units on the map's own pixels, from the pixel before (backward differences, wrapped). A result of
    // another size reads them bilinearly (measured: mg_dripping_rust, a 512 map under a 256 warp, mean 9.8 to 0.06).
    // An axis that doesn't repeat keeps its edge pixel there, so its first row or column has no slope, and the read
    // keeps the input's edge value (measured: ornament_leaf, whose map is bright on its left edge only: a wrapped
    // slope moved the leaf into the first column, which a later clamped read drew as stripes across the tile).
    let before = |x: usize, n: usize, wrap: bool| if wrap { (x + n - 1) % n } else { x.saturating_sub(1) };
    let _span = prof("grad_warp.slopes");
    let slopes = Image::<[f32; 2]>::from_fn(mw, mh, |u, v| {
        let (x, y) = (((u * mw as f32) as usize).min(mw - 1), ((v * mh as f32) as usize).min(mh - 1));
        let gx = (at(x, y) - at(before(x, mw, tx), y)) * mw as f32;
        let gy = (at(x, y) - at(x, before(y, mh, ty))) * mh as f32;
        [gx, gy]
    });
    // each pixel of the result reads them bilinearly at its centre (kept as read: the warp adds them to its position)
    let [w, h] = size;
    Image::from_fn_at_raw(w, h, |_, u, v| slopes.sample(u, v))
}

/// How a `grad_warp` reads its input: a pixel moves along its slope by the node's intensity and aspect.
struct WarpReads {
    k: f32,
    aspect: [f32; 2],
    tile: [bool; 2],
}

impl WarpReads {
    fn of(n: &Node) -> WarpReads {
        let f = |k: &str, d: f32| n.nums.get(k).copied().unwrap_or(d);
        WarpReads {
            k: f("intensity", GRAD_WARP_DEFAULT_INTENSITY) / INTENSITY_SPAN,
            // the aspect scales the move along each axis (measured: mg_dripping_rust, 0.4967, mean 2.6 to 0.007)
            aspect: [f("aspect_x", 1.0), f("aspect_y", 1.0)],
            tile: [f("tile_x", 1.0) > 0.5, f("tile_y", 1.0) > 0.5],
        }
    }

    /// Where the pixel at (`u`, `v`) of slope `g` reads.
    #[inline]
    fn at(&self, u: f32, v: f32, g: [f32; 2]) -> (f32, f32) {
        (u + self.k * self.aspect[0] * g[0], v + self.k * self.aspect[1] * g[1])
    }

    #[inline]
    fn read<P: Pixel>(&self, t: &Image<P>, u: f32, v: f32) -> P {
        match self.tile {
            [true, true] => sample_stepped(t, u, v),
            [tx, ty] => sample_edge_stepped(t, u, v, tx, ty),
        }
    }
}

/// [`grad_warp`] with its slopes read already: [`grad_warp_slopes`] for a result of their size.
pub(crate) fn grad_warp_along<P: Pixel>(n: &Node, t: &Image<P>, slopes: &Image<[f32; 2]>) -> Image<P> {
    let warp = WarpReads::of(n);
    let _span = prof("grad_warp.reads");
    Image::from_fn_at(slopes.w, slopes.h, |i, u, v| {
        // (the result has their size: every index is there)
        let (u, v) = warp.at(u, v, slopes.px.get(i).copied().unwrap_or_default());
        warp.read(t, u, v)
    })
}

/// [`grad_warp_along`] of the values of a grey image whose alpha is one value everywhere: a bilinear read of one value
/// at a finite position gives that value (`a + (a - a) * f` is `a` for a weight `f` of 0 to 1), so its alpha stays its
/// own. Held in `steps` where every value is one ([`crate::tex::grey_from_rows_at`], an alpha of 1 only); `None` when a
/// position isn't finite. With `plan`, where each pixel reads, when it was worked out for this warp ([`WarpPlan`]).
pub(crate) fn grad_warp_grey(
    n: &Node,
    t: &crate::tex::Grey,
    slopes: &Image<[f32; 2]>,
    steps: Option<&crate::tex::Steps>,
    plan: Option<&WarpPlan>,
) -> Option<crate::tex::GreyOut> {
    let warp = GreyWarp { reads: WarpReads::of(n), t, slopes, odd: std::sync::atomic::AtomicBool::new(false) };
    let _span = prof("grad_warp.reads");
    let plan =
        plan.filter(|p| std::ptr::eq(Rc::as_ptr(&p.slopes), slopes) && WarpPlanKey::of(n, t) == Some(p.key) && p.reads.len() == slopes.w * slopes.h);
    if plan.is_some_and(|p| p.odd) {
        return None;
    }
    let out = crate::tex::grey_from_rows_at(
        slopes.w,
        slopes.h,
        |start, v, us, row| match plan.and_then(|p| p.reads.get(start..start + row.len())) {
            Some(plan) => warp.planned_row(plan, start, v, us, row),
            None => warp.row(start, v, us, row),
        },
        steps,
    );
    (!warp.odd.into_inner()).then_some(out)
}

/// A grey `grad_warp` at work: how it reads, what, along which slopes, and whether a position it read at wasn't finite.
struct GreyWarp<'a> {
    reads: WarpReads,
    t: &'a crate::tex::Grey,
    slopes: &'a Image<[f32; 2]>,
    odd: std::sync::atomic::AtomicBool,
}

impl GreyWarp<'_> {
    /// Pixel `i` (counted row by row) at (`u`, `v`), as [`WarpReads::read`] gives it.
    #[inline]
    fn pixel(&self, i: usize, u: f32, v: f32) -> f32 {
        let (u, v) = self.reads.at(u, v, self.slopes.px.get(i).copied().unwrap_or_default());
        if !(u.is_finite() && v.is_finite()) {
            self.odd.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        self.reads.read(self.t, u, v)
    }

    /// The pixels from `start` on of the row at `v`, whose columns' u are `us`, into `row`.
    fn row(&self, start: usize, v: f32, us: &[f32], row: &mut [f32]) {
        for ((x, o), &u) in row.iter_mut().enumerate().zip(us) {
            *o = self.pixel(start + x, u, v);
        }
    }

    /// [`GreyWarp::row`] with the reads of its pixels worked out already: `plan`, the row's part of a [`WarpPlan`].
    fn planned_row(&self, plan: &[(u32, u16, u16)], start: usize, v: f32, us: &[f32], row: &mut [f32]) {
        let t = self.t;
        for (((x, o), &u), &(k, sx, sy)) in row.iter_mut().enumerate().zip(us).zip(plan) {
            let k = k as usize;
            *o = match (k != PLAN_DONE as usize).then(|| (t.px.get(k..k + 2), t.px.get(k + t.w..k + t.w + 2))) {
                Some((Some(&[a, b]), Some(&[c, d]))) => {
                    stepped_lerp(a, b, c, d, f32::from(sx) / WEIGHT_STEPS as f32, f32::from(sy) / WEIGHT_STEPS as f32)
                }
                _ => self.pixel(start + x, u, v),
            };
        }
    }
}

/// Where each pixel of a grey `grad_warp` reads its input: worked out once for the warps after it that read the same
/// way, as a slope blur's dozens do along one map (measured on a 1024 image, one thread: 8 ns a pixel to 2.5 for each of
/// those; blur_slope's 96 warps 1053 to 343 ms).
pub(crate) struct WarpPlan {
    /// the warp it was worked out for, and the slopes it reads along
    pub(crate) key: WarpPlanKey,
    slopes: Rc<Image<[f32; 2]>>,
    /// for each pixel (counted row by row): the first of the four texels its read takes and its weights across and down
    /// in steps, as [`sample_stepped`] has them when all four are inside the input; [`PLAN_DONE`] where they aren't
    reads: Vec<(u32, u16, u16)>,
    /// whether a position wasn't finite
    odd: bool,
}

/// No first texel: a read not all inside the input.
const PLAN_DONE: u32 = u32::MAX;

/// What makes the reads of two grey warps along the same slopes the same: their intensity and aspect (as bits), and the
/// width, height and number of pixels of their input. Only where both axes repeat.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WarpPlanKey {
    reads: [u32; 3],
    input: [usize; 3],
}

impl WarpPlanKey {
    /// The key of `grad_warp` node `n` reading `t`; `None` when an axis doesn't repeat.
    pub(crate) fn of(n: &Node, t: &crate::tex::Grey) -> Option<WarpPlanKey> {
        let r = WarpReads::of(n);
        (r.tile == [true, true])
            .then_some(WarpPlanKey { reads: [r.k.to_bits(), r.aspect[0].to_bits(), r.aspect[1].to_bits()], input: [t.w, t.h, t.px.len()] })
    }
}

impl WarpPlan {
    /// The reads of `grad_warp` node `n` of an input as `key` has it, along `slopes`, for a result of their size.
    pub(crate) fn new(n: &Node, key: WarpPlanKey, slopes: &Rc<Image<[f32; 2]>>) -> WarpPlan {
        let reads = WarpReads::of(n);
        let [tw, th, len] = key.input;
        let (w, h) = (slopes.w.max(1), slopes.h.max(1));
        let odd = std::sync::atomic::AtomicBool::new(false);
        let _span = prof("grad_warp.plan");
        let mut plan = vec![(PLAN_DONE, 0u16, 0u16); w * h];
        // (the centres `Image::from_fn_at` gives the pixels)
        let us: Vec<f32> = (0..w).map(|x| (x as f32 + 0.5) / w as f32).collect();
        // (pieces of whole rows)
        crate::tex::par_rows(&mut plan, w, |start, chunk| {
            for (r, row) in chunk.chunks_mut(w).enumerate() {
                let v = ((start / w + r) as f32 + 0.5) / h as f32;
                for ((i, p), &u) in (start + r * w..).zip(row).zip(&us) {
                    let (u, v) = reads.at(u, v, slopes.px.get(i).copied().unwrap_or_default());
                    if !(u.is_finite() && v.is_finite()) {
                        odd.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                    let ((x, fx), (y, fy)) = (stepped_axis(u, tw), stepped_axis(v, th));
                    // all four inside, as `sample_stepped` takes them (a weight is a whole number of steps, 0 to 256)
                    let k = (y as usize).wrapping_mul(tw).wrapping_add(x as usize);
                    if x >= 0 && y >= 0 && (x as usize) + 1 < tw && (y as usize) + 1 < th && k + tw + 2 <= len && k < PLAN_DONE as usize {
                        *p = (k as u32, (fx * WEIGHT_STEPS as f32) as u16, (fy * WEIGHT_STEPS as f32) as u16);
                    }
                }
            }
        });
        WarpPlan { key, slopes: slopes.clone(), reads: plan, odd: odd.into_inner() }
    }
}

/// The background colour of a `transform_matrix` node: what it fades to past an edge that doesn't repeat.
pub(crate) fn transform_matrix_bg(n: &Node) -> [f32; 4] {
    let f = |k: &str, d: f32| n.nums.get(k).copied().unwrap_or(d);
    [f("bg_r", 0.0), f("bg_g", 0.0), f("bg_b", 0.0), f("bg_a", 0.0)]
}

fn transform_matrix_coordinates(n: &Node) -> ([f32; 4], [f32; 2]) {
    let value = |name, default| n.nums.get(name).copied().unwrap_or(default);
    let matrix = [value("m00", 1.0), value("m01", 0.0), value("m10", 0.0), value("m11", 1.0)];
    let offset = [value("offset_x", 0.0), value("offset_y", 0.0)];
    (matrix, offset)
}

/// A wrapped bilinear affine transform at the source resolution of a square image.
pub(crate) fn resident_wrapped_color_affine(n: &Node) -> Option<([f32; 4], [f32; 2])> {
    let value = |name, default| n.nums.get(name).copied().unwrap_or(default);
    let (matrix, offset) = transform_matrix_coordinates(n);
    let mip = value("mip", MIP_AUTOMATIC as f32).round() as u32;
    (["tile_x", "tile_y", "filter"].into_iter().all(|key| value(key, 1.0) > 0.5)
        && transform_matrix_bg(n) == [0.0; 4]
        && matrix.into_iter().chain(offset).all(|coordinate| (-16.0..=16.0).contains(&coordinate))
        && transform_mip(mip, matrix) == 0)
        .then_some((matrix, offset))
}

/// How many times a `transform_matrix` doubles each axis when all it does is enlarge `source` to `size` by a power of two:
/// an identity bilinear read at the automatic level, no offset or background, every doubling held in compiled 8- or 16-bit
/// steps (`format`). The doubled image is then read at its own pixel centers, which gives it back unchanged.
pub(crate) fn resident_doublings(n: &Node, source: [usize; 2], size: [usize; 2], format: u32) -> Option<[u32; 2]> {
    let value = |name, default| n.nums.get(name).copied().unwrap_or(default);
    let (matrix, offset) = transform_matrix_coordinates(n);
    if matrix != [1.0, 0.0, 0.0, 1.0]
        || offset != [0.0; 2]
        || value("filter", 1.0) <= 0.5
        || value("mip", MIP_AUTOMATIC as f32).round() as u32 != MIP_AUTOMATIC
        || transform_matrix_bg(n) != [0.0; 4]
        || !matches!(format, COMPILED_8_BIT | COMPILED_16_BIT)
        || value("ofmt", 0.0).round() as u32 != format
    {
        return None;
    }
    let doublings =
        |from: usize, to: usize| (from >= 1 && to.is_multiple_of(from) && (to / from).is_power_of_two()).then(|| (to / from).trailing_zeros());
    let steps = [doublings(source[0], size[0])?, doublings(source[1], size[1])?];
    (steps != [0, 0]).then_some(steps)
}

/// On each non-repeating axis the extreme output centers must have full coverage.
fn affine_covers_image(matrix: [f32; 4], offset: [f32; 2], size: [usize; 2], tile: [bool; 2], fade: Option<[usize; 2]>) -> bool {
    let [m00, m01, m10, m11] = matrix;
    let [x, y] = size.map(|axis| 0.5 / axis as f32);
    [x, 1.0 - x].into_iter().all(|x| {
        [y, 1.0 - y].into_iter().all(|y| {
            let [x, y] = [x - 0.5, y - 0.5];
            let uv = [m00 * x + m10 * y + 0.5 + offset[0], m01 * x + m11 * y + 0.5 + offset[1]];
            uv.into_iter().zip(tile).zip(fade.unwrap_or_default()).all(|((coord, repeats), pixels)| {
                repeats || if fade.is_some() { coord.min(1.0 - coord) * pixels as f32 + 0.5 >= 1.0 } else { (0.0..1.0).contains(&coord) }
            })
        })
    })
}

/// The alpha a `transform_matrix` gives a grey image of alpha `alpha` (1 or +0), when its result is grey with one alpha
/// of 1 or +0 bit for bit: its background is grey, and the alpha it computes is the same everywhere. A bilinear read
/// gives `bg + (alpha - bg) * k` for the coverage `k` (always 1 where both axes repeat), a nearest one `alpha`, or `bg`
/// past an edge that doesn't repeat.
pub(crate) fn transform_grey_alpha(n: &Node, alpha: f32) -> Option<f32> {
    let f = |k: &str, d: f32| n.nums.get(k).copied().unwrap_or(d);
    let bg = transform_matrix_bg(n);
    let (tx, ty, bilinear) = (f("tile_x", 1.0) > 0.5, f("tile_y", 1.0) > 0.5, f("filter", 1.0) > 0.5);
    if bg[0].to_bits() != bg[1].to_bits() || bg[1].to_bits() != bg[2].to_bits() {
        return None;
    }
    let out = if tx && ty {
        if bilinear { bg[3] + (alpha - bg[3]) * 1.0 } else { alpha }
    } else if bg[3].to_bits() == alpha.to_bits() {
        alpha
    } else {
        return None;
    };
    crate::tex::grey_alpha_ok(out).then_some(out)
}

/// A `transform_matrix` node on an image of pixels `P` (RGBA, or grey when [`transform_keeps_grey`]), `bg` its background.
pub(crate) fn transform_matrix<P: Pixel, E: crate::tex::Emit<P>>(n: &Node, t: &Image<P>, size: [usize; 2], bg: P, out: E) -> E::Out {
    let f = |k: &str, d: f32| n.nums.get(k).copied().unwrap_or(d);
    let (m, [ox, oy]) = transform_matrix_coordinates(n);
    let (tx, ty) = (f("tile_x", 1.0) > 0.5, f("tile_y", 1.0) > 0.5);
    let (bilinear, mip) = (f("filter", 1.0) > 0.5, f("mip", MIP_AUTOMATIC as f32).round() as u32);
    let [w, h] = size;
    // a size that changes unequally per axis: each axis reduces on its own by box, where one pyramid level for both would blur the axis
    // that keeps its size (measured: 0.002 at most on 38 of 38 such nodes, ours 0.44 to 2)
    let per_axis;
    let t = if bilinear && mip >= MIP_AUTOMATIC_TOO && ox == 0.0 && oy == 0.0 && is_axis_swap(m) {
        let (tw, th) = if m[0] == 0.0 { (h, w) } else { (w, h) };
        if (t.w > tw || t.h > th) && t.w * th != t.h * tw {
            let _span = prof("transform_matrix.per_axis");
            per_axis = reduced_per_axis(t, tw, th);
            &per_axis
        } else {
            t
        }
    } else {
        t
    };
    // a transform that changes nothing but the size enlarges by doubling, not with one bilinear read; with nearest
    // filtering it just repeats pixels (measured: mean 0.00 on every enlarging filter=0 node, about 30 with doubling)
    let doubled;
    let t = if bilinear && mip == MIP_AUTOMATIC && ox == 0.0 && oy == 0.0 && (t.w < w || t.h < h) && is_axis_swap(m) {
        let (w, h) = if m[0] == 0.0 { (h, w) } else { (w, h) };
        let _span = prof("transform_matrix.doubling");
        doubled = doubled_to(t, w, h, tx, ty, f("ofmt", 0.0).round() as u32);
        &doubled
    } else {
        t
    };
    // the pyramid goes by input pixels per output pixel, and the input can have another size than the result
    let (iw, ih, ow, oh) = (t.w as f32, t.h as f32, w.max(1) as f32, h.max(1) as f32);
    let scaled = [m[0] * iw / ow, m[1] * ih / ow, m[2] * iw / oh, m[3] * ih / oh];
    let level = transform_mip(mip, scaled);
    let reduced = {
        let _span = prof("transform_matrix.pyramid");
        crate::patterns::mip_of(t, level)
    };
    let s = reduced.as_ref().unwrap_or(t);
    let _span = prof("transform_matrix.reads");
    // a level chosen by the node itself fades out at a non-repeating edge over one of its own pixels, not one of the result's
    // (measured: an 8 x 8 white squeezed by 3 at level 3, rows 1/16, 7/16, 13/16 as a 1 x 1 level read bilinearly over black gives)
    // when the transform reduces (grunge_scratches_rough's node 71 too); one that enlarges keeps the result's pixel
    // (baked_lighting_material's 8 x 8 enlarged to 512 at level 1: 5.7 steps from the reference renderer with the level's pixel, 0.11
    // with the result's)
    let reduces = math::hypot(scaled[0], scaled[1]).max(math::hypot(scaled[2], scaled[3])) > 1.0;
    let fade = if mip < MIP_AUTOMATIC_TOO && level > 0 && reduces { [0, 0] } else { [w, h] };
    // no rotation nor shear: a column reads across at the same place in every row and a row down at the same place in
    // every column (the other axis's term is a zero, whose sign the 0.5 after it drops), so each axis is worked out
    // once for each column and row instead of for each pixel
    let by_axis = bilinear && m[1] == 0.0 && m[2] == 0.0;
    #[cfg(test)]
    let by_axis = by_axis && !transform_rows_tests::BY_PIXEL.with(std::cell::Cell::get);
    if by_axis {
        let cw = w.max(1);
        let columns: Vec<BilinearAxis> = (0..cw)
            .map(|c| {
                let u = (c as f32 + 0.5) / cw as f32;
                BilinearAxis::of(m[0] * (u - 0.5) + 0.5 + ox, s.w, fade[0], tx)
            })
            .collect();
        return out.emit_rows(w, h, |v, row| {
            let y = BilinearAxis::of(m[3] * (v - 0.5) + 0.5 + oy, s.h, fade[1], ty);
            for (p, &x) in row.iter_mut().zip(&columns) {
                *p = sample_bilinear_from(s, x, y, bg);
            }
        });
    }
    out.emit(w, h, |u, v| {
        let (x, y) = (u - 0.5, v - 0.5);
        let (su, sv) = (m[0] * x + m[2] * y + 0.5 + ox, m[1] * x + m[3] * y + 0.5 + oy);
        if bilinear { sample_bilinear(s, su, sv, tx, ty, bg, fade) } else { sample_nearest(s, su, sv, tx, ty, bg) }
    })
}

/// A `levels_mid` node's settings per channel (low, high, mid, out low, out high for r, g, b, a), and whether it holds
/// floats.
fn levels_params(n: &Node) -> ([[f32; 5]; 4], bool) {
    let f = |k: &str, d: f32| n.nums.get(k).copied().unwrap_or(d);
    let ch = |k: &str, c: &str, d: f32| n.nums.get(&format!("{k}_{c}")).copied().unwrap_or_else(|| f(k, d));
    let params: [[f32; 5]; 4] =
        ["r", "g", "b", "a"].map(|c| [ch("low", c, 0.0), ch("high", c, 1.0), ch("mid", c, 0.5), ch("out_low", c, 0.0), ch("out_high", c, 1.0)]);
    // a node holding floats keeps output bounds outside 0..1 (measured: bandage #46 and fabric_tear #167, single floats with
    // bounds -0.15..0.15 and -0.2..0.2, go below zero: mean 9.8 and 19.5 to 0); integer nodes limit them first
    let float = !matches!(n.nums.get("ofmt").map(|v| v.round() as u32), Some(COMPILED_8_BIT | COMPILED_16_BIT));
    (params, float)
}

/// `levels_mid` on a grey image, when its result is grey: the same settings for red, green and blue, and an alpha that
/// comes out 1 or +0. The result and its alpha.
pub(crate) fn levels_mid_grey(n: &Node, t: crate::tex::GreyIn, steps: Option<&crate::tex::Steps>) -> Option<crate::tex::GreyOut> {
    use crate::tex::Texels;
    let (params, float) = levels_params(n);
    let level = move |v: f32, q: &[f32; 5]| if float { levels_value_unbounded(v, q) } else { levels_value(v, q) };
    let [r, g, b, a] = params;
    let same = |x: &[f32; 5], y: &[f32; 5]| x.iter().zip(y).all(|(x, y)| x.to_bits() == y.to_bits());
    if !same(&r, &g) || !same(&g, &b) {
        return None;
    }
    let alpha = level(t.alpha(), &a);
    if !crate::tex::grey_alpha_ok(alpha) {
        return None;
    }
    let (w, h) = (t.width(), t.height());
    match t {
        // a value held in steps is one of few: each step's level once, read for every pixel (the same function of the
        // same value, so the same bits)
        crate::tex::GreyIn::Q(q) if q.px.len() >= STEP_TABLE_READS * (step_count(q.div)) => {
            let div = q.div;
            #[cfg(test)]
            STEP_TABLES.with(|n| n.set(n.get() + 1));
            let table = step_table(div, |v| level(v, &r));
            let of = |k: u16| table.get(usize::from(k)).copied().unwrap_or_else(|| level(f32::from(k) / div, &r));
            crate::tex::fill_grey_one_alpha(w, h, alpha, |i, out| out.iter_mut().enumerate().for_each(|(j, v)| *v = of(get(&q.px, i + j))), steps)
        }
        _ => crate::tex::fill_grey_one_alpha(
            w,
            h,
            alpha,
            |i, out| {
                t.texels_into(i, out);
                out.iter_mut().for_each(|v| *v = level(*v, &r));
            },
            steps,
        ),
    }
}

#[cfg(test)]
thread_local! {
    /// functions of grey values held in steps worked out once per step ([`step_table`])
    pub(crate) static STEP_TABLES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// How many pixels per step a grey image held in steps has at least for a function of its values to be worked out once
/// per step ([`step_table`]) rather than once per pixel.
const STEP_TABLE_READS: usize = 4;

/// The steps `0..=div` a value held in steps of `1 / div` can be (as many as a `u16` holds at most).
fn step_count(div: f32) -> usize {
    div.clamp(0.0, f32::from(u16::MAX)) as usize + 1
}

/// `f` of each step `k as f32 / div` in [`step_count`], worked out over the cores.
fn step_table(div: f32, f: impl Fn(f32) -> f32 + Sync) -> Vec<f32> {
    let mut table = vec![0.0f32; step_count(div)];
    crate::par::for_each_run_mut(&mut table, 1 << 12, |first, run| {
        for (k, v) in (first..).zip(run.iter_mut()) {
            *v = f(f32::from(u16::try_from(k).unwrap_or(u16::MAX)) / div);
        }
    });
    table
}

/// Exact output steps for every input step of a packed grey levels node.
pub(crate) fn levels_mid_curve(n: &Node, div: f32, alpha: f32, steps: &crate::tex::Steps) -> Option<(Vec<u16>, f32)> {
    let ([r, g, b, a], float) = levels_params(n);
    if !matches!(div, 255.0 | 65535.0)
        || r.map(f32::to_bits) != g.map(f32::to_bits)
        || r.map(f32::to_bits) != b.map(f32::to_bits)
        || ![r, a].iter().flatten().all(|value| value.is_finite())
    {
        return None;
    }
    let level = if float { levels_value_unbounded } else { levels_value };
    let alpha = level(alpha, &a);
    if !crate::tex::grey_alpha_ok(alpha) {
        return None;
    }
    let curve = (0..=div as u16).map(|i| steps.step(level(f32::from(i) / div, &r))).collect::<Option<_>>()?;
    Some((curve, alpha))
}

/// A matrix that only flips or swaps the axes.
fn is_axis_swap(m: [f32; 4]) -> bool {
    let unit = |a: f32, b: f32| (a.abs() == 1.0 && b == 0.0) || (a == 0.0 && b.abs() == 1.0);
    unit(m[0], m[1]) && unit(m[2], m[3]) && (m[0] == 0.0) == (m[3] == 0.0)
}

/// Halved along each axis longer than the size, an axis on its own, every pass held in 16-bit steps as a pyramid's level is
/// (measurement "What nodes hold and how they read": pyramid levels hold 16-bit steps per pass, P).
fn reduced_per_axis<P: Pixel>(t: &Image<P>, w: usize, h: usize) -> Image<P> {
    let mut o = t.clone();
    while o.w / 2 >= w.max(1) || o.h / 2 >= h.max(1) {
        let (nw, nh) = (if o.w / 2 >= w.max(1) { o.w / 2 } else { o.w }, if o.h / 2 >= h.max(1) { o.h / 2 } else { o.h });
        let mut n = Image::solid(nw, nh, P::NONE);
        let (fx, fy) = (o.w / nw, o.h / nh);
        for y in 0..nh {
            for x in 0..nw {
                let mut s = [0.0f64; 4];
                for j in 0..fy {
                    for i in 0..fx {
                        let p = o.px_at((y * fy + j) * o.w + x * fx + i);
                        s.iter_mut().enumerate().take(P::CH).for_each(|(c, a)| *a += f64::from(p.ch(c)));
                    }
                }
                n.set_px(y * nw + x, P::from_ch(|c| ((get(&s, c) / (fx * fy) as f64 * STEPS_16 + 0.5).floor() / STEPS_16) as f32));
            }
        }
        o = n;
    }
    o
}

/// Enlarged by doubling until it reaches the size: every new pixel 3/4 of the nearer pixel and 1/4 of the next. Measured:
/// exact to 0.002 of an 8-bit step, where a single bilinear read of a 32 times larger image is 5 steps off on average.
fn doubled_to<P: Pixel>(t: &Image<P>, w: usize, h: usize, tx: bool, ty: bool, format: u32) -> Image<P> {
    // each doubling is a read of its own, held in the node's format: each value as it is made
    match format {
        // (a read rounded to 16 bits keeps its step through the format: the same value, for every f32 as
        // `tex::fast_path_tests` checks)
        COMPILED_16_BIT => doubled_held(t, w, h, tx, ty, |c| f32::from(crate::ops::read_rounded_16bit_step(c)) / STEPS_16 as f32),
        COMPILED_8_BIT => doubled_held(t, w, h, tx, ty, |c| crate::ops::format_value(crate::ops::read_rounded(c), COMPILED_8_BIT)),
        _ => doubled_held(t, w, h, tx, ty, |c| c),
    }
}

/// [`doubled_to`] with each doubling's values through `hold`.
fn doubled_held<P: Pixel>(t: &Image<P>, w: usize, h: usize, tx: bool, ty: bool, hold: impl Fn(f32) -> f32 + Sync + Copy) -> Image<P> {
    let mut o = t.clone();
    while o.w < w || o.h < h {
        o = match (o.w < w, o.h < h) {
            (true, true) => double_rows(&double_columns(&o, tx, |c| c), ty, hold),
            (true, false) => double_columns(&o, tx, hold),
            (false, _) => double_rows(&o, ty, hold),
        };
    }
    o
}

/// Twice the columns: [`double_rows`] across, without transposing the image there and back (the same values), each
/// value through `hold`.
fn double_columns<P: Pixel>(t: &Image<P>, wrap: bool, hold: impl Fn(f32) -> f32 + Sync) -> Image<P> {
    let (w, h) = (t.w, t.h);
    let mut o = Image::solid(2 * w, h, P::NONE);
    if w == 0 {
        return o;
    }
    // (runs of whole rows)
    crate::par::for_each_run_mut(&mut o.px, 2 * w * 16, |start, chunk| {
        for (r, out) in chunk.chunks_mut(2 * w).enumerate() {
            let y = start / (2 * w) + r;
            let row = t.px.get(y * w..y * w + w).unwrap_or_default();
            let at = |x: usize| row.get(x).copied().unwrap_or(P::NONE);
            for (x, [l, r]) in out.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let left = if x > 0 {
                    x - 1
                } else if wrap {
                    w - 1
                } else {
                    0
                };
                let right = if x + 1 < w {
                    x + 1
                } else if wrap {
                    0
                } else {
                    w - 1
                };
                let a = at(x);
                *l = a.zip(at(left), |a, b| hold(DOUBLING_NEAR * a + DOUBLING_FAR * b));
                *r = a.zip(at(right), |a, b| hold(DOUBLING_NEAR * a + DOUBLING_FAR * b));
            }
        }
    });
    o
}

/// Twice the rows, each value through `hold`.
fn double_rows<P: Pixel>(t: &Image<P>, wrap: bool, hold: impl Fn(f32) -> f32 + Sync) -> Image<P> {
    let (w, h) = (t.w, t.h);
    let mut o = Image::solid(w, 2 * h, P::NONE);
    if w == 0 || h == 0 {
        return o;
    }
    // (runs of whole rows)
    crate::tex::par_rows(&mut o.px, w, |start, chunk| {
        for (r, out) in chunk.chunks_mut(w).enumerate() {
            let row = start / w + r;
            let (y, up) = (row / 2, row % 2 == 0);
            let next = match (up, wrap) {
                (true, true) => y.checked_sub(1).unwrap_or(h - 1),
                (true, false) => y.saturating_sub(1),
                (false, true) => {
                    if y + 1 < h {
                        y + 1
                    } else {
                        0
                    }
                }
                (false, false) => (y + 1).min(h - 1),
            };
            let near = t.px.get(y * w..y * w + w).unwrap_or_default();
            let far = t.px.get(next * w..next * w + w).unwrap_or_default();
            for ((d, &a), &b) in out.iter_mut().zip(near).zip(far) {
                *d = a.zip(b, |a, b| hold(DOUBLING_NEAR * a + DOUBLING_FAR * b));
            }
        }
    });
    o
}

/// The pyramid level a transform reads: `mip` itself, or for 31 the rounded log2 of how many input pixels one output
/// pixel spans along the longer axis of the matrix (given here in input pixels per output pixel).
fn transform_mip(mip: u32, m: [f32; 4]) -> u32 {
    // 31 goes by the scale, and so does 30 (measured)
    if mip < MIP_AUTOMATIC_TOO {
        return mip;
    }
    crate::patterns::mip_level(math::hypot(m[0], m[1]).max(math::hypot(m[2], m[3])))
}

/// A pixel of `t`; on an axis that does not repeat, `bg` outside the image.
fn border_px<P: Pixel>(t: &Image<P>, x: i64, y: i64, tx: bool, ty: bool, bg: P) -> P {
    if (!tx && !(0..t.w as i64).contains(&x)) || (!ty && !(0..t.h as i64).contains(&y)) {
        return bg;
    }
    t.at(x, y)
}

fn sample_nearest<P: Pixel>(t: &Image<P>, u: f32, v: f32, tx: bool, ty: bool, bg: P) -> P {
    border_px(t, (u * t.w as f32).floor() as i64, (v * t.h as f32).floor() as i64, tx, ty, bg)
}

/// A bilinear read. On an axis that does not repeat the colour keeps its edge value and fades to `bg` across the edge,
/// over one pixel of the input, or of the result when the input is smaller than the result (measured: at the same size
/// the edge pixels mix with `bg`, while a 16 pixel wide input enlarged to 512 doesn't fade over a whole input pixel).
fn sample_bilinear<P: Pixel>(t: &Image<P>, u: f32, v: f32, tx: bool, ty: bool, bg: P, result: [usize; 2]) -> P {
    let (su, cx) = bilinear_axis(u, t.w, result[0], tx);
    let (sv, cy) = bilinear_axis(v, t.h, result[1], ty);
    let c = sample_stepped(t, su, sv);
    let k = cx * cy;
    bg.zip(c, |bg, c| bg + (c - bg) * k)
}

/// Where a [`sample_bilinear`] reads along one axis of `n` input pixels for coordinate `a`, and how much of the colour
/// there it keeps: all where the axis repeats, else less across its edge.
#[inline(always)]
fn bilinear_axis(a: f32, n: usize, out: usize, wrap: bool) -> (f32, f32) {
    if wrap {
        return (a, 1.0);
    }
    let half = 0.5 / n as f32;
    (a.clamp(half, 1.0 - half), (a.min(1.0 - a) * n.max(out) as f32 + 0.5).clamp(0.0, 1.0))
}

/// One axis of [`sample_bilinear`] worked out for a whole column or row of the result: the input pixel its read starts
/// from, its weight and the colour it keeps.
#[derive(Clone, Copy)]
struct BilinearAxis {
    at: i64,
    weight: f32,
    keeps: f32,
}

impl BilinearAxis {
    #[inline(always)]
    fn of(a: f32, n: usize, out: usize, wrap: bool) -> BilinearAxis {
        let (a, keeps) = bilinear_axis(a, n, out, wrap);
        let (at, weight) = stepped_axis(a, n);
        BilinearAxis { at, weight, keeps }
    }
}

/// [`sample_bilinear`] with each axis worked out before ([`BilinearAxis::of`]): the same bits.
#[inline(always)]
fn sample_bilinear_from<P: Pixel>(t: &Image<P>, x: BilinearAxis, y: BilinearAxis, bg: P) -> P {
    let c = stepped_from(t, x.at, y.at, x.weight, y.weight);
    let k = x.keeps * y.keeps;
    bg.zip(c, |bg, c| bg + (c - bg) * k)
}

/// A bilinear read with the weights in steps of 1/256, as texture hardware has them. Wrapped. Measurement "Transforms" and "What
/// nodes hold and how they read"; the rule table `bilinear_read.tsv`.
pub(crate) fn sample_stepped<P: Pixel>(t: &Image<P>, u: f32, v: f32) -> P {
    let (i, j, fx, fy) = stepped_weights(t, u, v);
    stepped_from(t, i, j, fx, fy)
}

/// [`sample_stepped`] from pixel (`i`, `j`) with weights `fx` across and `fy` down, as [`stepped_weights`] gives them.
#[inline(always)]
fn stepped_from<P: Pixel>(t: &Image<P>, i: i64, j: i64, fx: f32, fy: f32) -> P {
    // all four pixels inside, as nearly every read is: two runs of two, no wrap to work out for each
    if i >= 0 && j >= 0 && (i as usize) + 1 < t.w && (j as usize) + 1 < t.h {
        let k = j as usize * t.w + i as usize;
        if let (Some(&[a, b]), Some(&[c, d])) = (t.px.get(k..k + 2), t.px.get(k + t.w..k + t.w + 2)) {
            return stepped_lerp(a, b, c, d, fx, fy);
        }
    }
    let (i1, j1) = (i.wrapping_add(1), j.wrapping_add(1));
    stepped_lerp(t.at(i, j), t.at(i1, j), t.at(i, j1), t.at(i1, j1), fx, fy)
}

/// [`sample_stepped`] with transparent black past the image's edges instead of its wrap: how a fx-map reads an image pattern
/// (measured: instances of a pixel or so, stitches' strips and plastic_grip's dots, came out a half to a third as bright as a
/// wrapped read gives, mean 51 and 35 off; with the edge fading to black 0.17 and 0.12, 100% within one step).
pub(crate) fn sample_stepped_bordered(t: &Tex, u: f32, v: f32) -> [f32; 4] {
    sample_stepped_bordered_as(t, u, v, |p| p)
}

/// [`sample_stepped_bordered`] of what `take` keeps of each pixel, such as one channel of it for a grey read: the same
/// operations on what it keeps, so the same bits.
#[inline]
pub(crate) fn sample_stepped_bordered_as<P: Pixel>(t: &Tex, u: f32, v: f32, take: impl Fn([f32; 4]) -> P) -> P {
    let (i, j, fx, fy) = stepped_weights(t, u, v);
    // all four pixels inside, as nearly every read is: two runs of two
    if i >= 0 && j >= 0 && (i as usize) + 1 < t.w && (j as usize) + 1 < t.h {
        let k = j as usize * t.w + i as usize;
        if let (Some(&[a, b]), Some(&[c, d])) = (t.px.get(k..k + 2), t.px.get(k + t.w..k + t.w + 2)) {
            return stepped_lerp(take(a), take(b), take(c), take(d), fx, fy);
        }
    }
    let (w, h) = (t.w as i64, t.h as i64);
    let at = |i: i64, j: i64| take(if (0..w).contains(&i) && (0..h).contains(&j) { t.px_at((j * w + i) as usize) } else { [0.0; 4] });
    let (i1, j1) = (i.wrapping_add(1), j.wrapping_add(1));
    stepped_lerp(at(i, j), at(i1, j), at(i, j1), at(i1, j1), fx, fy)
}

/// The first of the two texels a stepped bilinear read at `a` takes along an axis of `n` (the pixel [`stepped_weights`] starts
/// from).
#[inline]
pub(crate) fn stepped_texel(a: f32, n: usize) -> i64 {
    stepped_axis(a, n).0
}

/// The top-left pixel a stepped bilinear read at (`u`, `v`) starts from, and its weights across and down.
#[inline(always)]
fn stepped_weights<P: Pixel>(t: &Image<P>, u: f32, v: f32) -> (i64, i64, f32, f32) {
    let (i, fx) = stepped_axis(u, t.w);
    let (j, fy) = stepped_axis(v, t.h);
    (i, j, fx, fy)
}

/// [`stepped_weights`] along an axis of `n` pixels: the pixel a read at `a` starts from, and how far past its centre the
/// read is, rounded half up to a step.
#[inline(always)]
fn stepped_axis(a: f32, n: usize) -> (i64, f32) {
    const _: () = assert!(WEIGHT_STEPS == 256.0);
    // in half steps from the first centre, and one: 512 (a n - 1/2) + 1, exact (a float's 24 bits times a size and 512).
    // Its floor `f` gives both at once: the pixel is floor((f - 1) / 512) and the position rounded half up to a step
    // floor(f / 2), so the weight is that less the steps of the pixels before it (256 when it rounds up to the next one)
    let y = f64::from(a) * (n as f64 * 512.0) - 255.0;
    // below 2^51 in size, adding 1.5 * 2^52 rounds it to a whole number, the nearest (an even one at a tie, as the
    // sum's last bit then is), and leaves that number in the sum's low bits: its floor without a conversion to an
    // integer and back (measured: a quarter less time for a pixel's two axes)
    const ROUNDER: f64 = 6_755_399_441_055_744.0;
    if y.abs() < 2_251_799_813_685_248.0 {
        let s = y + ROUNDER;
        let f = (s.to_bits() as i64 - ROUNDER.to_bits() as i64) - i64::from(s - ROUNDER > y);
        let i = (f - 1) >> 9;
        return (i, ((f >> 1) - (i << 8)) as f32 / 256.0);
    }
    let x = f64::from(a) * n as f64 - 0.5;
    let x0 = crate::tex::floor64(x);
    // round() without a libm call: from 0.5 on, adding a half is exact or can't cross an integer, so the floor of it is
    // the rounding; below that (and anything odd) round() itself
    let s = (x - x0) * WEIGHT_STEPS;
    let r = if (0.5..WEIGHT_STEPS).contains(&s) { crate::tex::floor64(s + 0.5) } else { s.round() };
    // (an infinite coordinate saturates to the end of the range: the next pixel wraps round, as release builds always did)
    (x0 as i64, (r / WEIGHT_STEPS) as f32)
}

#[inline(always)]
fn stepped_lerp<P: Pixel>(a: P, b: P, c: P, d: P, fx: f32, fy: f32) -> P {
    let (top, bottom) = (a.zip(b, |a, b| a + (b - a) * fx), c.zip(d, |c, d| c + (d - c) * fx));
    top.zip(bottom, |top, bottom| top + (bottom - top) * fy)
}

/// Each row averaged over a box reaching `r` pixels from every pixel's centre, on the row as a stepped function; beyond
/// the ends the row repeats or keeps its edge value.
/// A blur on a node holding 8 or 16 bits or half floats: across, rounded to that, then down.
fn held_blur<P: Pixel>(t: &Image<P>, rx: f32, ry: f32, tx: bool, ty: bool, format: u32) -> Image<P> {
    let mut across = compiled_box_axis(t, rx, tx, format);
    crate::ops::apply_format(&mut across, format);
    transposed(&compiled_box_axis(&transposed(&across), ry, ty, format))
}

/// A box along rows as compiled graphs compute it on an 8- or 16-bit node. Measured at 16 bits (`scripts/blur16w.py`, impulses and a rich
/// image; 100% of pixels exact to width 7, 86 to 98% to width 41, the rest one 16-bit step off):
/// - reads are bilinear with the weight in steps of 1/256, rounded to a 16-bit step, half up;
/// - to width 5: the centre, and on each side one read of the two pixels there, weighted by what they cover;
/// - wider: one end of the window is read alone, the other as a read like those, and what's between comes from a pyramid of the row: each
///   level the pairs of the one before, aligned, held in the node's format (16 bits: half up). Two texels of a level that don't make up
///   one of the next are read together without rounding. Of an odd number the one that doesn't line up goes alone: the first if it's odd, else the last.
///
/// The result is the sum over the width, unrounded; the node's format rounds it. Other formats and rows that don't tile keep [`box_axis`].
/// Measurement "What nodes hold and how they read" ("Box blur along an axis on an integer node"); the rule table `box_blur_plan.tsv`.
pub(crate) fn compiled_box_axis<P: Pixel>(t: &Image<P>, r: f32, wrap: bool, format: u32) -> Image<P> {
    let r = f64::from(r.abs());
    if r <= 0.5 {
        return t.clone();
    }
    let h = (r - 0.5).ceil() as i64;
    let edge = r - (h as f64 - 0.5);
    // (saturating: a box past 2^62 pixels is wider than any row, not a negative width that sums for ever)
    let n = h.saturating_mul(2).saturating_add(1);
    if !wrap || !matches!(format, COMPILED_8_BIT | COMPILED_16_BIT) || !t.w.is_power_of_two() || n >= t.w as i64 {
        return box_axis(t, r as f32, wrap);
    }
    let w = t.w;
    let hold = move |v: f64| -> f64 {
        if format == COMPILED_16_BIT {
            crate::tex::floor64(v) + if v - crate::tex::trunc64(v) >= 0.5 { 1.0 } else { 0.0 }
        } else {
            f64::from(crate::ops::compiled_8bit((v / STEPS_16) as f32)) * STEPS_16
        }
    };
    // the second pixel's weight in a read of an inner pixel and the window's end
    let far = ((edge / (1.0 + edge) * WEIGHT_STEPS).round()) / WEIGHT_STEPS;
    let top = if n > SHORT_BOX_WIDTH { math::log2((n - 1) as f64).ceil() as usize - 1 } else { 0 };
    let mut out = t.clone();
    crate::tex::par_rows(&mut out.px, w, |start, chunk| {
        // (the chunks are whole rows from row `start / w` on)
        for (dst, row) in chunk.chunks_mut(w).zip(t.px.chunks(w.max(1)).skip(start / w.max(1))) {
            for ch in 0..P::CH {
                // (a whole step in single precision comes back up to 0.004 off it)
                let units = |v: f32| {
                    let u = f64::from(v) * STEPS_16;
                    if (u - u.round()).abs() < WHOLE_STEP_SLACK { u.round() } else { u }
                };
                let mut levels: Vec<Vec<f64>> = vec![row.iter().map(|p| units(p.ch(ch))).collect()];
                for l in 0..top {
                    let Some(below) = levels.get(l) else { break };
                    if below.len() < 2 {
                        break;
                    }
                    // (a level of odd length has no pair for its last texel: it is left out)
                    let next = below.as_chunks::<2>().0.iter().map(|[a, b]| hold((a + b) / 2.0)).collect();
                    levels.push(next);
                }
                let base = levels.first().map_or(&[][..], Vec::as_slice);
                // (a row of a power of two pixels, which the guard above makes sure of: the wrap is a mask, also of a negative x)
                let mask = w as i64 - 1;
                let at = |x: i64| get(base, (x & mask) as usize);
                let read = |near: i64, end: i64| crate::tex::floor64((1.0 - far) * at(near) + far * at(end) + 0.5);
                for (x, d) in dst.iter_mut().enumerate() {
                    let x = x as i64;
                    let sum = if n == 3 {
                        at(x) + edge * (at(x - 1) + at(x + 1))
                    } else if n == SHORT_BOX_WIDTH {
                        at(x) + (1.0 + edge) * (read(x - 1, x - 2) + read(x + 1, x + 2))
                    } else {
                        let (s, e) = (x - h, x + h);
                        // what's left after the end read alone lines up with the pairs
                        if s.rem_euclid(2) == 1 {
                            edge * at(s) + (1.0 + edge) * read(e - 1, e) + pyramid_sum(&levels, (s + 1).div_euclid(2), (e - 2).div_euclid(2), 1, top)
                        } else {
                            edge * at(e) + (1.0 + edge) * read(s + 1, s) + pyramid_sum(&levels, (s + 2).div_euclid(2), (e - 1).div_euclid(2), 1, top)
                        }
                    };
                    let mean = sum / (2.0 * r);
                    // to 16 bits here, in double precision: single precision moves values across the rounding
                    let held = if format == COMPILED_16_BIT {
                        crate::tex::floor64(
                            (STEPS_16 * crate::tex::floor64(mean / STEPS_16 * FINE_16 as f64) + FINE_16_TIE_DOWN as f64) / FINE_16 as f64,
                        )
                    } else {
                        mean
                    };
                    let v = (held / STEPS_16) as f32;
                    *d = P::from_ch(|c| if c == ch { v } else { d.ch(c) });
                }
            }
        }
    });
    out
}

/// The sum over texels `s..=e` of level `l` of a row's pyramid, in pixels of the row. See [`compiled_box_axis`].
fn pyramid_sum(levels: &[Vec<f64>], s: i64, e: i64, l: usize, top: usize) -> f64 {
    let n = e - s + 1;
    if n <= 0 {
        return 0.0;
    }
    let weight = (1u64 << l) as f64;
    let level = levels.get(l).map_or(&[][..], Vec::as_slice);
    // (the levels' lengths are powers of two: the wrap is a mask, else the remainder)
    let len = level.len() as i64;
    let at = |i: i64| get(level, if len > 0 && len & (len - 1) == 0 { i & (len - 1) } else { i.rem_euclid(len.max(1)) } as usize);
    if n == 1 {
        return weight * at(s);
    }
    if l >= top || l + 1 >= levels.len() {
        return weight * (s..=e).map(at).sum::<f64>();
    }
    if n == 2 && s.rem_euclid(2) == 1 {
        return weight * (at(s) + at(e));
    }
    if n % 2 == 1 {
        return if s.rem_euclid(2) == 1 {
            weight * at(s) + pyramid_sum(levels, s + 1, e, l, top)
        } else {
            weight * at(e) + pyramid_sum(levels, s, e - 1, l, top)
        };
    }
    if s.rem_euclid(2) == 0 {
        return pyramid_sum(levels, s.div_euclid(2), (e - 1).div_euclid(2), l + 1, top);
    }
    weight * (at(s) + at(e)) + pyramid_sum(levels, (s + 1).div_euclid(2), (e - 2).div_euclid(2), l + 1, top)
}

fn box_axis<P: Pixel>(t: &Image<P>, r: f32, wrap: bool) -> Image<P> {
    let (w, r) = (t.w, f64::from(r.abs()));
    if r <= 0.5 {
        return t.clone();
    }
    let mut out = t.clone();
    crate::tex::par_rows(&mut out.px, w, |start, chunk| {
        let mut cum = vec![[0.0f64; 4]; w + 1];
        // (the chunks are whole rows from row `start / w` on)
        for (dst, row) in chunk.chunks_mut(w).zip(t.px.chunks(w.max(1)).skip(start / w.max(1))) {
            for (x, p) in row.iter().enumerate() {
                let before = get(&cum, x);
                if let Some(next) = cum.get_mut(x + 1) {
                    *next = std::array::from_fn(|c| get(&before, c) + f64::from(p.ch(c)));
                }
            }
            let total = get(&cum, w);
            let n = w as f64;
            // the integral of the row up to position x
            let integral = |x: f64, c: usize| -> f64 {
                let (cycles, x, whole) = if wrap {
                    let k = (x / n).floor();
                    (k, x - k * n, 0.0)
                } else if x < 0.0 {
                    return f64::from(row.first().map_or(0.0, |p| p.ch(c))) * x;
                } else if x >= n {
                    return get(&total, c) + f64::from(row.get(w.saturating_sub(1)).map_or(0.0, |p| p.ch(c))) * (x - n);
                } else {
                    (0.0, x, 0.0)
                };
                let i = (x.floor() as usize).min(w.saturating_sub(1));
                whole + cycles * get(&total, c) + get(&get(&cum, i), c) + f64::from(row.get(i).map_or(0.0, |p| p.ch(c))) * (x - i as f64)
            };
            for (x, d) in dst.iter_mut().enumerate() {
                let centre = x as f64 + 0.5;
                *d = P::from_ch(|c| ((integral(centre + r, c) - integral(centre - r, c)) / (2.0 * r)) as f32);
            }
        }
    });
    out
}

/// A profile span of `name` when profiling is on (see `crate::profile`); nothing otherwise.
fn prof(name: &str) -> Option<crate::profile::Span> {
    crate::profile::enabled().then(|| crate::profile::span(name))
}

/// Rows of the input [`transposed`] reads at a time across a run's columns: the lines read stay in the first level cache
/// while each column takes its pixel from them. (2048 square, one thread: 20.6 ms a column at a time, 6.9 ms in blocks
/// of 16, 11 ms and more in bigger ones.)
const TRANSPOSE_BLOCK: usize = 16;

fn transposed<P: Pixel>(t: &Image<P>) -> Image<P> {
    let mut px = vec![P::NONE; t.px.len()];
    // whole result rows (input columns) to each thread: the runs start on a row
    let h = t.h.max(1);
    crate::par::for_each_run_mut(&mut px, h * 16, |start, chunk| {
        for y0 in (0..h).step_by(TRANSPOSE_BLOCK) {
            for (r, line) in chunk.chunks_mut(h).enumerate() {
                let col = start / h + r;
                for (y, d) in line.iter_mut().enumerate().skip(y0).take(TRANSPOSE_BLOCK) {
                    *d = t.px_at(y * t.w + col);
                }
            }
        }
    });
    Image { w: t.h, h: t.w, px }
}

fn box_columns<P: Pixel>(t: &Image<P>, r: f32, wrap: bool) -> Image<P> {
    transposed(&box_axis(&transposed(t), r, wrap))
}

/// Blur along a line of half-length `intensity` pixels of a 256 pixel image, per axis scaled by the image's size and the
/// aspect. Measured on impulses (exact to a fraction of a 16-bit step): `v = ((rx - 0.5) cos, (ry - 0.5) sin)` is the line,
/// with x the major axis when `|vx| / w >= |vy| / h`. Below one pixel of length a pixel mixes with two reads one step along
/// the major axis (`line_blur_direct`). From there on the image is sheared along the minor axis, each major-axis line
/// averaged by a box of half-width `0.5 + |v major|`, and sheared back (`line_blur_sheared`).
fn line_blur<P: Pixel>(t: &Image<P>, intensity: f32, aspect: [f32; 2], angle: f32, tx: bool, ty: bool) -> Option<Image<P>> {
    let (s, c) = math::sin_cos(angle * std::f32::consts::TAU);
    let (rx, ry) = (intensity * aspect[0] * t.w as f32 / INTENSITY_SPAN, intensity * aspect[1] * t.h as f32 / INTENSITY_SPAN);
    if s.abs() < AXIS_SLACK {
        return Some(box_axis(t, rx, tx));
    }
    if c.abs() < AXIS_SLACK {
        return Some(box_columns(t, ry, ty));
    }
    let (dx, dy) = ((rx - LINE_HALF_PIXEL).max(0.0) * c, (ry - LINE_HALF_PIXEL).max(0.0) * s);
    let longest = dx.abs().max(dy.abs());
    if longest <= 0.0 {
        return Some(t.clone());
    }
    // a tie (45 degrees) goes to y
    let along_y = f64::from(dx.abs()) * t.h as f64 <= f64::from(dy.abs()) * t.w as f64 * (1.0 + TIE_SLACK);
    if along_y {
        let n = transposed(t);
        let o = if longest < 1.0 {
            line_blur_direct(&n, dx / dy * t.h as f32 / t.w as f32, LINE_HALF_PIXEL + longest, ty, tx)
        } else {
            line_blur_sheared(&n, dx / dy, LINE_HALF_PIXEL + dy.abs(), ty, tx)?
        };
        Some(transposed(&o))
    } else if longest < 1.0 {
        Some(line_blur_direct(t, dy / dx * t.w as f32 / t.h as f32, LINE_HALF_PIXEL + longest, tx, ty))
    } else {
        line_blur_sheared(t, dy / dx, LINE_HALF_PIXEL + dx.abs(), tx, ty)
    }
}

/// Position `p` along a column as the two rows it falls between and the weight of the second: the weight in steps of 1/256,
/// as texture hardware has it.
fn shear_lerp(p: f64) -> (i64, f32) {
    let i = p.floor();
    (i as i64, (((p - i) * WEIGHT_STEPS).round() / WEIGHT_STEPS) as f32)
}

/// Bilinear along a column.
fn lerp_rows<P: Pixel>(a: P, b: P, k: f32) -> P {
    a.zip(b, |a, b| a + (b - a) * k)
}

/// A short line: each pixel with the reads one column to either side, `slope` rows away, with weights that make a box of
/// half-width `r` (at most the pixel itself when `r` is 0.5).
fn line_blur_direct<P: Pixel>(t: &Image<P>, slope: f32, r: f32, tx: bool, ty: bool) -> Image<P> {
    let (w, h) = (t.w as i64, t.h as i64);
    // inside the image a row or column is itself: `rem_euclid`'s division only past an edge
    let row = |y: i64| {
        if (0..h).contains(&y) {
            y
        } else if ty {
            y.rem_euclid(h)
        } else {
            y.clamp(0, h - 1)
        }
    };
    let col = |x: i64| {
        if (0..w).contains(&x) {
            x
        } else if tx {
            x.rem_euclid(w)
        } else {
            x.clamp(0, w - 1)
        }
    };
    let side = (r - 0.5).max(0.0);
    let mut out = t.clone();
    crate::tex::par_rows(&mut out.px, t.w, |start, chunk| {
        // the runs start on a row; each row reads the same two rows to either side, at the same weights
        for (j, line) in chunk.chunks_mut(t.w.max(1)).enumerate() {
            let y = (start / t.w.max(1) + j) as i64;
            let (il, kl) = shear_lerp(y as f64 + -f64::from(slope));
            let (ir, kr) = shear_lerp(y as f64 + f64::from(slope));
            let (l0, l1, r0, r1) = (row(il) * w, row(il + 1) * w, row(ir) * w, row(ir + 1) * w);
            for (x, d) in line.iter_mut().enumerate() {
                let x = x as i64;
                let (xl, xr) = (col(x - 1), col(x + 1));
                let l = lerp_rows(t.px_at((l0 + xl) as usize), t.px_at((l1 + xl) as usize), kl);
                let n = lerp_rows(t.px_at((r0 + xr) as usize), t.px_at((r1 + xr) as usize), kr);
                let m = t.px_at((y * w + x) as usize);
                *d = m.zip(l.zip(n, |l, n| l + n), |m, ln| (m + side * ln) / (2.0 * r));
            }
        }
    });
    out
}

/// Shear, box, shear back. The shear is `slope` rows per column around the image's centre. Rows repeat or keep their edge.
/// Past a side that doesn't repeat each row keeps its last value, in the sheared image. Past a side that repeats the shear
/// goes on, so that a line crossing the seam stays straight.
fn line_blur_sheared<P: Pixel>(t: &Image<P>, slope: f32, r: f32, tx: bool, ty: bool) -> Option<Image<P>> {
    let (w, h) = (t.w as i64, t.h as i64);
    let (r64, slope) = (f64::from(r), f64::from(slope));
    let pad = r64.ceil() as i64 + 2;
    let shift = |x: i64| (x as f64 + 0.5 - w as f64 / 2.0) * slope;
    // rows past the image's top and bottom hold what shears out of it, when the rows don't repeat
    let extra = if ty { 0 } else { (slope.abs() * (w as f64 / 2.0 + pad as f64 + r64)) as i64 + 3 };
    // inside the image a row is itself: `rem_euclid`'s division only past an edge
    let row = |y: i64| {
        if (0..h).contains(&y) {
            y
        } else if ty {
            y.rem_euclid(h)
        } else {
            y.clamp(0, h - 1)
        }
    };
    let rows = (h + 2 * extra) as usize;
    let span = (w + 2 * pad) as usize;
    if rows > MAX_SHEARED_SIDE || span > MAX_SHEARED_SIDE {
        return None;
    }
    // each column of the sheared image: the image's column it reads, its shift, and where the shift is exact in a sum
    // with a row, the row and weight it reads at as an offset from the row
    let columns: Vec<(i64, f64, ExactStep)> = (0..span as i64)
        .map(|k| {
            let at = k - pad;
            let x = if tx { at } else { at.clamp(0, w - 1) };
            let s = shift(x);
            (x.rem_euclid(w), s, sums_exactly(s).then(|| shear_lerp(s)))
        })
        .collect();
    let ch = P::CH;
    // the box around column `x` of the sheared image ends at `x + pad + 0.5 ± r`: where those sums are exact and stay
    // inside the row, each end is its column plus a step and fraction of its own
    let ends = (sums_exactly(r64) && w > 0)
        .then(|| {
            let (hi, lo) = (shear_offset(0.5 + r64, pad), shear_offset(0.5 - r64, pad));
            // (a guard: with `pad` as it is the ends never leave the row)
            let inside = lo.0 >= 0 && hi.0 + w - 1 < span as i64;
            inside.then_some((hi, lo))
        })
        .flatten();
    // the sheared image, averaged along its rows; columns `0..w` of it are kept, a row after another
    let wu = t.w.max(1);
    let mut blurred = vec![P::NONE; rows * t.w];
    let cancel = &crate::context::current_cancel();
    // runs of whole groups of rows (at most 4096 rows), so a cancelled evaluation stops soon
    let run_rows = rows.div_ceil((crate::par::helpers() + 1) * 4).clamp(1, 4096).next_multiple_of(SHEAR_LANES);
    crate::par::for_each_run_mut(&mut blurred, run_rows * wu, |first, run| {
        if crate::context::is_set(cancel) {
            return;
        }
        // the running sums of a group of rows, `ch` channels to a position of each row (position 0 stays 0)
        let mut cum = vec![0.0f64; (span + 1) * SHEAR_LANES * ch];
        for (g, group) in run.chunks_mut(SHEAR_LANES * wu).enumerate() {
            let first_row = first / wu + g * SHEAR_LANES;
            let lanes = group.len() / wu;
            // a column after another for every row of the group: they read neighbouring rows of the image
            let block = SHEAR_LANES * ch;
            let mut rest = cum.as_mut_slice();
            for &(cx, s, exact) in &columns {
                let Some((prev, tail)) = std::mem::take(&mut rest).split_at_mut_checked(block) else { break };
                let Some(next) = tail.get_mut(..block) else { break };
                let y0 = first_row as i64 - extra;
                // this column's pixel in each row of the group
                let mut ps = [P::NONE; SHEAR_LANES];
                match exact {
                    Some((i, f)) => {
                        // one weight for every row: row `l` reads rows `y0 + i + l` and the one below it, and the one below
                        // is the next row's first
                        let mut vals = [P::NONE; SHEAR_LANES + 1];
                        for (l, v) in vals.iter_mut().enumerate().take(lanes + 1) {
                            *v = t.px_at((row(y0 + i + l as i64) * w + cx) as usize);
                        }
                        for (p, ab) in ps.iter_mut().zip(vals.windows(2)) {
                            if let [a, b] = ab {
                                *p = lerp_rows(*a, *b, f);
                            }
                        }
                    }
                    None => {
                        for (lane, p) in ps.iter_mut().enumerate().take(lanes) {
                            let (i, f) = shear_lerp((y0 + lane as i64) as f64 + s);
                            *p = lerp_rows(t.px_at((row(i) * w + cx) as usize), t.px_at((row(i + 1) * w + cx) as usize), f);
                        }
                    }
                }
                // the sums of the columns so far and the pixel of each row added, in the column's order
                for ((before, after), p) in prev.chunks_exact(ch).zip(next.chunks_exact_mut(ch)).zip(&ps) {
                    for (c, (b, n)) in before.iter().zip(after.iter_mut()).enumerate() {
                        *n = *b + f64::from(p.ch(c));
                    }
                }
                rest = tail;
            }
            // where a position falls in the row, a stepped function: the step and how far into it
            let step = |x: f64| {
                let x = x.clamp(0.0, span as f64);
                let i = (x.floor() as usize).min(span.saturating_sub(1));
                (i, x - i as f64)
            };
            // the integral of a row up to that position
            let integral = |(i, f): (usize, f64), lane: usize, c: usize| {
                let (a, b) = (get(&cum, (i * SHEAR_LANES + lane) * ch + c), get(&cum, ((i + 1) * SHEAR_LANES + lane) * ch + c));
                a + (b - a) * f
            };
            for x in 0..t.w {
                // the ends of every box, each its column plus the same offset: the same for every row
                let (hi, lo) = match &ends {
                    Some(((oh, fh), (ol, fl))) => (((x as i64 + oh) as usize, *fh), ((x as i64 + ol) as usize, *fl)),
                    None => {
                        let centre = (x as i64 + pad) as f64 + 0.5;
                        (step(centre + r64), step(centre - r64))
                    }
                };
                for lane in 0..lanes {
                    let v = P::from_ch(|c| ((integral(hi, lane, c) - integral(lo, lane, c)) / (2.0 * r64)) as f32);
                    if let Some(d) = group.get_mut(lane * wu + x) {
                        *d = v;
                    }
                }
            }
        }
    });
    let mut out = t.clone();
    // each column's row offset and weight back, where exact (as above)
    let back: Vec<(f64, ExactStep)> = (0..w).map(|x| (shift(x), sums_exactly(shift(x)).then(|| shear_lerp(-shift(x))))).collect();
    crate::tex::par_rows(&mut out.px, t.w, |start, chunk| {
        // the runs start on a row; a band of columns at a time, so that the diagonal each reads from stays in cache
        for x0 in (0..t.w).step_by(SHEAR_BAND) {
            let x1 = (x0 + SHEAR_BAND).min(t.w);
            let Some(band) = back.get(x0..x1) else { continue };
            for (j, line) in chunk.chunks_mut(wu).enumerate() {
                let y = (start / wu + j) as i64;
                let Some(seg) = line.get_mut(x0..x1) else { continue };
                for (i, (d, &(s, exact))) in seg.iter_mut().zip(band).enumerate() {
                    let x = x0 + i;
                    let (j, f) = match exact {
                        Some((j, f)) => (y + j, f),
                        None => shear_lerp(y as f64 - s),
                    };
                    let at = |q: i64| {
                        if ty {
                            (if (0..h).contains(&q) { q } else { q.rem_euclid(h) }) as usize
                        } else {
                            (q + extra).clamp(0, rows as i64 - 1) as usize
                        }
                    };
                    let read = |row: usize| blurred.get(row * t.w + x).copied().unwrap_or(P::NONE);
                    *d = lerp_rows(read(at(j)), read(at(j + 1)), f);
                }
            }
        }
    });
    Some(out)
}

/// Rows of the sheared image summed together, a column at a time, and columns of the image drawn together on the way back.
const SHEAR_LANES: usize = 8;
const SHEAR_BAND: usize = 16;

/// The row offset and weight a shift reads at, where it sums exactly with every row (see [`sums_exactly`]).
type ExactStep = Option<(i64, f32)>;

/// `pad + o` as a whole step and the fraction past it.
fn shear_offset(o: f64, pad: i64) -> (i64, f64) {
    let i = o.floor();
    (i as i64 + pad, o - i)
}

/// Whether `y + s` is exact for every whole `y` below 2^22 in size: then `floor(y + s) = y + floor(s)` and the fraction
/// is `s`'s own. A multiple of 2^-28 below 2^22 in size sums with such a `y` within 51 bits.
fn sums_exactly(s: f64) -> bool {
    s.abs() < EXACT_SUM_LIMIT && (s * EXACT_SUM_STEPS).fract() == 0.0
}
const EXACT_SUM_LIMIT: f64 = (1u64 << 22) as f64;
const EXACT_SUM_STEPS: f64 = (1u64 << 28) as f64;

/// The longest side of the sheared image a line blur works on: a line far longer than the image (a huge intensity) is
/// refused instead of taking memory without end (a guard, not measured).
const MAX_SHEARED_SIDE: usize = 1 << 15;

/// Bilinear read; an axis that does not repeat keeps its edge value.
fn sample_edge<P: Pixel>(t: &Image<P>, u: f32, v: f32, tx: bool, ty: bool) -> P {
    let lim = |a: f32, n: usize, wrap: bool| if wrap { a } else { a.clamp(0.5 / n as f32, 1.0 - 0.5 / n as f32) };
    t.sample(lim(u, t.w, tx), lim(v, t.h, ty))
}

/// [`sample_edge`] with the weights in steps of 1/256.
fn sample_edge_stepped<P: Pixel>(t: &Image<P>, u: f32, v: f32, tx: bool, ty: bool) -> P {
    let lim = |a: f32, n: usize, wrap: bool| if wrap { a } else { a.clamp(0.5 / n as f32, 1.0 - 0.5 / n as f32) };
    sample_stepped(t, lim(u, t.w, tx), lim(v, t.h, ty))
}

fn laplacian_sharpen(t: &Tex, intensity: [f32; 2], tx: bool, ty: bool) -> Tex {
    let (w, h) = (t.w as i64, t.h as i64);
    let at = |x: i64, y: i64| {
        let x = if tx { x } else { x.clamp(0, w - 1) };
        let y = if ty { y } else { y.clamp(0, h - 1) };
        t.at(x, y)
    };
    let mut out = t.clone();
    crate::tex::par_rows(&mut out.px, t.w, |start, chunk| {
        for (i, d) in chunk.iter_mut().enumerate() {
            let k = start + i;
            let (x, y) = ((k % t.w) as i64, (k / t.w) as i64);
            let (p, l, r, u, b) = (t.px_at(k), at(x - 1, y), at(x + 1, y), at(x, y - 1), at(x, y + 1));
            for (c, d) in d.iter_mut().enumerate() {
                let (p, l, r, u, b) = (get(&p, c), get(&l, c), get(&r, c), get(&u, c), get(&b, c));
                *d = (p + intensity[0] * (2.0 * p - l - r) + intensity[1] * (2.0 * p - u - b)).clamp(0.0, 1.0);
            }
        }
    });
    out
}

/// One channel through levels: `q` = [low, high, mid, out_low, out_high]. After the low/high stretch the value is raised
/// to a power that the midpoint sets: 1 + 16 |mid - 0.5|, inverted below the middle.
pub fn levels_value(v: f32, q: &[f32; 5]) -> f32 {
    let [lo, hi, mid, ol, oh] = *q;
    // an output bound outside 0..1 counts as the end of the range (measured: `light`, whose expressions reach -0.275 and 1.225)
    levels_value_unbounded(v, &[lo, hi, mid, ol.clamp(0.0, 1.0), oh.clamp(0.0, 1.0)])
}

/// [`levels_value`] with the output bounds as they are.
pub fn levels_value_unbounded(v: f32, q: &[f32; 5]) -> f32 {
    let [lo, hi, mid, ol, oh] = *q;
    let d = hi - lo;
    // low = high: a step, and a value right on it is below (measured at 0, 0.5 and 1)
    let t = if d.abs() < LEVELS_STEP_SLACK { if v > hi { 1.0 } else { 0.0 } } else { ((v - lo) / d).clamp(0.0, 1.0) };
    let k = 1.0 + LEVELS_MID_POWER * (mid - 0.5).abs();
    let gamma = if mid < 0.5 { 1.0 / k } else { k };
    ol + (oh - ol) * math::powf(t, gamma)
}

/// HSL shift: 0.5 changes nothing and a parameter's distance from it, doubled, is added: to the hue in turns, to the
/// saturation and to the lightness, the last two limited to 0..1.
pub fn hsl_shift(p: [f32; 4], h: f32, s: f32, l: f32) -> [f32; 4] {
    let (hh, ss, ll) = rgb_to_hsl(p[0], p[1], p[2]);
    let hh = (hh + (h - 0.5) * HSL_SHIFT_GAIN).rem_euclid(1.0);
    let ss = (ss + (s - 0.5) * HSL_SHIFT_GAIN).clamp(0.0, 1.0);
    let ll = (ll + (l - 0.5) * HSL_SHIFT_GAIN).clamp(0.0, 1.0);
    let (r, g, b) = hsl_to_rgb(hh, ss, ll);
    [r, g, b, p[3]]
}

fn rgb_to_hsl(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let (mx, mn) = (r.max(g).max(b), r.min(g).min(b));
    let l = (mx + mn) / 2.0;
    let d = mx - mn;
    if d < 1e-7 {
        return (0.0, 0.0, l);
    }
    let s = if l > 0.5 { d / (2.0 - mx - mn) } else { d / (mx + mn) };
    let h = if mx == r {
        (g - b) / d + if g < b { 6.0 } else { 0.0 }
    } else if mx == g {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    };
    (h / 6.0, s, l)
}

fn hsl_to_rgb(h: f32, s: f32, l: f32) -> (f32, f32, f32) {
    if s <= 0.0 {
        return (l, l, l);
    }
    let q = if l < 0.5 { l * (1.0 + s) } else { l + s - l * s };
    let p = 2.0 * l - q;
    let hue = |t: f32| {
        let t = t.rem_euclid(1.0);
        if t < 1.0 / 6.0 {
            p + (q - p) * 6.0 * t
        } else if t < 0.5 {
            q
        } else if t < 2.0 / 3.0 {
            p + (q - p) * (2.0 / 3.0 - t) * 6.0
        } else {
            p
        }
    };
    (hue(h + 1.0 / 3.0), hue(h), hue(h - 1.0 / 3.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_of_steps_past_the_table_are_worked_out() {
        // steps of 1/255 up to 600 (more than the table's 256): each pixel's level as of its value
        let q = crate::tex::Grey16 { w: 64, h: 64, px: (0..64 * 64).map(|i| (i * 7 % 601) as u16).collect(), div: 255.0, alpha: 1.0 };
        let mut n = Node { kind: "levels_mid".into(), ..Default::default() };
        n.nums.extend([("low".to_string(), 0.1), ("high".to_string(), 0.8), ("mid".to_string(), 0.3)]);
        let ([r, ..], _) = levels_params(&n);
        STEP_TABLES.with(|n| n.set(0));
        let Some(crate::tex::GreyOut::F(g, a)) = levels_mid_grey(&n, crate::tex::GreyIn::Q(&q), None) else { panic!("not grey") };
        assert_eq!(STEP_TABLES.with(std::cell::Cell::get), 1);
        assert_eq!(a.to_bits(), 1.0f32.to_bits());
        for (k, v) in q.px.iter().zip(&g.px) {
            assert_eq!(v.to_bits(), levels_value_unbounded(f32::from(*k) / 255.0, &r).to_bits(), "{k}");
        }
    }

    #[test]
    fn stepped_reads_and_doubled_columns_are_what_they_replace() {
        // the bilinear read with libm's floor and round, as it was
        // (bordered: transparent black past the edges, every pixel through a check of the image's bounds)
        let read = |t: &Tex, u: f32, v: f32, bordered: bool| -> [f32; 4] {
            let (x, y) = (f64::from(u) * t.w as f64 - 0.5, f64::from(v) * t.h as f64 - 0.5);
            let (x0, y0) = (x.floor(), y.floor());
            let step = |f: f64| ((f * 256.0).round() / 256.0) as f32;
            let (fx, fy) = (step(x - x0), step(y - y0));
            let (i, j) = (x0 as i64, y0 as i64);
            let (i1, j1) = (i.wrapping_add(1), j.wrapping_add(1));
            let (w, h) = (t.w as i64, t.h as i64);
            let at = |i: i64, j: i64| {
                if !bordered {
                    t.at(i, j)
                } else if (0..w).contains(&i) && (0..h).contains(&j) {
                    t.px_at((j * w + i) as usize)
                } else {
                    [0.0; 4]
                }
            };
            let (a, b, c, d) = (at(i, j), at(i1, j), at(i, j1), at(i1, j1));
            std::array::from_fn(|k| {
                let (top, bottom) = (a[k] + (b[k] - a[k]) * fx, c[k] + (d[k] - c[k]) * fx);
                top + (bottom - top) * fy
            })
        };
        let t = Tex::from_fn(37, 16, |u, v| [u, v, math::sin(u * 40.0), u * v - 0.5]);
        let mut x = 0x9e37_79b9u32;
        let mut coords = vec![0.0f32, -0.0, 0.5, 1.0, -1.0, 1e-30, f32::NAN, f32::INFINITY, 1e9, -1e9];
        for k in 0..=4096 {
            let a = k as f32 / 4096.0;
            coords.extend([a, a.next_up(), a.next_down(), a + 1.0 / 74.0, a - 1.0 / 32.0]);
        }
        for _ in 0..100_000 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            coords.push((x as f32 / u32::MAX as f32) * 6.0 - 3.0);
        }
        for (k, u) in coords.iter().enumerate() {
            let v = coords[(k * 7919) % coords.len()];
            let (a, b) = (sample_stepped(&t, *u, v), read(&t, *u, v, false));
            assert!(a.iter().zip(b).all(|(p, q)| p.to_bits() == q.to_bits()), "{u} {v}: {a:?} {b:?}");
            let (a, b) = (sample_stepped_bordered(&t, *u, v), read(&t, *u, v, true));
            assert!(a.iter().zip(b).all(|(p, q)| p.to_bits() == q.to_bits()), "bordered {u} {v}: {a:?} {b:?}");
            let grey = sample_stepped_bordered_as(&t, *u, v, |p| p[0]);
            assert_eq!(grey.to_bits(), b[0].to_bits(), "bordered grey {u} {v}: {grey} {b:?}");
        }
        // doubling across without a transpose there and back, both ways at the edge
        for wrap in [false, true] {
            let (a, b) = (double_columns(&t, wrap, |c| c), transposed(&double_rows(&transposed(&t), wrap, |c| c)));
            assert_eq!((a.w, a.h), (b.w, b.h));
            assert!(a.px.iter().flatten().zip(b.px.iter().flatten()).all(|(p, q)| p.to_bits() == q.to_bits()));
        }
    }

    #[test]
    fn stepped_axis_is_libms_floor_and_round_at_every_size() {
        // the pixel and the weight as libm's floor and round give them
        let libm = |a: f32, n: usize| {
            let x = f64::from(a) * n as f64 - 0.5;
            let x0 = x.floor();
            (x0 as i64, (((x - x0) * 256.0).round() / 256.0) as f32)
        };
        let mut r = 0x2545_f491u32;
        let mut next = move || {
            r ^= r << 13;
            r ^= r >> 17;
            r ^= r << 5;
            r
        };
        let mut sizes = vec![1, 2, 3, 5, 7, 16, 37, 255, 256, 257, 1000, 1024, 2048, 4096, 8192, 16384, 65536];
        sizes.extend((0..40).map(|_| 1 + (next() % 20_000) as usize));
        for n in sizes {
            let mut coords = vec![0.0f32, -0.0, 1.0, -1.0, 1e-30, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e9, -1e9, f32::MAX, f32::MIN];
            // where the floor turns from adding a rounder to converting (2^51 half steps) and where that did (2^53)
            for limit in [2_251_799_813_685_248.0f64, 9_007_199_254_740_992.0] {
                let a = (limit / (n as f64 * 512.0)) as f32;
                let mut b = a;
                for _ in 0..8 {
                    coords.extend([a, -a, b, -b]);
                    b = b.next_up();
                }
                let mut b = a;
                for _ in 0..8 {
                    b = b.next_down();
                    coords.extend([b, -b]);
                }
            }
            // tiny ones, where the half a pixel before the first centre is rounded off
            for k in 0..150 {
                let a = math::powi(2.0f32, -k);
                coords.extend([a, -a, a.next_up(), -a.next_down(), a * 1.75, -a * 1.75]);
            }
            for _ in 0..2000 {
                // a pixel's centre, then a whole or half step past it, and a hair either side: where the floor and the rounding turn
                let pixel = f64::from(next() % (3 * n as u32)) - n as f64;
                let a = ((pixel + 0.5 + f64::from(next() % 513) / 512.0) / n as f64) as f32;
                coords.extend([a, a.next_up(), a.next_down(), f32::from_bits(next()), (next() as f32 / u32::MAX as f32) * 8.0 - 4.0]);
            }
            for a in coords {
                let ((i, f), (j, g)) = (stepped_axis(a, n), libm(a, n));
                assert_eq!((i, f.to_bits()), (j, g.to_bits()), "{a:e} of {n}");
            }
        }
    }

    #[test]
    fn levels_midpoint_sets_the_power() {
        // midpoint 0.25: power 1/5, midpoint 0.75: power 5
        let q = [0.0, 1.0, 0.25, 0.0, 1.0];
        assert!((levels_value(0.25, &q) - math::powf(0.25f32, 0.2)).abs() < 1e-5);
        assert!((levels_value(0.5, &[0.0, 1.0, 0.75, 0.0, 1.0]) - 0.03125).abs() < 1e-5);
        assert!((levels_value(0.3, &[0.0, 1.0, 0.5, 0.0, 1.0]) - 0.3).abs() < 1e-5);
        assert_eq!(levels_value(0.0, &q), 0.0);
        assert!((levels_value(1.0, &q) - 1.0).abs() < 1e-6);
        // output bounds outside 0..1 are limited first, not the result
        assert!((levels_value(0.5, &[0.0, 1.0, 0.5, 0.5, 1.225]) - 0.75).abs() < 1e-6);
        assert!((levels_value(0.5, &[0.0, 1.0, 0.5, -0.275, 0.4]) - 0.2).abs() < 1e-6);
        // inverted output range
        assert!((levels_value(0.0, &[0.0, 1.0, 0.5, 1.0, 0.0]) - 1.0).abs() < 1e-6);
        // low = high
        let step = [0.5, 0.5, 0.5, 0.0, 1.0];
        assert_eq!((levels_value(0.5, &step), levels_value(0.51, &step)), (0.0, 1.0));
    }

    #[test]
    fn a_float_node_keeps_output_bounds_outside_the_unit_range() {
        // 0.25 through output bounds -0.5..0.5: -0.25 in a node of floats, 0.125 in a 16-bit one (bounds limited to 0..0.5 first)
        let at = |ofmt: &str| {
            let text = format!("size 4\nnode 1 color r=0.25 g=0.25 b=0.25\nnode 2 levels_mid in=@1 out_low=-0.5 out_high=0.5 {ofmt}\noutput o 2\n");
            crate::graph::Graph::parse(&text).unwrap().evaluate(Some(4)).unwrap()["o"].px[0][0]
        };
        assert!((at("") + 0.25).abs() < 1e-6);
        assert!((at("ofmt=6") - 0.125).abs() < 1e-4);
    }

    #[test]
    fn hsl_neutral_keeps_the_colour() {
        let p = [0.8, 0.3, 0.1, 1.0];
        let o = hsl_shift(p, 0.5, 0.5, 0.5);
        for k in 0..3 {
            assert!((o[k] - p[k]).abs() < 1e-5, "{o:?}");
        }
        let grey = hsl_shift(p, 0.5, 0.0, 0.5);
        assert!((grey[0] - grey[1]).abs() < 1e-5 && (grey[1] - grey[2]).abs() < 1e-5);
    }

    #[test]
    fn hsl_adds_twice_the_distance_from_the_middle() {
        let p = [0.6, 0.2, 0.2, 1.0];
        let (h0, s0, l0) = rgb_to_hsl(p[0], p[1], p[2]);
        let q = hsl_shift(p, 0.6, 0.45, 0.4);
        let (h, s, l) = rgb_to_hsl(q[0], q[1], q[2]);
        assert!(((h - h0).rem_euclid(1.0) - 0.2).abs() < 1e-4, "{h} {h0}");
        assert!((s - (s0 - 0.1)).abs() < 1e-4, "{s} {s0}");
        assert!((l - (l0 - 0.2)).abs() < 1e-4, "{l} {l0}");
        assert_eq!(q[3], 1.0);
    }
}

#[cfg(test)]
mod blur_tests {
    use super::*;

    fn step() -> Tex {
        // a vertical edge in the middle of a row of 16
        let mut t = Tex::solid(16, 2, [0.0, 0.0, 0.0, 1.0]);
        for (i, p) in t.px.iter_mut().enumerate() {
            if i % 16 >= 8 {
                *p = [1.0, 1.0, 1.0, 1.0];
            }
        }
        t
    }

    #[test]
    fn a_box_covers_parts_of_the_outer_pixels() {
        // reach 1.4: the outer pixels count for 0.9 of a pixel each
        let t = box_axis(&step(), 1.4, true);
        assert!((t.px[7][0] - 0.9 / 2.8 - 0.0).abs() < 1e-5, "{}", t.px[7][0]);
        assert!((t.px[8][0] - (1.0 + 0.9) / 2.8).abs() < 1e-5, "{}", t.px[8][0]);
        assert_eq!(t.px[5][0], 0.0);
    }

    #[test]
    fn a_16_bit_box_reads_pairs_half_up_and_keeps_flat_images_flat() {
        let step = 1.0 / 65535.0;
        let row = |vals: &[f32]| Tex { w: vals.len(), h: 1, px: vals.iter().map(|v| [v * step; 4]).collect() };
        // width 5 at the first pixel: 10, then (1 + 2) and (3 + 4) rounded up to 2 and 4, each counting twice: (10 + 4 + 8) / 5 = 4.4, held at 4
        let mut v = [0.0f32; 16];
        v[0] = 10.0;
        v[1] = 1.0;
        v[2] = 2.0;
        v[15] = 3.0;
        v[14] = 4.0;
        let o = compiled_box_axis(&row(&v), 2.5, true, 6);
        assert!((o.px[0][0] / step - 4.0).abs() < 1e-3, "{}", o.px[0][0] / step);
        // the whole plan adds up to the width, at any width and position
        let flat = row(&[1000.0; 64]);
        for r in [1.25, 1.6, 2.0, 2.5, 3.2, 3.5, 4.5, 6.5, 10.5, 20.5] {
            let o = compiled_box_axis(&flat, r, true, 6);
            assert!(o.px.iter().all(|p| (p[0] / step - 1000.0).abs() < 0.05), "{r}: {}", o.px[1][0] / step);
        }
    }

    /// A box wider than a row of a power of two blurs it as the float box does in the compiled formats, however wide:
    /// past 2^62 pixels its width overflowed, and it summed the pyramid for ever.
    #[test]
    fn a_huge_compiled_box_is_a_float_box() {
        let t = Tex::from_fn(16, 1, |u, _| [u, u * u, 1.0 - u, 1.0]);
        for r in [20.0f32, 5e18, 1e19, 1e30, f32::INFINITY] {
            for format in [COMPILED_8_BIT, COMPILED_16_BIT] {
                let bits = |t: &Tex| t.px.iter().flat_map(|p| p.map(f32::to_bits)).collect::<Vec<_>>();
                assert_eq!(bits(&compiled_box_axis(&t, r, true, format)), bits(&box_axis(&t, r, true)), "{r} {format}");
            }
        }
    }

    #[test]
    fn an_8_bit_blur_holds_its_first_pass_in_8_bits() {
        // one level on the right half: the pixel left of the step gets 0.32 of a level across, which rounds to nothing
        let level = 1.0 / 255.0;
        let t = Tex::from_fn(16, 16, |u, _| if u > 0.5 { [level, level, level, 1.0] } else { [0.0, 0.0, 0.0, 1.0] });
        let held = held_blur(&t, 1.4, 1.4, true, true, COMPILED_8_BIT);
        assert_eq!(held.px[8 * 16 + 7][0], 0.0);
        let float = box_axis(&box_columns(&t, 1.4, true), 1.4, true);
        assert!((float.px[8 * 16 + 7][0] - 0.9 / 2.8 * level).abs() < 1e-6);
    }

    #[test]
    fn the_defaults_are_ten_and_for_sharpen_one() {
        let run = |node: &str| {
            let g = format!(
                "size 256\nsubgraph s\nmeta kind \"function\"\nnode 2 f_pos\nnode 3 f_swizzle a=@2 mask=\"x\"\nnode 1 f_out in=@3\nend\nnode 1 pixel_processor fn=\"s\"\nnode 2 {node} in=@1\noutput o 2\n"
            );
            crate::graph::Graph::parse(&g).unwrap_or_else(|e| panic!("{e}")).evaluate(Some(256)).unwrap()["o"].clone()
        };
        let same = |a: &Tex, b: &Tex| a.px.iter().zip(&b.px).all(|(p, q)| (p[0] - q[0]).abs() < 1e-5);
        assert!(same(&run("box_blur"), &run("box_blur intensity=10")));
        assert!(same(&run("line_blur"), &run("line_blur intensity=10")));
        assert!(same(&run("laplacian_sharpen"), &run("laplacian_sharpen intensity=1")));
    }

    fn impulse(w: usize, h: usize, x: usize, y: usize) -> Tex {
        let mut t = Tex::solid(w, h, [0.0, 0.0, 0.0, 1.0]);
        t.px[y * w + x] = [1.0, 1.0, 1.0, 1.0];
        t
    }

    #[test]
    fn a_slanted_blur_shears_averages_and_shears_back() {
        // 1/8 turn is a tie, which goes to y: each row gets 1/4 1/2 1/4 across x, rows weigh by a box of half-width
        // 0.5 + (r - 0.5) cos, here r = 5
        let t = line_blur(&impulse(64, 64, 32, 32), 20.0, [1.0, 1.0], 0.125, true, true).expect("short enough");
        let r = 0.5 + 4.5 * std::f32::consts::FRAC_1_SQRT_2;
        let row = 1.0 / (2.0 * r);
        let at = |x: usize, y: usize| t.px[y * 64 + x][0];
        assert!((at(32, 32) - 0.5 * row).abs() < 1e-4, "{}", at(32, 32));
        assert!((at(31, 32) - 0.25 * row).abs() < 1e-4 && (at(33, 32) - 0.25 * row).abs() < 1e-4);
        assert!((at(34, 34) - 0.5 * row).abs() < 1e-4, "follows the line");
        assert_eq!(at(33, 31), 0.0);
        // the rows that the box reaches in part
        assert!((at(36, 36) - 0.5 * (r - 3.5) * row).abs() < 1e-4, "{}", at(36, 36));
        assert_eq!(at(37, 37), 0.0);
    }

    #[test]
    fn a_short_slanted_blur_reads_one_step_to_either_side() {
        // r = 1 at 1/16 turn: half-width 0.5 + 0.5 cos, the reads tan rows off
        let t = line_blur(&impulse(64, 64, 32, 32), 4.0, [1.0, 1.0], 0.0625, true, true).expect("short enough");
        let (s, c) = math::sin_cos(0.0625f32 * std::f32::consts::TAU);
        let r = 0.5 + 0.5 * c;
        let at = |x: usize, y: usize| t.px[y * 64 + x][0];
        assert!((at(32, 32) - 1.0 / (2.0 * r)).abs() < 1e-5);
        let side = 0.5 * c / (2.0 * r);
        assert!((at(33, 33) - side * (s / c * 256.0).round() / 256.0).abs() < 1e-5, "{}", at(33, 33));
        assert_eq!(at(32, 33), 0.0);
    }

    #[test]
    fn a_line_stays_straight_across_a_repeating_seam() {
        let t = line_blur(&impulse(64, 64, 0, 32), 40.0, [1.0, 1.0], 0.0625, true, true).expect("short enough");
        let mass: f32 = t.px.iter().map(|p| p[0]).sum();
        assert!((mass - 1.0).abs() < 1e-3);
        // the height of the line in a column: it runs through the impulse both ways, across the seam too
        let centre = |x: i64| {
            let col: Vec<f32> = (0..64).map(|y| t.at(x, y)[0]).collect();
            col.iter().enumerate().map(|(y, v)| y as f32 * v).sum::<f32>() / col.iter().sum::<f32>()
        };
        let tan = math::tan(0.0625f32 * std::f32::consts::TAU);
        assert!((centre(5) - (32.0 + 5.0 * tan)).abs() < 0.02, "{}", centre(5));
        assert!((centre(-5) - (32.0 - 5.0 * tan)).abs() < 0.02, "{}", centre(-5));
    }

    #[test]
    fn a_short_side_goes_along_the_image_not_along_the_angle() {
        // x major by the angle in a square, y major when the image is wider than it is tall by enough: |vx|/w < |vy|/h
        let t = line_blur(&impulse(256, 64, 128, 32), 3.3, [1.0, 1.0], 0.2, true, true).expect("short enough");
        let mass: f32 = t.px.iter().map(|p| p[0]).sum();
        assert!((mass - 1.0).abs() < 1e-3);
        assert_eq!(t.px[32 * 256 + 131][0], 0.0, "stays within the three rows");
    }

    #[test]
    fn a_transform_that_only_resizes_enlarges_by_doubling() {
        let t = doubled_to(&impulse(4, 4, 1, 1), 16, 16, true, true, 0);
        // twice 1 3 3 1 / 8 per axis, not one bilinear read: along a row through the middle
        let row: Vec<f32> = (0..8).map(|x| t.px[6 * 16 + x][0]).collect();
        let want = [0.0, 0.0625, 0.1875, 0.375, 0.625, 0.75, 0.75, 0.625].map(|v: f32| v * 0.75);
        assert!(row.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-5), "{row:?}");
        assert!(is_axis_swap([1.0, 0.0, 0.0, -1.0]) && is_axis_swap([0.0, 1.0, 1.0, 0.0]));
        assert!(!is_axis_swap([1.0001, 0.0, 0.0, 1.0]));
    }

    #[test]
    fn bilinear_weights_go_in_steps_of_a_256th() {
        let mut t = Tex::solid(4, 4, [0.0, 0.0, 0.0, 1.0]);
        t.px[1] = [1.0, 1.0, 1.0, 1.0];
        // a position 0.2 / 256 past the first pixel's centre rounds away, 0.6 / 256 past it rounds to 1 / 256
        let v = 0.5 / 4.0;
        assert_eq!(sample_stepped(&t, (0.5 + 0.2 / 256.0) / 4.0, v)[0], 0.0);
        assert!((sample_stepped(&t, (0.5 + 0.6 / 256.0) / 4.0, v)[0] - 1.0 / 256.0).abs() < 1e-6);
    }

    #[test]
    fn a_reach_up_to_half_a_pixel_changes_nothing() {
        assert_eq!(box_axis(&step(), 0.5, true).px[7][0], 0.0);
    }

    #[test]
    fn beyond_the_image_it_repeats_or_keeps_the_edge() {
        let t = box_axis(&step(), 2.0, true);
        assert!(t.px[0][0] > 0.0, "the bright end wraps around");
        let t = box_axis(&step(), 2.0, false);
        assert_eq!(t.px[0][0], 0.0);
        assert_eq!(t.px[15][0], 1.0);
    }

    #[test]
    fn the_reach_is_in_pixels_of_a_256_pixel_image() {
        let g = crate::graph::Graph::parse("size 32\nnode 1 color r=0.5 g=0.5 b=0.5\nnode 2 box_blur in=@1 intensity=8\noutput o 2\n")
            .unwrap_or_else(|e| panic!("{e}"));
        assert!((g.evaluate(Some(32)).unwrap()["o"].px[100][0] - 0.5).abs() < 1e-5);
        // 16 of 256 at 16 px: reach 1
        assert!((box_axis(&step(), 16.0 * 16.0 / 256.0, true).px[7][0] - 0.25).abs() < 1e-5);
    }

    #[test]
    fn aspect_scales_the_reach_per_axis() {
        let run = |extra: &str| {
            let g = format!(
                "size 32\nsubgraph s\nmeta kind \"function\"\nnode 2 f_pos\nnode 3 f_swizzle a=@2 mask=\"x\"\nnode 1 f_out in=@3\nend\nnode 1 pixel_processor fn=\"s\"\nnode 2 box_blur in=@1 intensity=8 tile_x=0 {extra}\noutput o 2\n"
            );
            crate::graph::Graph::parse(&g).unwrap_or_else(|e| panic!("{e}")).evaluate(Some(32)).unwrap()["o"].clone()
        };
        // zero leaves the image alone
        let plain = run("aspect_x=0");
        assert!((plain.px[0][0] - 0.5 / 32.0).abs() < 1e-4);
        assert!(run("").px[0][0] > plain.px[0][0] + 1e-3);
    }

    #[test]
    fn sharpen_is_the_difference_to_the_four_neighbours_limited() {
        let mut t = Tex::solid(8, 8, [0.5, 0.5, 0.5, 1.0]);
        t.px[3 * 8 + 3] = [0.6, 0.6, 0.6, 1.0];
        let o = laplacian_sharpen(&t, [0.25, 0.25], true, true);
        assert!((o.px[3 * 8 + 3][0] - (0.6 + 0.25 * 0.4)).abs() < 1e-5);
        assert!((o.px[3 * 8 + 2][0] - (0.5 - 0.25 * 0.1)).abs() < 1e-5);
        assert_eq!(laplacian_sharpen(&t, [100.0, 100.0], true, true).px[3 * 8 + 3][0], 1.0);
    }
}

#[cfg(test)]
mod gradient_tests {
    use crate::graph::Graph;

    fn at_half(extra: &str) -> f32 {
        let text = format!("size 8\nnode 1 color r=0.5 g=0.5 b=0.5\nnode 2 colorize in=@1 {extra}\noutput o 2\n");
        Graph::parse(&text).unwrap_or_else(|e| panic!("{e}")).evaluate(Some(8)).unwrap()["o"].px[0][0]
    }

    #[test]
    fn a_table_of_256_entries_loses_a_peak_between_two_of_them() {
        // 0.5 falls halfway between entries 127 and 128, which lie on the feet of this narrow peak
        let keys = "p0=0.4985 r0=0 g0=0 b0=0 p1=0.5 r1=1 g1=1 b1=1 p2=0.5015 r2=0 g2=0 b2=0";
        assert!((at_half(keys) - 1.0).abs() < 1e-3);
        assert!(at_half(&format!("{keys} table=1")) < 0.01);
    }
}

#[cfg(test)]
mod blend_tests {
    use crate::tex::Tex;

    fn one(mode: u32, f: f32, b: f32, opacity: f32) -> f32 {
        let t = |v: f32| Tex::solid(1, 1, [v, v, v, 1.0]);
        crate::ops::blend(&t(f), &t(b), None, mode, opacity).px[0][0]
    }

    #[test]
    fn add_subtract_and_add_sub_scale_the_foreground() {
        assert!((one(32, 0.8, 0.5, 0.5) - 0.9).abs() < 1e-6);
        assert!((one(32, 0.8, 0.5, 1.0) - 1.0).abs() < 1e-6);
        assert!((one(33, 0.8, 0.5, 0.5) - 0.1).abs() < 1e-6);
        assert!((one(34, 0.25, 0.5, 0.5) - 0.25).abs() < 1e-6);
    }

    #[test]
    fn divide_mixes_before_limiting() {
        // mixing 0.8 with 4 halfway is 2.4, so 1, and not the 0.9 of a mix with the limited 1
        assert_eq!(one(35, 0.2, 0.8, 0.5), 1.0);
        assert!((one(35, 0.8, 0.2, 0.5) - 0.225).abs() < 1e-6);
    }

    #[test]
    fn soft_light_uses_the_square_root_at_all_levels() {
        let v = one(36, 0.75, 0.04, 1.0);
        assert!((v - (0.04 + 0.5 * (0.2 - 0.04))).abs() < 1e-5, "{v}");
        assert!((one(36, 0.25, 0.5, 1.0) - (0.5 - 0.5 * 0.25)).abs() < 1e-6);
    }
}

#[cfg(test)]
mod transform_tests {
    use crate::graph::Graph;

    /// A pixel of a transform of the image `f(u)` whose function is written in `body`.
    fn run(node: &str) -> crate::tex::Tex {
        let text = format!(
            "size 64\nsubgraph ramp\nmeta kind \"function\"\nnode 2 f_pos\nnode 3 f_swizzle a=@2 mask=\"x\"\nnode 1 f_out in=@3\nend\nnode 1 pixel_processor fn=\"ramp\"\nnode 2 transform_matrix in=@1 {node}\noutput o 2\n"
        );
        Graph::parse(&text).unwrap_or_else(|e| panic!("{e}")).evaluate(Some(64)).unwrap()["o"].clone()
    }

    #[test]
    fn the_matrix_columns_give_the_input_position_and_the_offset_adds_to_it() {
        // the input is a ramp in x: reading at m00 x + m10 y + offset_x from the centre
        let t = run("m00=0.5 m10=0.25 m01=9 m11=9 offset_x=0.125");
        let (x, y) = ((20.5f32 / 64.0) - 0.5, (10.5f32 / 64.0) - 0.5);
        assert!((t.px[10 * 64 + 20][0] - (0.5 * x + 0.25 * y + 0.5 + 0.125)).abs() < 1e-5);
    }

    #[test]
    fn an_axis_that_does_not_repeat_is_black_outside() {
        let t = run("m00=2 m11=2 tile_x=0 tile_y=1");
        assert_eq!(t.px[5][0], 0.0);
        let t = run("m00=2 m11=2 tile_x=1 tile_y=0");
        assert_ne!(t.px[32 * 64 + 5][0], 0.0);
        assert_eq!(t.px[5][0], 0.0, "and on the other axis");
    }

    #[test]
    fn outside_the_image_shows_the_background() {
        let t = run("m00=2 m11=2 tile_x=0 tile_y=0 bg_r=0.5 bg_g=0.25 bg_b=0.75 bg_a=1");
        assert_eq!(t.px[0], [0.5, 0.25, 0.75, 1.0]);
    }

    #[test]
    fn an_edge_that_does_not_repeat_fades_over_one_pixel_and_keeps_its_value_otherwise() {
        let t = crate::tex::Tex::solid(16, 16, [0.5, 0.5, 0.5, 1.0]);
        let bg = [0.0; 4];
        // at the same size the edge pixel's centre is half way out only at the very edge of the image
        assert_eq!(super::sample_bilinear(&t, 0.5 / 16.0, 0.5, false, true, bg, [16, 16])[0], 0.5);
        assert_eq!(super::sample_bilinear(&t, 0.0, 0.5, false, true, bg, [16, 16])[0], 0.25);
        assert_eq!(super::sample_bilinear(&t, -1.0 / 16.0, 0.5, false, true, bg, [16, 16])[0], 0.0);
        // enlarged to 512, the fade is a pixel of the result, so the first result pixel is whole
        assert_eq!(super::sample_bilinear(&t, 0.5 / 512.0, 0.5, false, true, bg, [512, 512])[0], 0.5);
    }

    #[test]
    fn a_level_beyond_the_image_stops_at_one_pixel() {
        let t = crate::tex::Tex::solid(4, 2, [0.5, 0.5, 0.5, 1.0]);
        let m = crate::patterns::mip_of(&t, 5).unwrap();
        assert_eq!((m.w, m.h), (1, 1));
        assert!(crate::patterns::mip_of(&t, 0).is_none());
    }

    #[test]
    fn nearest_reads_whole_pixels() {
        let t = run("m00=0.3 m11=0.3 filter=0");
        let x = 0.3 * ((20.5f32 / 64.0) - 0.5) + 0.5;
        assert!((t.px[10 * 64 + 20][0] - ((x * 64.0).floor() + 0.5) / 64.0).abs() < 1e-5);
    }

    #[test]
    fn the_level_follows_the_longer_axis_and_can_be_fixed() {
        assert_eq!(super::transform_mip(31, [1.3, 0.0, 0.0, 1.0]), 0);
        assert_eq!(super::transform_mip(31, [3.1, 0.0, 0.0, 0.7]), 2);
        assert_eq!(super::transform_mip(31, [0.0, 2.5, 0.1, 0.0]), 1);
        assert_eq!(super::transform_mip(3, [1.0, 0.0, 0.0, 1.0]), 3);
    }

    #[test]
    fn a_level_is_the_two_by_two_mean() {
        let t = run("mip=1");
        // pixels 20 and 21 of the ramp fall into one pixel of level 1, and bilinear reads between two of those
        let a = (20.5f32 + 21.5) / 2.0 / 64.0;
        let b = (22.5f32 + 23.5) / 2.0 / 64.0;
        // at output pixel 21 the position is 21.5/32 of level 1 = halfway between level pixels 10 and 11 (shifted by 0.25)
        let at = run("m00=1 m11=1 filter=0 mip=1");
        assert!((at.px[10 * 64 + 21][0] - a).abs() < 1e-5, "{} {a}", at.px[10 * 64 + 21][0]);
        assert!((t.px[10 * 64 + 21][0] - (a + (b - a) * 0.25)).abs() < 1e-5, "{}", t.px[10 * 64 + 21][0]);
    }
}

#[cfg(test)]
mod dir_warp_tests {
    use crate::graph::Graph;

    fn render(warp: &str) -> crate::tex::Tex {
        // a vertical edge at x = 0.5, moved by a uniform map at half brightness
        let text =
            format!("size 64\nnode 1 gradient mode=0 angle=0\nnode 2 color r=0.5 g=0.5 b=0.5\nnode 3 dir_warp in=@1 map=@2 {warp}\noutput o 3\n");
        Graph::parse(&text).unwrap_or_else(|e| panic!("{e}")).evaluate(Some(64)).unwrap()["o"].clone()
    }

    #[test]
    fn intensity_is_in_256ths_of_the_image_per_unit_of_map() {
        let (plain, moved) = (render("intensity=0"), render("intensity=32"));
        // 32/256 * 0.5 = 1/16 of the image, which is 4 pixels at 64
        assert!((moved.px[10 * 64 + 20][0] - plain.px[10 * 64 + 24][0]).abs() < 1e-5);
    }

    #[test]
    fn a_map_offset_takes_away_from_the_brightness() {
        let (plain, moved) = (render("intensity=0"), render("intensity=64 map_offset=0.25"));
        // 64/256 * (0.5 - 0.25) = 1/16 of the image
        assert!((moved.px[10 * 64 + 20][0] - plain.px[10 * 64 + 24][0]).abs() < 1e-5);
    }

    #[test]
    fn the_aspect_scales_the_move_along_each_axis() {
        let plain = render("intensity=0");
        // aspect 2 across: 2 * 32/256 * 0.5 = 1/8 of the image, 8 pixels at 64; the aspect down has nothing to move here
        let moved = render("intensity=32 aspect_x=2 aspect_y=0.25");
        assert!((moved.px[10 * 64 + 20][0] - plain.px[10 * 64 + 28][0]).abs() < 1e-5);
        let down = render("intensity=32 angle=0.25 aspect_x=0.25 aspect_y=0.5");
        assert!((down.px[20 * 64 + 10][0] - plain.px[22 * 64 + 10][0]).abs() < 1e-5);
    }

    #[test]
    fn a_quarter_turn_moves_along_the_other_axis() {
        let (plain, moved) = (render("intensity=0"), render("intensity=32 angle=0.25"));
        assert!((moved.px[20 * 64 + 10][0] - plain.px[24 * 64 + 10][0]).abs() < 1e-5);
    }
}

#[cfg(test)]
mod grad_warp_tests {
    use crate::graph::Graph;

    #[test]
    fn moves_by_the_backward_slope_of_the_map() {
        // a uv ramp as the map has slope 1 per uv, so intensity 16 moves by 1/16 of the image, 4 pixels at 64
        let g = "size 64\nsubgraph ramp\nmeta kind \"function\"\nnode 2 f_pos\nnode 3 f_swizzle a=@2 mask=\"x\"\nnode 1 f_out in=@3\nend\nnode 1 pixel_processor fn=\"ramp\"\nnode 2 pixel_processor fn=\"ramp\"\nnode 3 grad_warp in=@1 map=@2 intensity=16\noutput o 3\n";
        let g = Graph::parse(g).unwrap_or_else(|e| panic!("{e}"));
        let t = &g.evaluate(Some(64)).unwrap()["o"];
        let input = (20.0 + 0.5) / 64.0;
        assert!((t.px[10 * 64 + 20][0] - (input + 4.0 / 64.0)).abs() < 2e-3, "{}", t.px[10 * 64 + 20][0]);
    }

    /// The ramp's jump from 1 back to 0 at the left edge: wrapped it is a huge slope that throws the first column's read
    /// far away; an axis that doesn't repeat has no slope at its edge, so the first column keeps its own value.
    fn first_column(tile: &str) -> (f32, f32) {
        let g = format!(
            "size 64\nsubgraph ramp\nmeta kind \"function\"\nnode 2 f_pos\nnode 3 f_swizzle a=@2 mask=\"x\"\nnode 1 f_out in=@3\nend\nnode 1 pixel_processor fn=\"ramp\"\nnode 2 pixel_processor fn=\"ramp\"\nnode 3 grad_warp in=@1 map=@2 intensity=16 {tile}\noutput o 3\n"
        );
        let g = Graph::parse(&g).unwrap_or_else(|e| panic!("{e}"));
        let t = &g.evaluate(Some(64)).unwrap()["o"];
        (t.px[10 * 64][0], t.px[10 * 64 + 20][0])
    }

    #[test]
    fn a_sampler_with_nothing_connected_reads_zero() {
        let g = "size 8\nsubgraph f\nmeta kind \"function\"\nnode 2 f_pos\nnode 3 f_sample_gray a=@2 slot=\"in2\" filter=0\nnode 4 f_float v=0.25\nnode 5 f_add a=@3 b=@4\nnode 1 f_out in=@5\nend\nnode 1 color r=1 g=1 b=1\nnode 2 pixel_processor fn=\"f\" in=@1\noutput o 2\n";
        let g = Graph::parse(g).unwrap_or_else(|e| panic!("{e}"));
        let t = &g.evaluate(Some(8)).unwrap()["o"];
        assert!((t.px[9][0] - 0.25).abs() < 1e-3, "{:?}", t.px[9]);
    }

    #[test]
    fn an_axis_that_does_not_repeat_has_no_slope_across_its_edge() {
        let (edge, inside) = first_column("tile_x=0 tile_y=0");
        assert!((edge - 0.5 / 64.0).abs() < 2e-3, "{edge}");
        // inside, the same move as a repeating map
        assert!((inside - (20.5 + 4.0) / 64.0).abs() < 2e-3, "{inside}");
        let (wrapped, _) = first_column("");
        assert!((wrapped - edge).abs() > 0.05, "{wrapped}");
    }
}

#[cfg(test)]
mod compiled_size_tests {
    use crate::graph::Graph;

    fn run(graph: &str) -> crate::tex::Tex {
        Graph::parse(graph).unwrap_or_else(|e| panic!("{e}")).evaluate(Some(8)).unwrap()["o"].clone()
    }

    // a ramp in x at 4 pixels, then a levels at 8 that changes nothing
    const RAMP: &str = "subgraph ramp\nmeta kind \"function\"\nnode 2 f_pos\nnode 3 f_swizzle a=@2 mask=\"x\"\nnode 1 f_out in=@3\nend\nnode 1 pixel_processor fn=\"ramp\" fn.osize_log2_x=\"two\" fn.osize_log2_y=\"two\"\nsubgraph two\nmeta kind \"function\"\nnode 2 f_float v=2\nnode 1 f_out in=@2\nend\n";

    #[test]
    fn enlarging_keeps_the_edge_in_a_compiled_graph_and_wraps_otherwise() {
        let body = format!("{RAMP}node 2 levels_mid in=@1 osize_mode=1\noutput o 2\n");
        let plain = run(&format!("size 8\n{body}"));
        let compiled = run(&format!("size 8\nmeta compiled \"1\"\n{body}"));
        // the first pixel of the 8 is a quarter of a source pixel before the first centre: it stays at the first value
        assert!((compiled.px[0][0] - 0.125).abs() < 1e-5, "{}", compiled.px[0][0]);
        assert!(plain.px[0][0] > 0.125, "{}", plain.px[0][0]);
    }

    #[test]
    fn a_transform_in_a_compiled_graph_reads_the_input_at_its_own_size() {
        // nearest on the 4 pixels of the ramp, at 8 pixels: pairs of equal values
        let t = run(&format!("size 8\nmeta compiled \"1\"\n{RAMP}node 2 transform_matrix in=@1 filter=0 mip=0 osize_mode=1\noutput o 2\n"));
        assert_eq!((t.w, t.h), (8, 8));
        assert_eq!(t.px[0][0], t.px[1][0]);
        assert_eq!(t.px[2][0], t.px[3][0]);
        assert!((t.px[2][0] - 0.375).abs() < 1e-5);
    }

    #[test]
    fn nearest_filtering_with_an_automatic_mip_repeats_pixels_when_it_enlarges() {
        let at = |rest: &str| run(&format!("size 8\nmeta compiled \"1\"\n{RAMP}node 2 transform_matrix in=@1 {rest} osize_mode=1\noutput o 2\n"));
        let t = at("filter=0 mip=31");
        let row: Vec<f32> = (0..8).map(|x| t.px[x][0]).collect();
        assert_eq!(row, [0.125, 0.125, 0.375, 0.375, 0.625, 0.625, 0.875, 0.875]);
        // with the flip it reads the same pixels the other way round
        let t = at("filter=0 mip=31 m00=-1");
        let row: Vec<f32> = (0..8).map(|x| t.px[x][0]).collect();
        assert_eq!(row, [0.875, 0.875, 0.625, 0.625, 0.375, 0.375, 0.125, 0.125]);
        // bilinear keeps doubling: no two neighbours alike in the middle
        let t = at("filter=1 mip=31");
        assert_ne!(t.px[2][0], t.px[3][0]);
    }

    #[test]
    fn a_size_changing_unequally_reduces_each_axis_on_its_own() {
        use super::reduced_per_axis;
        let mut t = crate::tex::Tex::solid(8, 8, [0.0, 0.0, 0.0, 1.0]);
        for y in 0..8 {
            for x in 0..8 {
                t.px[y * 8 + x] = [x as f32 / 8.0, y as f32 / 8.0, 0.0, 1.0];
            }
        }
        let o = reduced_per_axis(&t, 8, 2);
        assert_eq!((o.w, o.h), (8, 2));
        // x untouched, y the mean of four rows
        assert!((o.px[3][0] - 3.0 / 8.0).abs() < 1e-4);
        assert!((o.px[3][1] - 1.5 / 8.0).abs() < 1e-4);
        assert!((o.px[8 + 3][1] - 5.5 / 8.0).abs() < 1e-4);
        // an axis smaller than the size stays, for doubling to take on
        let o = reduced_per_axis(&t, 16, 4);
        assert_eq!((o.w, o.h), (8, 4));
    }

    #[test]
    fn a_small_pixel_processor_in_a_compiled_graph_reads_the_graphs_size() {
        // a node of 4 x 4 in a graph of 8: f_size is the graph's, f_own_size the node's
        let at = |kind: &str, meta: &str| {
            let text = format!(
                "size 8\n{meta}subgraph f\nmeta kind \"function\"\nnode 2 {kind}\nnode 3 f_swizzle a=@2 mask=\"x\"\nnode 4 f_float v=8\nnode 5 f_div_large a=@3 b=@4\nnode 1 f_out in=@5\nend\nsubgraph two\nmeta kind \"function\"\nnode 2 f_float v=2\nnode 1 f_out in=@2\nend\nnode 1 pixel_processor fn=\"f\" fn.osize_log2_x=\"two\" fn.osize_log2_y=\"two\"\noutput o 1\n"
            );
            let t = run(&text);
            assert_eq!((t.w, t.h), (4, 4));
            t.px[0][0]
        };
        assert_eq!(at("f_size", "meta compiled \"1\"\n"), 1.0);
        assert_eq!(at("f_own_size", "meta compiled \"1\"\n"), 0.5);
        // a graph of our own keeps the node's size
        assert_eq!(at("f_size", ""), 0.5);
    }

    #[test]
    fn sharpen_in_a_compiled_graph_reads_neighbours_one_input_pixel_away() {
        // on a ramp the differences cancel, in any pixel of a straight stretch
        let t = run(&format!(
            "size 8\nmeta compiled \"1\"\n{RAMP}node 2 laplacian_sharpen in=@1 tile_x=0 tile_y=0 intensity=0.5 osize_mode=1\noutput o 2\n"
        ));
        assert_eq!((t.w, t.h), (8, 8));
        assert!((t.px[8 * 2 + 3][0] - (3.5 / 8.0)).abs() < 1e-4, "{}", t.px[8 * 2 + 3][0]);
    }

    #[test]
    fn a_pixel_processor_in_a_compiled_graph_samples_the_input_at_its_own_size() {
        let f = "subgraph s\nmeta kind \"function\"\nnode 2 f_pos\nnode 3 f_sample_gray a=@2 filter=0\nnode 1 f_out in=@3\nend\n";
        let t = run(&format!("size 8\nmeta compiled \"1\"\n{RAMP}{f}node 2 pixel_processor fn=\"s\" in=@1 osize_mode=1\noutput o 2\n"));
        assert_eq!(t.px[0][0], t.px[1][0]);
        assert!((t.px[2][0] - 0.375).abs() < 2e-3, "{}", t.px[2][0]);
    }

    #[test]
    fn a_level_the_transform_chooses_fades_at_an_edge_over_its_own_pixel() {
        // an 8 x 8 white squeezed by 3 at level 3 (1 x 1), not repeating vertically, read bilinearly over black
        let g = Graph::parse("size 8\nmeta compiled \"1\"\nnode 1 color r=1 g=1 b=1 osize_log2_x=3 osize_log2_y=3\nnode 2 transform_matrix tile_x=1 tile_y=0 filter=1 mip=3 in=@1 m00=1 m01=0 m10=0 m11=3 osize_log2_x=3 osize_log2_y=3\noutput o 2\n").unwrap();
        let t = &g.evaluate(Some(8)).unwrap()["o"];
        let col: Vec<f32> = (0..8).map(|y| t.px[y * 8][0]).collect();
        let want = [0.0, 0.0625, 0.4375, 0.8125, 0.8125, 0.4375, 0.0625, 0.0];
        assert!(col.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-3), "{col:?}");
    }

    #[test]
    fn an_enlarging_transform_fades_over_a_pixel_of_the_result_at_any_level() {
        // baked_lighting_material: an 8 x 8 enlarged at level 1, not repeating vertically; the level's pixel would fade a quarter of the image
        let g = Graph::parse("size 64\nmeta compiled \"1\"\nnode 1 color r=1 g=1 b=1 osize_log2_x=3 osize_log2_y=3\nnode 2 transform_matrix tile_x=1 tile_y=0 filter=1 mip=1 in=@1 osize_log2_x=6 osize_log2_y=6\noutput o 2\n").unwrap();
        let t = &g.evaluate(Some(64)).unwrap()["o"];
        assert!(t.px[4 * 64][0] > 0.99, "{}", t.px[4 * 64][0]);
    }
}

#[cfg(test)]
mod compiled_function_tests {
    use crate::graph::Graph;

    fn value(nodes: &str) -> f32 {
        let g = format!("size 8\nsubgraph f\nmeta kind \"function\"\n{nodes}end\nnode 1 color fn.r=\"f\"\noutput o 1\n");
        Graph::parse(&g).unwrap_or_else(|e| panic!("{e}\n{g}")).evaluate(Some(8)).unwrap()["o"].px[0][0]
    }

    #[test]
    fn dividing_by_zero_and_the_log_of_zero_saturate() {
        let huge = value("node 2 f_float v=0.5\nnode 3 f_float v=0\nnode 4 f_div_large a=@2 b=@3\nnode 1 f_out in=@4\n");
        assert!(huge > 1e20, "{huge}");
        let low = value("node 2 f_float v=0\nnode 3 f_log_floor a=@2\nnode 1 f_out in=@3\n");
        assert!(low < -1e20, "{low}");
        // and nothing but zero over zero is zero
        assert_eq!(value("node 2 f_float v=0\nnode 3 f_div_large a=@2 b=@2\nnode 1 f_out in=@3\n"), 0.0);
    }

    #[test]
    fn float_mod_works_in_single_precision() {
        // 1.0 mod 0.2 is 0 in single precision, nearly 0.2 in double
        let v = value("node 2 f_float v=1\nnode 3 f_float v=0.2\nnode 4 f_mod a=@2 b=@3\nnode 1 f_out in=@4\n");
        assert!(v.abs() < 1e-5, "{v}");
    }

    fn sampled(filter: &str, at: [f32; 2]) -> f32 {
        // the ramp in x on 4 pixels: 0.125 0.375 0.625 0.875
        let text = format!(
            "size 4\nsubgraph ramp\nmeta kind \"function\"\nnode 2 f_pos\nnode 3 f_swizzle a=@2 mask=\"x\"\nnode 1 f_out in=@3\nend\nsubgraph s\nmeta kind \"function\"\nnode 2 f_vec2 x={} y={}\nnode 3 f_sample_gray a=@2 {filter}\nnode 1 f_out in=@3\nend\nnode 1 pixel_processor fn=\"ramp\"\nnode 2 pixel_processor fn=\"s\" in=@1\noutput o 2\n",
            at[0], at[1]
        );
        Graph::parse(&text).unwrap_or_else(|e| panic!("{e}")).evaluate(Some(4)).unwrap()["o"].px[0][0]
    }

    #[test]
    fn the_filter_picks_nearest_or_bilinear_and_repeat_or_edge() {
        assert!((sampled("filter=0", [0.3, 0.5]) - 0.375).abs() < 1e-3);
        assert!((sampled("filter=1", [0.25, 0.5]) - 0.25).abs() < 1e-3);
        // past the right end: repeats to the first pixel, or stays on the last
        assert!((sampled("filter=0", [1.1, 0.5]) - 0.125).abs() < 1e-3);
        assert!((sampled("filter=2", [1.1, 0.5]) - 0.875).abs() < 1e-3);
        assert!((sampled("filter=3", [1.1, 0.5]) - 0.875).abs() < 1e-3);
        // without a filter: bilinear and repeating, as always
        assert!((sampled("", [0.25, 0.5]) - 0.25).abs() < 1e-3);
    }
}

#[cfg(test)]
mod transform_mip_tests {
    use super::transform_mip;

    #[test]
    fn codes_30_and_31_take_the_level_from_the_scale() {
        let half = [4.0, 0.0, 0.0, 4.0];
        assert_eq!((transform_mip(30, half), transform_mip(31, half), transform_mip(3, half)), (2, 2, 3));
    }
}

#[cfg(test)]
mod own_size_tests {
    #[test]
    fn a_parameter_reads_the_size_of_its_node() {
        let text = "size 64\nsubgraph f\nmeta kind \"function\"\nnode 2 f_own_size\nnode 3 f_swizzle a=@2 mask=\"x\"\nnode 4 f_float v=64\nnode 5 f_div_large a=@3 b=@4\nnode 1 f_out in=@5\nend\nnode 1 color fn.r=\"f\" g=0 b=0 osize_log2_x=4 osize_log2_y=4\noutput o 1\n";
        let t = &crate::graph::Graph::parse(text).unwrap().evaluate(Some(64)).unwrap()["o"];
        assert_eq!(t.px[0][0], 0.25);
    }
}

#[cfg(test)]
mod warp_plan_tests {
    use super::*;
    use crate::measured::{FORMAT_8_BIT, FORMAT_16_BIT};
    use crate::tex::{Grey, GreyOut, Steps};

    fn bits(out: Option<GreyOut>) -> Option<(bool, Vec<u32>, u32)> {
        out.map(|o| match o {
            GreyOut::F(g, a) => (false, g.px.iter().map(|v| v.to_bits()).collect(), a.to_bits()),
            GreyOut::Q(q) => (true, q.px.iter().map(|&k| u32::from(k)).collect(), q.div.to_bits()),
        })
    }

    fn warp(intensity: f32, aspect: [f32; 2]) -> Node {
        let mut n = Node { kind: "grad_warp".into(), ..Default::default() };
        n.nums.insert("intensity".into(), intensity * INTENSITY_SPAN);
        n.nums.insert("aspect_x".into(), aspect[0]);
        n.nums.insert("aspect_y".into(), aspect[1]);
        n
    }

    /// A grey warp reading as its plan says gives what it gives without one: inputs of several sizes, read for results of
    /// others, moved a little, across the edges and to no finite position, in every way of holding the result.
    #[test]
    fn a_planned_grey_warp_is_the_warp() {
        let grey = |w: usize, h: usize| Grey::from_fn(w, h, |u, v| ((0.5 + 0.45 * math::sin(u * 13.0 + v * 5.0)) * 65535.0).round() / 65535.0);
        let map = Grey::from_fn(29, 23, |u, v| 0.5 + 0.4 * math::sin(u * 9.0) * math::cos(v * 7.0));
        let mut steps = vec![None];
        for fmt in [COMPILED_16_BIT, COMPILED_8_BIT, FORMAT_16_BIT, FORMAT_8_BIT] {
            let div = if matches!(fmt, COMPILED_8_BIT | FORMAT_8_BIT) { STEPS_8 as f32 } else { STEPS_16 as f32 };
            steps.extend([false, true].map(|read_rounding| Some(Steps { read_rounding, fmt, div })));
        }
        let (mut planned, mut done, mut odd) = (0, 0, 0);
        for (tw, th) in [(31, 17), (64, 64), (8, 40), (1, 1), (2, 3)] {
            let t = grey(tw, th);
            for size in [[31, 17], [50, 9], [1, 1], [16, 16]] {
                for intensity in [0.0, 0.0002, 0.003, 0.05, -0.4, 3.0, 1e30, f32::INFINITY, f32::NAN] {
                    for aspect in [[1.0, 1.0], [0.25, -2.0]] {
                        let n = warp(intensity, aspect);
                        let slopes = Rc::new(grad_warp_slopes(&n, &map, size));
                        let key = WarpPlanKey::of(&n, &t).unwrap();
                        let plan = WarpPlan::new(&n, key, &slopes);
                        planned += plan.reads.iter().filter(|r| r.0 != PLAN_DONE).count();
                        done += plan.reads.iter().filter(|r| r.0 == PLAN_DONE).count();
                        odd += usize::from(plan.odd);
                        for st in &steps {
                            let (a, b) =
                                (grad_warp_grey(&n, &t, &slopes, st.as_ref(), None), grad_warp_grey(&n, &t, &slopes, st.as_ref(), Some(&plan)));
                            assert!(bits(a) == bits(b), "{tw}x{th} to {size:?}, {intensity} {aspect:?}, {st:?}");
                        }
                    }
                }
            }
        }
        assert!(planned > 10_000 && done > 1000 && odd > 10, "{planned} planned, {done} not, {odd} odd");
    }

    /// A plan made for other reads (another intensity or aspect), another input or other slopes isn't followed; a warp
    /// whose axes don't all repeat has none.
    #[test]
    fn a_plan_for_other_reads_is_not_followed() {
        let wave = |a: f32, b: f32| Grey::from_fn(16, 16, move |u, v| 0.5 + 0.4 * math::sin(u * a) * math::cos(v * b));
        let (map, other_map) = (wave(9.0, 7.0), wave(5.0, 11.0));
        let (t, other_t) = (Grey::from_fn(16, 16, |u, v| math::sin(u * 20.0) * v), Grey::from_fn(16, 17, |u, v| math::sin(u * 20.0) * v));
        let n = warp(0.05, [1.0, 1.0]);
        let slopes = Rc::new(grad_warp_slopes(&n, &map, [16, 16]));
        let plans: Vec<WarpPlan> = [n.clone(), warp(0.08, [1.0, 1.0]), warp(0.05, [1.5, 1.0]), warp(0.05, [1.0, 0.5])]
            .iter()
            .map(|n| WarpPlan::new(n, WarpPlanKey::of(n, &t).unwrap(), &slopes))
            .collect();
        let (along_other, fewer) = (grad_warp_slopes(&n, &other_map, [16, 16]), grad_warp_slopes(&n, &map, [16, 8]));
        for (t, slopes) in [(&t, &*slopes), (&other_t, &*slopes), (&t, &along_other), (&t, &fewer)] {
            for p in &plans {
                assert!(bits(grad_warp_grey(&n, t, slopes, None, None)) == bits(grad_warp_grey(&n, t, slopes, None, Some(p))));
            }
        }
        let keys: Vec<_> = plans.iter().map(|p| p.key).collect();
        assert!(keys.iter().enumerate().all(|(i, a)| keys.iter().skip(i + 1).all(|b| a != b)), "{keys:?}");
        assert_ne!(WarpPlanKey::of(&n, &t), WarpPlanKey::of(&n, &other_t));
        let mut edge = warp(0.05, [1.0, 1.0]);
        edge.nums.insert("tile_y".into(), 0.0);
        assert_eq!(WarpPlanKey::of(&edge, &t), None);
    }
}

#[cfg(test)]
mod transform_rows_tests {
    use super::*;
    use crate::measured::{FORMAT_8_BIT, FORMAT_16_BIT};
    use crate::tex::{GreyOut, Steps, ToImage, ToSteps};
    use std::cell::Cell;

    thread_local! {
        /// every read of a transform worked out for each pixel, as before columns and rows had theirs
        pub(super) static BY_PIXEL: Cell<bool> = const { Cell::new(false) };
    }

    /// What `f` gives reading by columns and rows, and reading each pixel.
    fn both<T>(f: impl Fn() -> T) -> (T, T) {
        let by_axis = f();
        BY_PIXEL.with(|b| b.set(true));
        let by_pixel = f();
        BY_PIXEL.with(|b| b.set(false));
        (by_axis, by_pixel)
    }

    fn grey_bits(o: GreyOut) -> (bool, Vec<u32>, u32) {
        match o {
            GreyOut::F(g, a) => (false, g.px.iter().map(|v| v.to_bits()).collect(), a.to_bits()),
            GreyOut::Q(q) => (true, q.px.iter().map(|&k| u32::from(k)).collect(), q.div.to_bits()),
        }
    }

    /// A transform without rotation or shear reading by columns and rows gives what reading each pixel gives: inputs and
    /// results of several sizes, scales up and down, flips, zero and huge ones, offsets, edges that repeat or fade,
    /// pyramid levels, RGBA and grey in every way of holding it.
    #[test]
    fn a_transform_by_columns_and_rows_is_by_pixels() {
        let value = |i: usize| match i % 37 {
            5 => -0.0,
            11 => 1e30,
            17 => -3.0,
            23 => 2.5,
            _ => ((i * 7919 % 65536) as f32 / 65535.0 * 65535.0).round() / 65535.0,
        };
        let inputs = [(16, 16), (7, 5), (1, 1), (3, 64), (64, 3), (40, 24), (2, 2)];
        let sizes = [[16, 16], [5, 9], [1, 1], [33, 7], [64, 64], [128, 32], [0, 4]];
        let scales = [1.0, 2.0, 0.5, -1.0, 0.25, 3.7, -0.0, 0.0, 1e-8, 1e8, -17.3, 4.0, 8.0];
        let shears = [0.0, -0.0, 0.0, 0.3];
        let offsets = [0.0, 0.13, -0.77, 0.5, 1e7, -0.0];
        let mips = [31.0, 30.0, 0.0, 2.0, 5.0];
        let mut steps = vec![None];
        for fmt in [COMPILED_16_BIT, COMPILED_8_BIT, FORMAT_16_BIT, FORMAT_8_BIT] {
            let div = if matches!(fmt, COMPILED_8_BIT | FORMAT_8_BIT) { STEPS_8 as f32 } else { STEPS_16 as f32 };
            steps.extend([false, true].map(|read_rounding| Some(Steps { read_rounding, fmt, div })));
        }
        let mut seed = 12345u64;
        let mut pick = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        let mut by_axis = 0;
        for case in 0..3000 {
            let (tw, th) = inputs[pick(inputs.len())];
            let size = sizes[pick(sizes.len())];
            let mut n = Node { kind: "transform_matrix".into(), ..Default::default() };
            let mut set = |k: &str, v: f32| {
                n.nums.insert(k.into(), v);
            };
            let (m00, m11) = (scales[pick(scales.len())], scales[pick(scales.len())]);
            let (m01, m10) = (shears[pick(shears.len())], shears[pick(shears.len())]);
            let filter = if pick(4) == 0 { 0.0 } else { 1.0 };
            for (k, v) in [("m00", m00), ("m01", m01), ("m10", m10), ("m11", m11), ("filter", filter)] {
                set(k, v);
            }
            set("offset_x", offsets[pick(offsets.len())]);
            set("offset_y", offsets[pick(offsets.len())]);
            set("tile_x", pick(2) as f32);
            set("tile_y", pick(2) as f32);
            set("mip", mips[pick(mips.len())]);
            let bg = if pick(2) == 0 { [0.0; 4] } else { [0.2, 0.4, 0.6, 0.8] };
            for (k, v) in [("bg_r", bg[0]), ("bg_g", bg[1]), ("bg_b", bg[2]), ("bg_a", bg[3])] {
                set(k, v);
            }
            by_axis += usize::from(filter > 0.5 && m01 == 0.0 && m10 == 0.0);
            let rgba = Image { w: tw, h: th, px: (0..tw * th).map(|i| [value(i), value(i + 3), value(i + 9), value(i + 1) * 0.5]).collect() };
            let grey = Image { w: tw, h: th, px: (0..tw * th).map(value).collect() };
            let what = format!("case {case}: {tw}x{th} to {size:?}, {:?}", n.nums);
            let (a, b) = both(|| transform_matrix(&n, &rgba, size, bg, ToImage));
            assert!((a.w, a.h) == (b.w, b.h) && a.px.iter().flatten().zip(b.px.iter().flatten()).all(|(x, y)| x.to_bits() == y.to_bits()), "{what}");
            let st = steps[pick(steps.len())];
            for st in [None, st] {
                let (a, b) = both(|| grey_bits(transform_matrix(&n, &grey, size, bg[0], ToSteps(st.as_ref()))));
                assert!(a == b, "{what}, {st:?}");
            }
        }
        assert!(by_axis > 1000, "{by_axis} read by columns and rows");
    }
}

#[cfg(test)]
mod doubling_tests {
    use super::*;
    use crate::measured::{FORMAT_8_BIT, FORMAT_16_BIT};

    /// The doubling as it was: pixel by pixel, each doubling held in the node's format by two passes over the image.
    fn doubled_by_pixel<P: Pixel>(t: &Image<P>, w: usize, h: usize, tx: bool, ty: bool, format: u32) -> Image<P> {
        let columns = |t: &Image<P>, wrap: bool| {
            let (w, h) = (t.w, t.h);
            let nb = |x: usize, left: bool| match (left, wrap) {
                (true, true) => (x + w - 1) % w,
                (true, false) => x.saturating_sub(1),
                (false, true) => (x + 1) % w,
                (false, false) => (x + 1).min(w - 1),
            };
            let px = (0..2 * w * h)
                .map(|k| {
                    let (col, y) = (k % (2 * w), k / (2 * w));
                    let (x, left) = (col / 2, col % 2 == 0);
                    t.px_at(y * w + x).zip(t.px_at(y * w + nb(x, left)), |a, b| DOUBLING_NEAR * a + DOUBLING_FAR * b)
                })
                .collect();
            Image { w: 2 * w, h, px }
        };
        let rows = |t: &Image<P>, wrap: bool| {
            let (w, h) = (t.w, t.h);
            let nb = |y: usize, up: bool| match (up, wrap) {
                (true, true) => (y + h - 1) % h,
                (true, false) => y.saturating_sub(1),
                (false, true) => (y + 1) % h,
                (false, false) => (y + 1).min(h - 1),
            };
            let px = (0..2 * w * h)
                .map(|k| {
                    let (x, row) = (k % w, k / w);
                    let (y, up) = (row / 2, row % 2 == 0);
                    t.px_at(y * w + x).zip(t.px_at(nb(y, up) * w + x), |a, b| DOUBLING_NEAR * a + DOUBLING_FAR * b)
                })
                .collect();
            Image { w, h: 2 * h, px }
        };
        let mut o = t.clone();
        while o.w < w || o.h < h {
            if o.w < w {
                o = columns(&o, tx);
            }
            if o.h < h {
                o = rows(&o, ty);
            }
            if matches!(format, COMPILED_8_BIT | COMPILED_16_BIT) {
                crate::ops::round_to_16bit_read(&mut o);
                crate::ops::apply_format(&mut o, format);
            }
        }
        o
    }

    fn same<P: Pixel>(a: &Image<P>, b: &Image<P>) -> bool {
        let bits = |t: &Image<P>| t.px.iter().flat_map(|p| p.rgba()).map(f32::to_bits).collect::<Vec<_>>();
        (a.w, a.h) == (b.w, b.h) && bits(a) == bits(b)
    }

    /// Doubling a row at a time, each value held in the format as it is made, gives what doubling pixel by pixel and
    /// holding the whole image after each doubling gives: small and odd sizes, one axis or both, to powers of two and
    /// past them, edges that repeat or not, every format, RGBA and grey, values outside 0..1 and none.
    #[test]
    fn doubling_by_rows_is_doubling_by_pixels() {
        let value = |i: usize| match i % 29 {
            3 => -0.0,
            7 => 1e30,
            11 => -3.0,
            13 => f32::NAN,
            17 => 1.5,
            _ => (i * 7919 % 65536) as f32 / 65535.0,
        };
        let mut cases = 0;
        for (tw, th) in [(1, 1), (2, 3), (5, 1), (1, 4), (7, 5), (16, 16), (3, 33)] {
            let rgba = Image { w: tw, h: th, px: (0..tw * th).map(|i| [value(i), value(i + 5), value(i + 12), value(i + 2)]).collect::<Vec<_>>() };
            let grey = Image { w: tw, h: th, px: (0..tw * th).map(value).collect::<Vec<_>>() };
            for (w, h) in [(tw, th), (2 * tw, th), (tw, 4 * th), (8 * tw, 2 * th), (3 * tw + 1, 2 * th + 1), (64, 64)] {
                for (tx, ty) in [(true, true), (false, false), (true, false), (false, true)] {
                    for format in [0, COMPILED_8_BIT, COMPILED_16_BIT, FORMAT_8_BIT, FORMAT_16_BIT, COMPILED_HALF] {
                        let what = format!("{tw}x{th} to {w}x{h}, repeats {tx} {ty}, format {format}");
                        assert!(same(&doubled_to(&rgba, w, h, tx, ty, format), &doubled_by_pixel(&rgba, w, h, tx, ty, format)), "RGBA {what}");
                        assert!(same(&doubled_to(&grey, w, h, tx, ty, format), &doubled_by_pixel(&grey, w, h, tx, ty, format)), "grey {what}");
                        cases += 1;
                    }
                }
            }
        }
        assert_eq!(cases, 7 * 6 * 4 * 6);
    }
}

#[cfg(test)]
mod line_blur_rows_tests {
    use super::*;

    // The line blurs as they were, each pixel working out its own row, column, shift and weights: the reference.
    fn transposed_reference<P: Pixel>(t: &Image<P>) -> Image<P> {
        let mut px = vec![P::NONE; t.px.len()];
        let h = t.h.max(1);
        crate::par::for_each_run_mut(&mut px, h * 16, |start, chunk| {
            for (i, d) in chunk.iter_mut().enumerate() {
                let k = start + i;
                *d = t.px_at((k % h) * t.w + k / h);
            }
        });
        Image { w: t.h, h: t.w, px }
    }

    fn direct_reference<P: Pixel>(t: &Image<P>, slope: f32, r: f32, tx: bool, ty: bool) -> Image<P> {
        let (w, h) = (t.w as i64, t.h as i64);
        let row = |y: i64| if ty { y.rem_euclid(h) } else { y.clamp(0, h - 1) };
        let col = |x: i64| if tx { x.rem_euclid(w) } else { x.clamp(0, w - 1) };
        let read = |x: i64, y: i64, off: f64| {
            let (i, k) = shear_lerp(y as f64 + off);
            let x = col(x);
            lerp_rows(t.px_at((row(i) * w + x) as usize), t.px_at((row(i + 1) * w + x) as usize), k)
        };
        let side = (r - 0.5).max(0.0);
        let mut out = t.clone();
        crate::tex::par_rows(&mut out.px, t.w, |start, chunk| {
            for (i, d) in chunk.iter_mut().enumerate() {
                let k = (start + i) as i64;
                let (x, y) = (k % w, k / w);
                let (l, m, n) = (read(x - 1, y, -f64::from(slope)), t.px_at(k as usize), read(x + 1, y, f64::from(slope)));
                *d = m.zip(l.zip(n, |l, n| l + n), |m, ln| (m + side * ln) / (2.0 * r));
            }
        });
        out
    }

    fn sheared_reference<P: Pixel>(t: &Image<P>, slope: f32, r: f32, tx: bool, ty: bool) -> Option<Image<P>> {
        let (w, h) = (t.w as i64, t.h as i64);
        let (r64, slope) = (f64::from(r), f64::from(slope));
        let pad = r64.ceil() as i64 + 2;
        let shift = |x: i64| (x as f64 + 0.5 - w as f64 / 2.0) * slope;
        // rows past the image's top and bottom hold what shears out of it, when the rows don't repeat
        let extra = if ty { 0 } else { (slope.abs() * (w as f64 / 2.0 + pad as f64 + r64)) as i64 + 3 };
        let row = |y: i64| if ty { y.rem_euclid(h) } else { y.clamp(0, h - 1) };
        let rows = (h + 2 * extra) as usize;
        let span = (w + 2 * pad) as usize;
        if rows > MAX_SHEARED_SIDE || span > MAX_SHEARED_SIDE {
            return None;
        }
        // the sheared image, averaged along its rows; columns `0..w` of it are kept
        let blurred: Vec<Vec<P>> = crate::tex::par_map(rows, |ry| {
            let y = ry as i64 - extra;
            let mut cum = vec![[0.0f64; 4]; span + 1];
            for k in 0..span {
                let at = k as i64 - pad;
                let x = if tx { at } else { at.clamp(0, w - 1) };
                let (i, f) = shear_lerp(y as f64 + shift(x));
                let cx = x.rem_euclid(w);
                let p = lerp_rows(t.px_at((row(i) * w + cx) as usize), t.px_at((row(i + 1) * w + cx) as usize), f);
                let before = get(&cum, k);
                if let Some(next) = cum.get_mut(k + 1) {
                    *next = std::array::from_fn(|c| get(&before, c) + f64::from(p.ch(c)));
                }
            }
            // the integral of the row, a stepped function, up to a position inside it
            let integral = |x: f64, c: usize| {
                let x = x.clamp(0.0, span as f64);
                let i = (x.floor() as usize).min(span.saturating_sub(1));
                let (a, b) = (get(&get(&cum, i), c), get(&get(&cum, i + 1), c));
                a + (b - a) * (x - i as f64)
            };
            (0..t.w)
                .map(|x| {
                    let centre = (x as i64 + pad) as f64 + 0.5;
                    P::from_ch(|c| ((integral(centre + r64, c) - integral(centre - r64, c)) / (2.0 * r64)) as f32)
                })
                .collect()
        });
        let mut out = t.clone();
        crate::tex::par_rows(&mut out.px, t.w, |start, chunk| {
            for (i, d) in chunk.iter_mut().enumerate() {
                let k = (start + i) as i64;
                let (x, y) = (k % w, k / w);
                let (j, f) = shear_lerp(y as f64 - shift(x));
                let at = |q: i64| if ty { q.rem_euclid(h) as usize } else { (q + extra).clamp(0, rows as i64 - 1) as usize };
                let read = |row: usize| blurred.get(row).and_then(|r| r.get(x as usize).copied()).unwrap_or(P::NONE);
                *d = lerp_rows(read(at(j)), read(at(j + 1)), f);
            }
        });
        Some(out)
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
        fn unit(&mut self) -> f32 {
            (self.next() >> 40) as f32 / (1u64 << 24) as f32
        }
    }

    /// An image of `w` x `h` with values in 0..1, and with `odd` some NaN, infinities, -0 and values past 0..1. The values
    /// are products, with bits finer than one grid: on a grid `a + (b - a)` is always `b`, and a lerp at weight 1 reads as
    /// the next row's at weight 0.
    fn image<P: Pixel>(w: usize, h: usize, rng: &mut Rng, odd: bool) -> Image<P> {
        let values: Vec<f32> = (0..w * h * P::CH)
            .map(|_| match rng.below(if odd { 11 } else { 1 }) {
                1 => f32::NAN,
                2 => -0.0,
                3 => f32::INFINITY,
                4 => 1.5,
                5 => -0.25,
                _ => rng.unit() * rng.unit(),
            })
            .collect();
        let px = (0..w * h).map(|i| P::from_ch(|c| values[i * P::CH + c])).collect();
        Image { w, h, px }
    }

    /// The bits of each channel, every NaN as one: which NaN a sum of two gives is the compiler's choice of operand
    /// order, not the program's (Rust leaves NaN bits open).
    fn bits<P: Pixel>(t: &Image<P>) -> Vec<u32> {
        t.px.iter().flat_map(|p| (0..P::CH).map(move |c| if p.ch(c).is_nan() { f32::NAN.to_bits() } else { p.ch(c).to_bits() })).collect()
    }

    fn same<P: Pixel>(rng: &mut Rng, rounds: usize) -> [usize; 2] {
        // slopes whose shifts sum with a row exactly and ones that don't (the tiny ones), with ties and odd widths
        let slopes = [1.0f32, -1.0, 0.5, -0.25, 0.37, -0.61, 0.999_999_9, 1.000_000_1, 2.5, -7.0, 1e-5, -3e-9, 1.2e-7];
        // boxes as the line blurs give them, and ones that don't sum exactly with a column (the tiny one)
        let radii = [1.5f32, 2.0, 4.313_351_6, 16.447_304, 1.886_561, 7.75, 0.3, 1e-9];
        let mut counted = [0, 0];
        for round in 0..rounds {
            let (w, h) = (1 + rng.below(37) as usize, 1 + rng.below(29) as usize);
            let (tx, ty) = (rng.below(2) == 0, rng.below(2) == 0);
            let t: Image<P> = image(w, h, rng, round % 3 == 2);
            let slope = if rng.below(2) == 0 { slopes[rng.below(slopes.len() as u64) as usize] } else { rng.unit() * 4.0 - 2.0 };
            let r = if rng.below(2) == 0 { radii[rng.below(radii.len() as u64) as usize] } else { 1.5 + rng.unit() * 20.0 };
            if let (Some(a), Some(b)) = (sheared_reference(&t, slope, r, tx, ty), line_blur_sheared(&t, slope, r, tx, ty)) {
                assert_eq!(bits(&a), bits(&b), "sheared {w}x{h} slope {slope} r {r} tx {tx} ty {ty}");
                counted[0] += 1;
            }
            let near = [0.5f32, 1.0, 1.499_999_9, 1.341_174_2][rng.below(4) as usize];
            let r = if rng.below(2) == 0 { near } else { 0.5 + rng.unit() };
            assert_eq!(
                bits(&direct_reference(&t, slope, r, tx, ty)),
                bits(&line_blur_direct(&t, slope, r, tx, ty)),
                "direct {w}x{h} slope {slope} r {r} tx {tx} ty {ty}"
            );
            assert_eq!(bits(&transposed_reference(&t)), bits(&transposed(&t)), "transposed {w}x{h}");
            counted[1] += 1;
        }
        counted
    }

    /// Row by row, with what each row and each column shares worked out once, a line blur draws the bits it drew one
    /// pixel at a time: grey, grey with alpha and colour, every edge mode, shifts that sum exactly and ones that don't.
    #[test]
    fn line_blurs_by_rows_draw_the_bits_they_drew_one_pixel_at_a_time() {
        let mut rng = Rng(0x2545_f491_4f6c_dd1d);
        let counts = [same::<f32>(&mut rng, 1200), same::<[f32; 2]>(&mut rng, 1200), same::<[f32; 4]>(&mut rng, 600)];
        for [sheared, direct] in counts {
            assert!(sheared > 300 && direct > 300, "{sheared} {direct}");
        }
    }

    /// The large images the graphs blur: 1024 square at 45 degrees, repeating and not, and a wide one. And a tall one
    /// whose shifts are too fine to sum with its far rows exactly (there `y + s` rounds to `y`).
    #[test]
    fn large_line_blurs_by_rows_draw_the_same_bits() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for (w, h, slope, r, tx, ty) in [
            (1024, 1024, 1.0f32, 4.813_351_6f32, true, true),
            (1024, 1024, -1.0, 16.947_304, true, false),
            (700, 300, 0.37, 6.2, false, true),
            (3, 20_000, 3e-13, 1.5, true, true),
        ] {
            let t: Image<[f32; 2]> = image(w, h, &mut rng, false);
            assert_eq!(
                bits(&sheared_reference(&t, slope, r, tx, ty).unwrap()),
                bits(&line_blur_sheared(&t, slope, r, tx, ty).unwrap()),
                "{w}x{h} {slope} {r}"
            );
            assert_eq!(bits(&direct_reference(&t, slope * 0.8, 1.3, tx, ty)), bits(&line_blur_direct(&t, slope * 0.8, 1.3, tx, ty)));
            assert_eq!(bits(&transposed_reference(&t)), bits(&transposed(&t)));
        }
    }

    #[test]
    fn a_sum_is_exact_below_the_limit_and_on_the_steps() {
        assert!(sums_exactly(0.0) && sums_exactly(-511.5) && sums_exactly(f64::from(4.313_351_6f32)) && sums_exactly(1.0 / (1u64 << 28) as f64));
        assert!(
            !sums_exactly(1.0 / (1u64 << 29) as f64) && !sums_exactly(f64::NAN) && !sums_exactly(f64::INFINITY) && !sums_exactly((1u64 << 22) as f64)
        );
        assert!(sums_exactly(((1u64 << 22) - 1) as f64) && !sums_exactly(0.1));
    }

    /// Where [`line_blur_values`] blurs the values alone, the node on (value, alpha) pairs keeps the alpha, the same 1 or
    /// +0 everywhere, and draws those values in the first channel: at angles on, near and off the axes, lengths below a
    /// pixel to far past it, all formats, numbers that are not finite, and odd values.
    #[test]
    fn line_blurs_keep_a_constant_alpha() {
        // whether the values draw the pairs' first channel, the alpha kept; and where the line went: along an axis (2),
        // long and sheared (1), or short (0)
        fn check(n: &Node, t: &Image<f32>, a: f32) -> Option<usize> {
            let pairs = Image { w: t.w, h: t.h, px: t.px.iter().map(|&v| [v, a]).collect() };
            let values = line_blur_values(1, n, t, a)?;
            match (values, line_blur_node(1, n, &pairs)) {
                (Ok(v), Ok(p)) => {
                    assert!(p.px.iter().all(|p| p[1].to_bits() == a.to_bits()), "alpha {a} {}x{} {:?}", t.w, t.h, n.nums);
                    let first = Image { w: p.w, h: p.h, px: p.px.iter().map(|p| p[0]).collect() };
                    assert_eq!(bits(&v), bits(&first), "{}x{} {:?}", t.w, t.h, n.nums);
                }
                (Err(_), Err(_)) => {}
                (v, p) => panic!("{:?} {:?} {:?}", v.err(), p.err(), n.nums),
            }
            let s = line_blur_settings(n);
            let (sn, cs) = s.sin_cos;
            if sn.abs() < AXIS_SLACK || cs.abs() < AXIS_SLACK {
                return Some(2);
            }
            let r = |k: usize, size: usize| (s.intensity * s.aspect[k] * size as f32 / INTENSITY_SPAN - LINE_HALF_PIXEL).max(0.0);
            Some(usize::from((r(0, t.w) * cs).abs().max((r(1, t.h) * sn).abs()) >= 1.0))
        }
        let node = |nums: &[(&str, f32)]| Node {
            kind: "line_blur".into(),
            nums: nums.iter().map(|&(k, v)| (k.to_string(), v)).collect(),
            ..Default::default()
        };
        let mut rng = Rng(0x2545_f491_4f6c_dd1d);
        let angles = [0.0f32, 0.25, 0.5, 0.75, 0.125, 0.375, 0.25 + 1e-7, 1e-6, 0.3, -0.13, 1.0, f32::NAN, f32::INFINITY];
        let intensities = [0.0f32, 0.01, 0.4, 1.0, 1.6, 3.0, 10.0, 40.0, 1e30, f32::NAN, f32::INFINITY];
        // short lines, long ones and along an axis
        let mut kept = [0usize; 3];
        for round in 0..2000 {
            // (widths of a power of two too, which a box along an axis in a compiled format sums by a pyramid)
            let (w, h) =
                if round % 5 == 0 { (1 << rng.below(7), 1 << rng.below(7)) } else { (1 + rng.below(40) as usize, 1 + rng.below(33) as usize) };
            let angle = if round % 2 == 0 { angles[round / 2 % angles.len()] } else { rng.unit() * 2.0 - 0.5 };
            let intensity = if round % 3 == 0 { intensities[round / 3 % intensities.len()] } else { rng.unit() * rng.unit() * 60.0 };
            let n = node(&[
                ("angle", angle),
                ("intensity", intensity),
                ("aspect_x", 0.25 + rng.unit() * 2.0),
                ("aspect_y", 0.25 + rng.unit() * 2.0),
                ("tile_x", rng.below(2) as f32),
                ("tile_y", rng.below(2) as f32),
                ("ofmt", [0.0, 5.0, 6.0][rng.below(3) as usize]),
            ]);
            let t: Image<f32> = image(w, h, &mut rng, round % 4 == 0);
            let a = if rng.below(2) == 0 { 1.0 } else { 0.0 };
            if let Some(way) = check(&n, &t, a) {
                kept[way] += 1;
            }
        }
        assert!(kept.iter().all(|&k| k > 200), "{kept:?}");
        // along an axis an intensity of NaN makes the alpha NaN: the values aren't blurred alone
        for angle in [0.0f32, 0.25] {
            let (n, t) = (node(&[("angle", angle), ("intensity", f32::NAN), ("ofmt", 6.0)]), image(16, 8, &mut rng, false));
            assert!(line_blur_values(1, &n, &t, 1.0).is_none());
            let pairs = Image { w: t.w, h: t.h, px: t.px.iter().map(|&v| [v, 1.0f32]).collect() };
            assert!(line_blur_node(1, &n, &pairs).unwrap().px.iter().any(|p| p[1].to_bits() != 1.0f32.to_bits()), "{angle}");
        }
        // long boxes on large images: sums of many ones in f64, sheared and along the axes (by a pyramid in the compiled
        // formats)
        for (w, h, angle, intensity, tile, format, way) in [
            (512, 128, 0.1f32, 40.0f32, 1.0f32, 0.0f32, 1),
            (128, 512, 0.3, 120.0, 0.0, 0.0, 1),
            (1024, 64, 0.02, 200.0, 1.0, 0.0, 1),
            (300, 700, 0.61, 77.7, 0.0, 0.0, 1),
            (1024, 64, 0.0, 40.0, 1.0, 6.0, 2),
            (64, 1024, 0.25, 33.3, 0.0, 5.0, 2),
            (2048, 16, 0.5, 90.0, 1.0, 6.0, 2),
            (300, 200, 0.0, 17.0, 0.0, 6.0, 2),
        ] {
            let t: Image<f32> = image(w, h, &mut rng, false);
            let n = node(&[("angle", angle), ("intensity", intensity), ("tile_x", tile), ("tile_y", 1.0 - tile), ("ofmt", format)]);
            assert_eq!(check(&n, &t, 1.0), Some(way), "{w}x{h} {angle} {intensity}");
        }
    }

    /// Where [`box_blur_values`] blurs the values alone, the node on (value, alpha) pairs keeps the alpha, the same 1 or +0
    /// everywhere, and draws those values in the first channel; where it doesn't, the pairs' alpha changes. Radii below a
    /// pixel to far past the image, all formats, sizes of a power of two (which the compiled formats sum by a pyramid) and
    /// not, numbers that are not finite, and odd values.
    #[test]
    fn box_blurs_keep_a_constant_alpha() {
        fn check(n: &Node, t: &Image<f32>, a: f32) -> bool {
            let pairs = box_blur(n, &Image { w: t.w, h: t.h, px: t.px.iter().map(|&v| [v, a]).collect() });
            let kept = pairs.px.iter().all(|p| p[1].to_bits() == a.to_bits());
            let values = box_blur_values(n, t, a);
            assert_eq!(values.is_some(), kept, "alpha {a} {}x{} {:?}", t.w, t.h, n.nums);
            if let Some(v) = values {
                let first = Image { w: pairs.w, h: pairs.h, px: pairs.px.iter().map(|p| p[0]).collect() };
                assert_eq!(bits(&v), bits(&first), "{}x{} {:?}", t.w, t.h, n.nums);
            }
            kept
        }
        let node = |nums: &[(&str, f32)]| Node {
            kind: "box_blur".into(),
            nums: nums.iter().map(|&(k, v)| (k.to_string(), v)).collect(),
            ..Default::default()
        };
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let intensities = [0.0f32, 0.01, 0.4, 1.0, 1.6, 3.0, 10.0, 40.0, 1e30, f32::NAN, f32::INFINITY, -2.5];
        // blurred alone, and by pairs
        let mut ways = [0usize; 2];
        for round in 0..2000 {
            let (w, h) =
                if round % 3 == 0 { (1 << rng.below(8), 1 << rng.below(8)) } else { (1 + rng.below(40) as usize, 1 + rng.below(33) as usize) };
            let intensity = if round % 3 == 1 { intensities[round / 3 % intensities.len()] } else { rng.unit() * rng.unit() * 60.0 };
            let n = node(&[
                ("intensity", intensity),
                ("aspect_x", 0.25 + rng.unit() * 2.0),
                ("aspect_y", 0.25 + rng.unit() * 2.0),
                ("tile_x", rng.below(2) as f32),
                ("tile_y", rng.below(2) as f32),
                ("ofmt", [0.0, 1.0, 5.0, 6.0, 7.0][rng.below(5) as usize]),
            ]);
            let t: Image<f32> = image(w, h, &mut rng, round % 4 == 0);
            let a = if rng.below(2) == 0 { 1.0 } else { 0.0 };
            ways[usize::from(!check(&n, &t, a))] += 1;
        }
        assert!(ways[0] > 1000 && ways[1] > 20, "{ways:?}");
        // a radius that isn't finite along one axis only: each axis is looked at
        for (ax, ay) in [(f32::NAN, 1.0f32), (1.0, f32::NAN), (f32::INFINITY, 0.5), (0.5, f32::INFINITY)] {
            for format in [0.0f32, 6.0] {
                let t: Image<f32> = image(16, 8, &mut rng, false);
                let n = node(&[("intensity", 3.0), ("aspect_x", ax), ("aspect_y", ay), ("ofmt", format)]);
                let (one, zero) = (check(&n, &t, 1.0), check(&n, &t, 0.0));
                // (a format that holds the pass across may bring it back to one value: there only the pass down surely
                // changes the alpha)
                if format == 0.0 || !ay.is_finite() {
                    assert!(!one && !zero, "{ax} {ay} {format}");
                }
            }
        }
        // long boxes on large images: sums of many ones in f64, and by a pyramid in the compiled formats
        for (w, h, intensity, tile, format) in [
            (2048, 16, 90.0f32, 1.0f32, 6.0f32),
            (16, 2048, 90.0, 1.0, 5.0),
            (1024, 64, 40.0, 0.0, 0.0),
            (300, 700, 77.7, 1.0, 6.0),
            (512, 512, 3.3, 1.0, 7.0),
        ] {
            let t: Image<f32> = image(w, h, &mut rng, false);
            let n = node(&[("intensity", intensity), ("tile_x", tile), ("tile_y", tile), ("ofmt", format)]);
            assert!(check(&n, &t, 1.0) && check(&n, &t, 0.0), "{w}x{h} {intensity} {format}");
        }
    }

    /// Where [`dir_warp_grey`] moves the values alone, the node on (value, alpha) pairs keeps the alpha, the same 1 or +0
    /// everywhere, and draws those values in the first channel: maps and images with odd values, intensities and offsets
    /// to far past the image and not finite, tiled or not.
    #[test]
    fn dir_warps_keep_a_constant_alpha() {
        let mut rng = Rng(0x0123_4567_89ab_cdef);
        let intensities = [0.0f32, 0.3, 4.0, 40.0, 1e30, f32::NAN, f32::INFINITY, -7.0];
        // moved alone, and not (a position not finite)
        let mut ways = [0usize; 2];
        for round in 0..800 {
            let (w, h) = (1 + rng.below(40) as usize, 1 + rng.below(33) as usize);
            let intensity = if round % 2 == 0 { intensities[round / 2 % intensities.len()] } else { rng.unit() * 30.0 - 5.0 };
            let nums = [
                ("intensity", intensity),
                ("angle", rng.unit()),
                ("map_offset", rng.unit() - 0.5),
                ("aspect_x", 0.25 + rng.unit() * 2.0),
                ("aspect_y", 0.25 + rng.unit() * 2.0),
                ("tile_x", rng.below(2) as f32),
                ("tile_y", rng.below(2) as f32),
            ];
            let n = Node { kind: "dir_warp".into(), nums: nums.iter().map(|&(k, v)| (k.to_string(), v)).collect(), ..Default::default() };
            let t: Image<f32> = image(w, h, &mut rng, round % 3 == 0);
            let m: Image<f32> = image(1 + rng.below(40) as usize, 1 + rng.below(33) as usize, &mut rng, round % 5 == 0);
            let map = crate::tex::GreyIn::F(&m, 1.0);
            let a = if rng.below(2) == 0 { 1.0 } else { 0.0 };
            let pairs = dir_warp(&n, &Image { w, h, px: t.px.iter().map(|&v| [v, a]).collect() }, &map);
            match dir_warp_grey(&n, &t, &map, None) {
                Some(crate::tex::GreyOut::F(v, _)) => {
                    assert!(pairs.px.iter().all(|p| p[1].to_bits() == a.to_bits()), "alpha {a} {w}x{h} {nums:?}");
                    let first = Image { w, h, px: pairs.px.iter().map(|p| p[0]).collect() };
                    assert_eq!(bits(&v), bits(&first), "{w}x{h} {nums:?}");
                    ways[0] += 1;
                }
                Some(crate::tex::GreyOut::Q(_)) => panic!("held in steps it wasn't given"),
                None => ways[1] += 1,
            }
        }
        assert!(ways[0] > 400 && ways[1] > 50, "{ways:?}");
        // a position not finite along one axis only (its aspect not finite) is one too
        for (ax, ay) in [(f32::NAN, 1.0f32), (1.0, f32::NAN), (f32::INFINITY, 0.5), (0.5, f32::INFINITY)] {
            let nums = [("intensity", 2.0f32), ("angle", 0.1), ("aspect_x", ax), ("aspect_y", ay)];
            let n = Node { kind: "dir_warp".into(), nums: nums.iter().map(|&(k, v)| (k.to_string(), v)).collect(), ..Default::default() };
            let (t, m): (Image<f32>, Image<f32>) = (image(16, 8, &mut rng, false), image(16, 8, &mut rng, false));
            assert!(dir_warp_grey(&n, &t, &crate::tex::GreyIn::F(&m, 1.0), None).is_none(), "{ax} {ay}");
        }
    }

    /// A line blur repeats along both axes unless the node says otherwise.
    #[test]
    fn a_line_blur_repeats_by_default() {
        let mut rng = Rng(0x1234_5678_9abc_def1);
        let t: Image<f32> = image(16, 12, &mut rng, false);
        let blur = |tiles: &[(&str, f32)]| {
            let mut nums: BTreeMap<String, f32> = [("angle".to_string(), 0.1f32), ("intensity".to_string(), 30.0)].into_iter().collect();
            nums.extend(tiles.iter().map(|&(k, v)| (k.to_string(), v)));
            bits(&line_blur_node(1, &Node { kind: "line_blur".into(), nums, ..Default::default() }, &t).unwrap())
        };
        let by_default = blur(&[]);
        assert_eq!(by_default, blur(&[("tile_x", 1.0), ("tile_y", 1.0)]));
        assert_ne!(by_default, blur(&[("tile_x", 0.0)]));
        assert_ne!(by_default, blur(&[("tile_y", 0.0)]));
    }
}
