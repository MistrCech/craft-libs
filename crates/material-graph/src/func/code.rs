// SPDX-License-Identifier: MIT OR Apache-2.0
//! The form a function graph runs in: a flat table of instructions, one register per node, plus what is known about each
//! node without running it. A node's *class* says what its value can depend on:
//!
//! * `Const`: nothing (literals and what is computed from them only). Computed once for a [`super::vm::Frame`].
//! * `Env`: the caller's environment (size, seed, inputs, images, but not the position). Once per binding.
//! * `Run`: the position. Once per run.
//! * variables (`f_get`), or an `f_set`, `f_random` or `f_loop` (`impure`): once per run and again in each pass of a loop.
//!
//! The first three cannot be told apart from running them every time, except by the time it takes.

use super::{Op, Prog, Value, coerce, loop_passes, type_pin};
use crate::graph::Pin;
use std::collections::HashMap;

/// "No such operand / table entry".
pub const NONE: u32 = u32::MAX;

/// Indices into `Frame::floors`: a register is valid when its stamp is at or above the floor its instruction names.
pub const FLOOR_CONST: u32 = 0;
pub const FLOOR_ENV: u32 = 1;
pub const FLOOR_RUN: u32 = 2;
pub const FLOOR_PASS: u32 = 3;
pub const FLOORS: usize = 4;

/// The compiled value and size sites restart from the given seed for each indexed draw.
/// They neither read the pixel position nor change the caller's generator state.
pub(super) fn indexed_lcg_draw(site: i32) -> bool {
    matches!(site, 2 | 5)
}

pub struct Inst {
    pub op: Op,
    pub impure: bool,
    /// operands in slot order, already past any `f_pin`
    pub ins: [u32; 4],
    /// variable of an `f_set` / `f_get`, or index into the table of its kind
    pub x: u32,
    /// the type an `f_get` declares ([`Code::get_pins`])
    pub y: u32,
}

/// An `f_input` / `f_graph_input`.
pub struct InputInfo {
    pub pin: Pin,
    pub default: Value,
    /// for `f_input`, where its value is bound in `Frame::args`
    pub arg: u32,
}

/// The image slot and sampling mode of an image read.
pub struct SampleInfo {
    pub slot: String,
    pub filter: Option<u32>,
}

pub struct Code {
    pub insts: Vec<Inst>,
    /// Initial validity class of each register.
    pub floor: Vec<u32>,
    pub out: u32,
    pub literals: Vec<(u32, Value)>,
    pub vec_defaults: Vec<[f64; 4]>,
    /// reads of a swizzle: `None` when the mask is not plain (the slow path then reports the problem)
    pub swizzles: Vec<Option<([u8; 4], u8)>>,
    pub seeds: Vec<u32>,
    pub samples: Vec<SampleInfo>,
    pub inputs: Vec<InputInfo>,
    pub passes: Vec<usize>,
    /// the site and draw number `k` of a random number drawn as compiled graphs draw it (see `lcg_rand`); `None` for the plain sequence
    pub lcg_draws: Vec<Option<(i32, u32)>>,
    pub get_pins: Vec<Option<Pin>>,
    pub var_names: Vec<String>,
    pub arg_names: Vec<String>,
    /// where each of `Prog::inputs` is bound
    pub input_args: Vec<u32>,
    /// what a run computes at each pixel, when [`super::flat`] can run it straight
    pub flat: Option<FlatShape>,
}

/// The part of a function that changes from pixel to pixel, for a function that can run it straight: no variables, loops,
/// random numbers or calls (but in the first part of a sequence that is the same at every pixel), branches only in a
/// function without any of those, and operations [`super::flat`] does. `order` holds those nodes in order (operands
/// first), `uniforms` the nodes they read that hold for a whole binding.
pub struct FlatShape {
    pub order: Vec<u32>,
    pub uniforms: Vec<u32>,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Class {
    Const,
    Env,
    Run,
    Vars,
    Impure,
}

/// What an operation itself depends on, before its operands.
fn own_class(op: Op) -> Class {
    match op {
        Op::Float
        | Op::Int
        | Op::Bool
        | Op::Str
        | Op::Out
        | Op::Pin
        | Op::Vec(..)
        | Op::Swizzle
        | Op::Un(_)
        | Op::Bin(_)
        | Op::Clamp
        | Op::Lerp
        | Op::Smooth
        | Op::If
        | Op::Seq => Class::Const,
        Op::ToFloat | Op::ToInt | Op::ToBool | Op::ToStr | Op::Concat => Class::Const,
        Op::Stat(_)
        | Op::Size
        | Op::OwnSize
        | Op::CellSize
        | Op::CellDepth
        | Op::Index
        | Op::Count
        | Op::Seed
        | Op::Input
        | Op::GraphInput
        | Op::SampleGray
        | Op::SampleColor => Class::Env,
        Op::Pos | Op::Call => Class::Run,
        Op::Get => Class::Vars,
        Op::Set | Op::Loop | Op::Random => Class::Impure,
    }
}

pub fn build(p: &Prog) -> Code {
    let n = p.nodes.len();
    // an `f_pin` / `f_out` is its source: both finish together, so both are valid together
    let mut alias: Vec<u32> = (0..n as u32).collect();
    for (i, node) in p.nodes.iter().enumerate() {
        // (a node's inputs come before it)
        if matches!(node.op, Op::Out | Op::Pin)
            && let Some(j) = node.ins[0]
            && let Some(a) = alias.get(j).copied()
            && let Some(d) = alias.get_mut(i)
        {
            *d = a;
        }
    }
    let mut c = Code {
        insts: Vec::with_capacity(n),
        floor: vec![FLOOR_CONST; n],
        out: alias.get(p.out).copied().unwrap_or(NONE),
        literals: Vec::new(),
        vec_defaults: Vec::new(),
        swizzles: Vec::new(),
        seeds: Vec::new(),
        samples: Vec::new(),
        inputs: Vec::new(),
        passes: Vec::new(),
        lcg_draws: Vec::new(),
        get_pins: Vec::new(),
        var_names: Vec::new(),
        arg_names: Vec::new(),
        input_args: Vec::new(),
        flat: None,
    };
    let mut var_ids: HashMap<&str, u32> = HashMap::new();
    let mut arg_ids: HashMap<&str, u32> = HashMap::new();
    let mut class = vec![Class::Const; n];
    for (name, _, _) in &p.inputs {
        let next = arg_ids.len() as u32;
        let a = *arg_ids.entry(name.as_str()).or_insert(next);
        if a == next {
            c.arg_names.push(name.clone());
        }
        c.input_args.push(a);
    }
    for (i, node) in p.nodes.iter().enumerate() {
        let num = |k: &str| node.num.get(k).copied().unwrap_or(0.0);
        let mut inst = Inst { op: node.op, impure: false, ins: [NONE; 4], x: NONE, y: NONE };
        for (d, j) in inst.ins.iter_mut().zip(node.ins) {
            if let Some(j) = j {
                *d = alias.get(j).copied().unwrap_or(NONE);
            }
        }
        let var_of = |name: &str, c: &mut Code| -> u32 {
            if let Some(v) = var_ids.get(name) {
                return *v;
            }
            let v = c.var_names.len() as u32;
            c.var_names.push(name.to_string());
            v
        };
        let mut own = own_class(node.op);
        match node.op {
            Op::Float => c.literals.push((i as u32, Value::float(num("v")))),
            Op::Int => c.literals.push((i as u32, Value::int(num("v").trunc() as i64))),
            Op::Bool => c.literals.push((i as u32, Value::Bool(num("v") != 0.0))),
            Op::Str => c.literals.push((i as u32, Value::text(&node.text))),
            Op::Vec(..) => {
                inst.x = c.vec_defaults.len() as u32;
                c.vec_defaults.push([num("x"), num("y"), num("z"), num("w")]);
            }
            Op::Swizzle => {
                inst.x = c.swizzles.len() as u32;
                c.swizzles.push(plain_mask(&node.text));
            }
            Op::Random => {
                inst.x = c.seeds.len() as u32;
                c.seeds.push(num("seed") as u32);
                c.lcg_draws.push(node.num.contains_key("lcg").then(|| (num("lcg") as i32, num("k") as u32)));
            }
            Op::SampleGray | Op::SampleColor => {
                inst.x = c.samples.len() as u32;
                let slot = if node.name.is_empty() { "in".to_string() } else { node.name.clone() };
                c.samples.push(SampleInfo { slot, filter: node.num.get("filter").map(|f| *f as u32) });
            }
            Op::Input | Op::GraphInput => {
                let pin = type_pin(num("type").round() as i32);
                let default = match pin {
                    Pin::Bool => Value::Bool(num("v") != 0.0),
                    Pin::Text => Value::text(&node.text),
                    q if q.lanes() == 1 => coerce(&Value::float(num("v")), q),
                    q => coerce(&Value::vec(q.lanes() as u8, [num("x"), num("y"), num("z"), num("w")]), q),
                };
                let mut arg = NONE;
                if node.op == Op::Input {
                    let next = arg_ids.len() as u32;
                    arg = *arg_ids.entry(node.name.as_str()).or_insert(next);
                    if arg == next {
                        c.arg_names.push(node.name.clone());
                    }
                }
                inst.x = c.inputs.len() as u32;
                c.inputs.push(InputInfo { pin, default, arg });
            }
            Op::Loop => {
                inst.x = c.passes.len() as u32;
                c.passes.push(loop_passes(&node.num));
            }
            Op::Set | Op::Get => {
                let v = var_of(&node.name, &mut c);
                var_ids.insert(node.name.as_str(), v);
                inst.x = v;
                if node.op == Op::Get {
                    inst.y = c.get_pins.len() as u32;
                    // a declared type shapes what is read; the value's own shape otherwise
                    c.get_pins.push(if node.num.contains_key("type") { Some(type_pin(num("type").round() as i32)) } else { None });
                }
            }
            _ => {}
        }
        // a call starts with variables and random numbers of its own, so nothing in it is visible here but the result, which
        // depends at most on the position
        for j in inst.ins.iter().copied().filter(|j| *j != NONE) {
            own = own.max(class.get(j as usize).copied().unwrap_or(Class::Const));
        }
        if let Some(d) = class.get_mut(i) {
            *d = own;
        }
        inst.impure = own == Class::Impure;
        if let Some(d) = c.floor.get_mut(i) {
            *d = floor_of(own);
        }
        c.insts.push(inst);
    }
    c.flat = flat_shape(&c);
    c
}

/// The floor of a value of class `class`.
fn floor_of(class: Class) -> u32 {
    match class {
        Class::Const => FLOOR_CONST,
        Class::Env => FLOOR_ENV,
        Class::Run => FLOOR_RUN,
        Class::Impure | Class::Vars => FLOOR_PASS,
    }
}

/// What [`FlatShape`] says of `c`, if it can run straight.
///
/// A sequence whose first part is the same at every pixel ([`same_everywhere`]) counts as its second part: what the first
/// part does (variables, random numbers) only operations that don't run straight could see, and the runs a frame makes
/// before it runs straight show that it succeeds, which it then does at every pixel.
fn flat_shape(c: &Code) -> Option<FlatShape> {
    let through: Vec<Option<u32>> = c
        .insts
        .iter()
        .map(|inst| {
            let [a, b, ..] = inst.ins;
            (inst.op == Op::Seq && b != NONE && same_everywhere(c, a)).then_some(b)
        })
        .collect();
    // the floors with each such sequence its second part's (operands come first; one that doesn't is taken as it is, and
    // the walk below turns it down)
    let at = |floor: &[u32], j: u32| floor.get(j as usize).or_else(|| c.floor.get(j as usize)).copied();
    let mut floor: Vec<u32> = Vec::with_capacity(c.insts.len());
    for (inst, part) in c.insts.iter().zip(&through) {
        let f = match part {
            Some(b) => at(&floor, *b)?,
            None => inst.ins.iter().filter(|j| **j != NONE).try_fold(floor_of(own_class(inst.op)), |f, j| Some(f.max(at(&floor, *j)?)))?,
        };
        floor.push(f);
    }
    if *floor.get(c.out as usize)? != FLOOR_RUN {
        return None;
    }
    // a branch runs both ways straight, so working out the way not taken must change nothing and read nothing that changes
    let pure = c.insts.iter().all(|inst| own_class(inst.op) <= Class::Run);
    let mut seen = vec![false; c.insts.len()];
    let (mut order, mut uniforms, mut todo) = (Vec::new(), Vec::new(), vec![c.out]);
    while let Some(i) = todo.pop() {
        let mark = seen.get_mut(i as usize)?;
        if *mark {
            continue;
        }
        *mark = true;
        match *floor.get(i as usize)? {
            FLOOR_CONST | FLOOR_ENV => {
                uniforms.push(i);
                continue;
            }
            FLOOR_RUN => {}
            _ => return None,
        }
        let inst = c.insts.get(i as usize)?;
        let ins = match *through.get(i as usize)? {
            Some(b) => [b, NONE, NONE, NONE],
            None if flat_op(c, inst) && (pure || inst.op != Op::If) => inst.ins,
            None => return None,
        };
        order.push(i);
        for j in ins.into_iter().filter(|j| *j != NONE) {
            // straight means operands first
            if j >= i {
                return None;
            }
            todo.push(j);
        }
    }
    order.sort_unstable();
    uniforms.sort_unstable();
    Some(FlatShape { order, uniforms })
}

/// Whether node `a` and everything it reads give the same at every pixel of a binding: no position among them, nor a call
/// (whose result may depend on it). Variables and random numbers start alike in every run.
fn same_everywhere(c: &Code, a: u32) -> bool {
    let mut seen = vec![false; c.insts.len()];
    let mut todo = vec![a];
    while let Some(i) = todo.pop() {
        let (Some(mark), Some(inst)) = (seen.get_mut(i as usize), c.insts.get(i as usize)) else { return false };
        if *mark {
            continue;
        }
        *mark = true;
        if matches!(inst.op, Op::Pos | Op::Call) {
            return false;
        }
        todo.extend(inst.ins.into_iter().filter(|j| *j != NONE));
    }
    true
}

/// Whether [`super::flat`] does what `inst` does at each pixel.
fn flat_op(c: &Code, inst: &Inst) -> bool {
    use super::{B, U};
    match inst.op {
        Op::Bin(b) => {
            matches!(
                b,
                B::Add
                    | B::Sub
                    | B::Mul
                    | B::Div
                    | B::DivLarge
                    | B::Mod
                    | B::Pow
                    | B::Min
                    | B::Max
                    | B::Atan2
                    | B::Atan2Approx
                    | B::Step
                    | B::Lt
                    | B::Le
                    | B::Gt
                    | B::Ge
            )
        }
        Op::Un(u) => !matches!(u, U::Not | U::Length | U::Normalize),
        Op::Swizzle => c.swizzles.get(inst.x as usize).is_some_and(Option::is_some),
        Op::Vec(_, int) => !int,
        Op::Clamp | Op::Lerp | Op::Smooth | Op::SampleGray | Op::SampleColor | Op::Pos | Op::If => true,
        _ => false,
    }
}

fn plain_mask(mask: &str) -> Option<([u8; 4], u8)> {
    let (mut idx, mut len) = ([0u8; 4], 0usize);
    for ch in mask.chars() {
        if len == 4 {
            return None;
        }
        let slot = idx.get_mut(len)?;
        *slot = match ch {
            'x' | 'r' => 0,
            'y' | 'g' => 1,
            'z' | 'b' => 2,
            'w' | 'a' => 3,
            _ => return None,
        };
        len += 1;
    }
    (len > 0).then_some((idx, len as u8))
}
