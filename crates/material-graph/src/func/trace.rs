// SPDX-License-Identifier: MIT OR Apache-2.0
//! Works out, for one binding, the straight list of operations ([`super::flat`]) that gives what a function gives at every
//! pixel. The function is walked once in the order the interpreter ([`super::vm`]) runs its nodes, with the slots that
//! will hold each value in place of the values:
//!
//! * a variable is only the value last set to it, and the generator's state one more value: neither costs an operation;
//! * what is the same at every pixel is computed here, so a branch by it is only the way taken;
//! * a branch by the pixel is walked both ways, each from the state before it, and every value, variable and state the
//!   ways leave differently is chosen by the condition. A node that ran in one way only is remembered with that condition:
//!   when it is asked for later, it is worked out for the other pixels and chosen in the same manner.
//!
//! Whatever has no operation here (loops, calls, strings, values whose shape changes from pixel to pixel) leaves the binding
//! to the interpreter.

use super::code::{Code, FLOOR_ENV, FLOOR_RUN, NONE, indexed_lcg_draw};
use super::flat::{FOp, Flat, K, Kind, fold};
use super::vm::Frame;
use super::{B, FnEnv, Op, Prog, U, Value};
use crate::graph::Pin;
use crate::lcg_rand as sr;
use std::collections::HashMap;

/// The slots of 0 and 1, which are also those of false and true.
const F: u32 = 0;
const T: u32 = 1;

/// A value: what it is, how many lanes it has and the slot of each. `None` as its kind: nothing an operation can read.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Val {
    kind: Option<Kind>,
    n: u8,
    l: [u32; 4],
}

const NOTHING: Val = Val { kind: None, n: 0, l: [F; 4] };

/// What the walk knows of a node or a variable: the pixels it has a value at (a truth slot), and that value.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Cell {
    at: u32,
    v: Val,
}

const EMPTY: Cell = Cell { at: F, v: NOTHING };

/// Steps of the walk still to do, the next one last.
enum Todo {
    /// make sure the node has its value
    Visit(u32),
    /// the node's operands have theirs
    Make(u32),
    /// the branch's condition has its value
    Fork(u32),
    /// the way taken (the second node) has its value
    Pick(u32, u32),
    /// the first way has been walked
    Else { i: u32, c: u32, mark: usize },
    /// both ways have been walked: `then` is what the first left, `a` its value, and node `b` holds the second's
    Join { i: u32, c: u32, mark: usize, then: Vec<(u32, Cell)>, a: Val, b: u32 },
}

struct Trace<'a, 'e> {
    p: &'a Prog,
    c: &'a Code,
    env: &'a FnEnv<'e>,
    fr: &'a mut Frame,
    /// for each slot its value, when it is the same at every pixel
    known: Vec<Option<f64>>,
    /// for each slot whether single precision holds its value
    short: Vec<bool>,
    consts: HashMap<u64, u32>,
    ops: Vec<FOp>,
    /// operations made so far, to make each only once
    made: HashMap<(K, [u32; 3]), u32>,
    /// the nodes, then the variables, then the generator's state, then the count of plain random numbers
    cells: Vec<Cell>,
    /// the cells changed, with what they were
    trail: Vec<(u32, Cell)>,
    /// the conditions of the ways being walked
    assumed: HashMap<u32, bool>,
    /// cells brought together so far
    joined: usize,
}

/// The straight run of `p` for the binding `fr` last ran, if it has one.
pub(super) fn build(p: &Prog, c: &Code, env: &FnEnv, fr: &mut Frame) -> Option<Flat> {
    let mut t = Trace {
        p,
        c,
        env,
        fr,
        known: Vec::new(),
        short: Vec::new(),
        consts: HashMap::new(),
        ops: Vec::new(),
        made: HashMap::new(),
        cells: vec![EMPTY; c.insts.len()],
        trail: Vec::new(),
        assumed: HashMap::new(),
        joined: 0,
    };
    let (zero, one) = (t.constant(0.0), t.constant(1.0));
    debug_assert_eq!((zero, one), (F, T));
    let unset = Cell { at: T, v: Val { kind: Some(Kind::Float), n: 1, l: [F; 4] } };
    t.cells.extend(c.var_names.iter().map(|_| unset));
    t.cells.push(EMPTY);
    t.cells.push(Cell { at: T, v: Val { kind: Some(Kind::Int), ..unset.v } });
    let out = t.walk()?;
    Flat::new(t.ops, &t.known, out.kind?, out.n, out.l, p.single)
}

/// How many lanes two values have together, as `lanes_of` has it.
fn lanes2(a: u8, b: u8) -> Option<u8> {
    match (a, b) {
        _ if a == b => Some(a),
        (1, n) | (n, 1) => Some(n),
        _ => None,
    }
}

impl Val {
    /// Lane `k`, a single number serving every lane.
    fn lane(&self, k: usize) -> u32 {
        self.l.get(if self.n == 1 { 0 } else { k }).copied().unwrap_or(F)
    }

    /// The value read as a number (a truth value is an integer).
    fn num(self) -> Option<Val> {
        let kind = if self.kind? == Kind::Truth { Kind::Int } else { self.kind? };
        Some(Val { kind: Some(kind), ..self })
    }

    fn is(&self, kind: Kind) -> bool {
        self.kind == Some(kind)
    }

    fn truth(self) -> Option<u32> {
        self.is(Kind::Truth).then(|| self.lane(0))
    }
}

impl Trace<'_, '_> {
    fn constant(&mut self, x: f64) -> u32 {
        let next = self.known.len() as u32;
        let slot = *self.consts.entry(x.to_bits()).or_insert(next);
        if slot == next {
            self.known.push(Some(x));
            self.short.push(f64::from(x as f32).to_bits() == x.to_bits());
        }
        slot
    }

    fn known(&self, slot: u32) -> Option<f64> {
        self.known.get(slot as usize).copied().flatten()
    }

    fn short(&self, slot: u32) -> bool {
        self.short.get(slot as usize).copied().unwrap_or(false)
    }

    fn slot(&mut self, short: bool) -> u32 {
        self.known.push(None);
        self.short.push(short);
        self.known.len() as u32 - 1
    }

    /// The slot of operation `k` of the slots `a`: a new one, the one it already has, or a constant.
    fn op(&mut self, k: K, a: [u32; 3]) -> u32 {
        if !k.by_pixel()
            && let [Some(x), Some(y), Some(z)] = a.map(|s| self.known(s))
        {
            return self.constant(fold(k, [x, y, z], self.p.single));
        }
        if let Some(&slot) = self.made.get(&(k, a)) {
            return slot;
        }
        let short = match k {
            K::Select => self.short(a[1]) && self.short(a[2]),
            _ => k.short(self.p.single),
        };
        let d = self.slot(short);
        self.made.insert((k, a), d);
        self.ops.push(FOp::One { k, d, a });
        d
    }

    fn op1(&mut self, k: K, a: u32) -> u32 {
        self.op(k, [a, F, F])
    }

    fn op2(&mut self, k: K, a: u32, b: u32) -> u32 {
        self.op(k, [a, b, F])
    }

    /// `a` at the pixels where the truth slot `c` holds, `b` at the others.
    fn select(&mut self, c: u32, a: u32, b: u32) -> u32 {
        match self.known(c) {
            _ if a == b => a,
            Some(x) => {
                if x != 0.0 {
                    a
                } else {
                    b
                }
            }
            None if (a, b) == (T, F) => c,
            None => self.op(K::Select, [c, a, b]),
        }
    }

    fn choose(&mut self, c: u32, a: Val, b: Val) -> Val {
        if a == b {
            return a;
        }
        match self.known(c) {
            Some(x) if x != 0.0 => return a,
            Some(_) => return b,
            None => {}
        }
        if a.kind.is_none() || a.kind != b.kind || a.n != b.n {
            return NOTHING;
        }
        let mut v = a;
        for (k, l) in v.l.iter_mut().enumerate().take(a.n.into()) {
            *l = self.select(c, a.lane(k), b.lane(k));
        }
        v
    }

    fn choose_cell(&mut self, c: u32, a: Cell, b: Cell) -> Cell {
        let v = match (a.at, b.at) {
            (F, _) => b.v,
            (_, F) => a.v,
            _ => self.choose(c, a.v, b.v),
        };
        Cell { at: self.select(c, a.at, b.at), v }
    }

    /// Whether node `i` depends on nothing but the position: it has one value a pixel, however it is reached.
    fn pure(&self, i: u32) -> bool {
        self.c.floor.get(i as usize).is_some_and(|f| *f <= FLOOR_RUN)
    }

    /// A truth slot's value, when it is the same at every pixel of the way being walked.
    fn holds(&self, slot: u32) -> Option<bool> {
        self.known(slot).map(|x| x != 0.0).or_else(|| self.assumed.get(&slot).copied())
    }

    fn cell(&self, i: u32) -> Cell {
        self.cells.get(i as usize).copied().unwrap_or(EMPTY)
    }

    fn set_cell(&mut self, i: u32, to: Cell) {
        if let Some(c) = self.cells.get_mut(i as usize) {
            self.trail.push((i, std::mem::replace(c, to)));
        }
    }

    /// The value of node `i`, which has one at every pixel of the way being walked.
    fn val(&self, i: u32) -> Option<Val> {
        let c = self.cell(i);
        (self.holds(c.at) == Some(true)).then_some(c.v)
    }

    fn num(&self, i: u32) -> Option<Val> {
        self.val(i)?.num()
    }

    /// The cells changed since `mark` and what they are now, put back to what they were.
    fn unwind(&mut self, mark: usize) -> Vec<(u32, Cell)> {
        let mut changed: Vec<u32> = self.trail.iter().skip(mark).map(|(i, _)| *i).collect();
        changed.sort_unstable();
        changed.dedup();
        let now = changed.into_iter().map(|i| (i, self.cell(i))).collect();
        while self.trail.len() > mark
            && let Some((i, was)) = self.trail.pop()
        {
            if let Some(c) = self.cells.get_mut(i as usize) {
                *c = was;
            }
        }
        now
    }

    fn walk(&mut self) -> Option<Val> {
        let most = 16 * self.c.insts.len() + 4096;
        let mut todo = vec![Todo::Visit(self.c.out)];
        while let Some(step) = todo.pop() {
            if self.ops.len() > most || self.joined > 4 * most {
                return None;
            }
            match step {
                Todo::Visit(i) => self.visit(i, &mut todo)?,
                Todo::Make(i) => {
                    let v = self.make(i)?;
                    self.finish(i, v);
                }
                Todo::Fork(i) => self.fork(i, &mut todo)?,
                Todo::Pick(i, from) => {
                    let v = self.val(from)?;
                    self.finish(i, v);
                }
                Todo::Else { i, c, mark } => {
                    let [_, a, b, _] = self.c.insts.get(i as usize)?.ins;
                    let a = self.val(a)?;
                    let then = self.unwind(mark);
                    if !self.pure(i) {
                        self.assumed.insert(c, false);
                    }
                    todo.push(Todo::Join { i, c, mark, then, a, b });
                    todo.push(Todo::Visit(b));
                }
                Todo::Join { i, c, mark, then, a, b } => {
                    let b = self.val(b)?;
                    let other = self.unwind(mark);
                    if !self.pure(i) {
                        self.assumed.remove(&c);
                    }
                    self.join(c, &then, &other);
                    let v = self.choose(c, a, b);
                    self.finish(i, v);
                }
            }
        }
        self.val(self.c.out)
    }

    /// The cells two ways left (`then` where `c` holds, `other` elsewhere) brought together.
    fn join(&mut self, c: u32, then: &[(u32, Cell)], other: &[(u32, Cell)]) {
        let find = |of: &[(u32, Cell)], i: u32| of.binary_search_by_key(&i, |x| x.0).ok().and_then(|at| of.get(at)).map(|x| x.1);
        self.joined += then.len() + other.len();
        for &(i, a) in then {
            let b = find(other, i).unwrap_or_else(|| self.cell(i));
            let to = self.choose_cell(c, a, b);
            self.set_cell(i, to);
        }
        for &(i, b) in other {
            if find(then, i).is_none() {
                let to = self.choose_cell(c, self.cell(i), b);
                self.set_cell(i, to);
            }
        }
    }

    fn visit(&mut self, i: u32, todo: &mut Vec<Todo>) -> Option<()> {
        let floor = *self.c.floor.get(i as usize)?;
        let cell = self.cell(i);
        if floor <= FLOOR_ENV {
            if cell.at == F {
                let value = self.p.uniform_value(self.env, self.fr, i as usize)?;
                let v = self.constants(&value);
                *self.cells.get_mut(i as usize)? = Cell { at: T, v };
            }
            return Some(());
        }
        match self.holds(cell.at) {
            Some(true) => return Some(()),
            Some(false) => {}
            // it ran at some of the pixels: the others are a way of their own
            None => {
                self.assumed.insert(cell.at, false);
                todo.push(Todo::Join { i, c: cell.at, mark: self.trail.len(), then: Vec::new(), a: cell.v, b: i });
            }
        }
        let inst = self.c.insts.get(i as usize)?;
        let [a, b, d, _] = inst.ins;
        let (after, reads) = match inst.op {
            Op::If => (Todo::Fork(i), [a, NONE, NONE, NONE]),
            // a number drawn as compiled graphs draw it has no lower end
            Op::Random if self.c.lcg_draws.get(inst.x as usize).copied().flatten().is_some() => (Todo::Make(i), [b, d, NONE, NONE]),
            Op::Random => (Todo::Make(i), [a, b, NONE, NONE]),
            Op::Loop | Op::Call | Op::ToStr | Op::Concat => return None,
            _ => (Todo::Make(i), inst.ins),
        };
        todo.push(after);
        todo.extend(reads.into_iter().rev().filter(|j| *j != NONE).map(Todo::Visit));
        Some(())
    }

    fn fork(&mut self, i: u32, todo: &mut Vec<Todo>) -> Option<()> {
        let [c, a, b, _] = self.c.insts.get(i as usize)?.ins;
        let c = self.val(c)?.truth()?;
        // (a node that depends on the position only keeps its value beyond the way being walked)
        let pure = self.pure(i);
        let holds = if pure { self.known(c).map(|x| x != 0.0) } else { self.holds(c) };
        let first = match holds {
            Some(holds) => {
                let way = if holds { a } else { b };
                todo.push(Todo::Pick(i, way));
                way
            }
            None => {
                if !pure {
                    self.assumed.insert(c, true);
                }
                todo.push(Todo::Else { i, c, mark: self.trail.len() });
                a
            }
        };
        todo.push(Todo::Visit(first));
        Some(())
    }

    /// Node `i` gets its value at every pixel of the way being walked.
    fn finish(&mut self, i: u32, v: Val) {
        let to = Cell { at: T, v: self.settled(v) };
        if !self.pure(i) {
            self.set_cell(i, to);
        } else if let Some(c) = self.cells.get_mut(i as usize) {
            *c = to;
        }
    }

    /// A node's value as its register holds it (`to_single`).
    fn settled(&mut self, mut v: Val) -> Val {
        if self.p.single && v.is(Kind::Float) {
            for l in v.l.iter_mut().take(v.n.into()) {
                *l = self.rounded(*l);
            }
        }
        v
    }

    /// Slot `s` in single precision.
    fn rounded(&mut self, s: u32) -> u32 {
        if self.short(s) { s } else { self.op1(K::Round, s) }
    }

    fn constants(&mut self, v: &Value) -> Val {
        match v {
            Value::Str(_) => NOTHING,
            Value::Bool(t) => Val { kind: Some(Kind::Truth), n: 1, l: [if *t { T } else { F }; 4] },
            Value::Num(n) => {
                let mut l = [F; 4];
                for (l, x) in l.iter_mut().zip(n.v).take(n.lanes.into()) {
                    *l = self.constant(x);
                }
                Val { kind: Some(if n.int { Kind::Int } else { Kind::Float }), n: n.lanes, l }
            }
        }
    }

    /// `n` lanes of kind `kind`, each what `f` makes of its number.
    fn lanes(&mut self, kind: Kind, n: u8, mut f: impl FnMut(&mut Self, usize) -> u32) -> Val {
        let mut l = [F; 4];
        for (k, l) in l.iter_mut().enumerate().take(n.into()) {
            *l = f(self, k);
        }
        Val { kind: Some(kind), n, l }
    }

    /// The value of node `i` from its operands', as the interpreter's `body_inner` computes it.
    fn make(&mut self, i: u32) -> Option<Val> {
        let inst = self.c.insts.get(i as usize)?;
        let [a, b, d, _] = inst.ins;
        Some(match inst.op {
            Op::Seq => self.val(b)?,
            Op::Un(op) => self.unary(op, self.val(a)?)?,
            Op::Bin(op) => self.binary(op, self.val(a)?, self.val(b)?)?,
            Op::Swizzle => {
                let (idx, n) = self.c.swizzles.get(inst.x as usize).copied().flatten()?;
                let x = self.num(a)?;
                if idx.iter().take(n.into()).any(|k| *k >= x.n) {
                    return None;
                }
                self.lanes(x.kind?, n, |_, k| x.lane(idx.get(k).copied().unwrap_or(0).into()))
            }
            Op::Vec(n, int) => self.vector(inst.ins, n, int, self.c.vec_defaults.get(inst.x as usize).copied().unwrap_or([0.0; 4]))?,
            Op::Lerp | Op::Fma | Op::Clamp | Op::Smooth => {
                let (x, y, z) = (self.num(a)?, self.num(b)?, self.num(d)?);
                let (k, n) = match inst.op {
                    Op::Clamp => (K::Clamp, lanes2(x.n, lanes2(y.n, z.n)?)?),
                    Op::Lerp => (K::Lerp, lanes2(lanes2(x.n, y.n)?, z.n)?),
                    Op::Fma => (K::Fma, lanes2(lanes2(x.n, y.n)?, z.n)?),
                    _ => (K::Smooth, lanes2(lanes2(x.n, y.n)?, z.n)?),
                };
                let int = inst.op == Op::Clamp && [x, y, z].iter().all(|v| v.is(Kind::Int));
                let (k, kind) = if int { (K::ClampInt, Kind::Int) } else { (k, Kind::Float) };
                self.lanes(kind, n, |t, l| t.op(k, [x.lane(l), y.lane(l), z.lane(l)]))
            }
            Op::ToFloat => Val { kind: Some(Kind::Float), ..self.num(a)? },
            Op::ToInt => self.truncated(self.num(a)?),
            Op::ToBool => match self.val(a)? {
                v if v.is(Kind::Truth) => v,
                v => {
                    let v = v.num()?;
                    let mut any = F;
                    for k in 0..v.n.into() {
                        let set = self.op2(K::Cmp(B::Ne), v.lane(k), F);
                        any = self.either(any, set);
                    }
                    Val { kind: Some(Kind::Truth), n: 1, l: [any; 4] }
                }
            },
            Op::Pos => Val { kind: Some(Kind::Float), n: 2, l: [self.op(K::PosX, [F; 3]), self.op(K::PosY, [F; 3]), F, F] },
            Op::SampleGray | Op::SampleColor => self.sample(inst.x, inst.op == Op::SampleGray, a)?,
            Op::Set => {
                let v = self.val(a)?;
                self.set_cell(self.var(inst.x), Cell { at: T, v });
                v
            }
            Op::Get => {
                let v = self.cell(self.var(inst.x)).v;
                match self.c.get_pins.get(inst.y as usize).copied().flatten() {
                    Some(pin) if (v.is(Kind::Int) || v.is(Kind::Float)) && !matches!(pin, Pin::Bool | Pin::Text) => self.shaped(v, pin),
                    _ => v,
                }
            }
            Op::Random => self.random(i)?,
            _ => return None,
        })
    }

    /// The cell of variable `x`.
    fn var(&self, x: u32) -> u32 {
        self.c.insts.len() as u32 + x
    }

    fn either(&mut self, a: u32, b: u32) -> u32 {
        match (a, b) {
            (F, x) | (x, F) => x,
            _ => self.op2(K::Or, a, b),
        }
    }

    fn truncated(&mut self, v: Val) -> Val {
        if v.is(Kind::Int) { v } else { self.lanes(Kind::Int, v.n, |t, k| t.op1(K::Trunc, v.lane(k))) }
    }

    /// `v` in the shape of `pin`, as `coerce` gives it.
    fn shaped(&mut self, v: Val, pin: Pin) -> Val {
        let n = pin.lanes().clamp(1, 4) as u8;
        let v = self.lanes(v.kind.unwrap_or(Kind::Float), n, |_, k| if v.n == 1 || k < v.n.into() { v.lane(k) } else { F });
        if matches!(pin, Pin::Int | Pin::Int2 | Pin::Int3 | Pin::Int4) { self.truncated(v) } else { Val { kind: Some(Kind::Float), ..v } }
    }

    /// A vector made of parts, as `build_vec_ref` fills it: a linked part fills as many lanes as it has, an unlinked one
    /// is a default.
    fn vector(&mut self, parts: [u32; 4], n: u8, int: bool, defaults: [f64; 4]) -> Option<Val> {
        let mut l = Vec::with_capacity(8);
        for part in parts {
            if l.len() >= n.into() {
                break;
            }
            if part == NONE {
                l.push(self.constant(defaults.get(l.len()).copied().unwrap_or(0.0)));
            } else {
                let v = self.num(part)?;
                l.extend((0..v.n.into()).map(|k| v.lane(k)));
            }
        }
        while l.len() < n.into() {
            l.push(self.constant(defaults.get(l.len()).copied().unwrap_or(0.0)));
        }
        let v = self.lanes(Kind::Float, n, |_, k| l.get(k).copied().unwrap_or(F));
        Some(if int { self.truncated(v) } else { v })
    }

    fn unary(&mut self, op: U, x: Val) -> Option<Val> {
        if op == U::Not {
            let slot = x.truth()?;
            return Some(self.lanes(Kind::Truth, 1, |t, _| t.op1(K::Not, slot)));
        }
        let x = x.num()?;
        let int = x.is(Kind::Int) && matches!(op, U::Neg | U::Abs | U::Sign | U::Floor | U::Ceil | U::Round);
        let (k, kind) = match op {
            U::Length | U::Normalize => return None,
            _ if int => (K::UnInt(op), Kind::Int),
            _ => (K::Un(op), Kind::Float),
        };
        Some(self.lanes(kind, x.n, |t, l| t.op1(k, x.lane(l))))
    }

    fn binary(&mut self, op: B, x: Val, y: Val) -> Option<Val> {
        let truth = |slot: u32| Val { kind: Some(Kind::Truth), n: 1, l: [slot; 4] };
        if matches!(op, B::And | B::Or | B::Xor) {
            let (a, b) = (x.truth()?, y.truth()?);
            let k = match op {
                B::And => K::And,
                B::Or => K::Or,
                _ => K::Cmp(B::Ne),
            };
            return Some(truth(self.op2(k, a, b)));
        }
        let (x, y) = (x.num()?, y.num()?);
        let n = lanes2(x.n, y.n)?;
        match op {
            B::Eq | B::Ne => {
                let mut differ = F;
                for k in 0..n.into() {
                    let ne = self.op2(K::Cmp(B::Ne), x.lane(k), y.lane(k));
                    differ = self.either(differ, ne);
                }
                return Some(truth(if op == B::Ne { differ } else { self.op1(K::Not, differ) }));
            }
            B::Lt | B::Le | B::Gt | B::Ge => return (n == 1).then(|| truth(self.op2(K::Cmp(op), x.lane(0), y.lane(0)))),
            B::Dot | B::Distance | B::Cross => return None,
            _ => {}
        }
        let whole = x.is(Kind::Int) && y.is(Kind::Int) && !matches!(op, B::Pow | B::Atan2 | B::Atan2Approx | B::Step);
        let (k, kind) = match op {
            _ if whole => (K::BinInt(op), Kind::Int),
            B::Add => (K::Add, Kind::Float),
            B::Sub => (K::Sub, Kind::Float),
            B::Mul => (K::Mul, Kind::Float),
            B::DivLarge => (K::DivLarge, Kind::Float),
            B::Min => (K::Min, Kind::Float),
            B::Max => (K::Max, Kind::Float),
            _ => (K::Bin(op), Kind::Float),
        };
        Some(self.lanes(kind, n, |t, l| t.op2(k, x.lane(l), y.lane(l))))
    }

    /// An image read, of the image the run binds as the interpreter finds it.
    fn sample(&mut self, x: u32, grey: bool, at: u32) -> Option<Val> {
        let at = self.val(at)?;
        if at.is(Kind::Truth) || at.n != 2 {
            return None;
        }
        let info = self.c.samples.get(x as usize)?;
        let image = self.fr.image_of(info, x, self.env).map_or(NONE, |i| i as u32);
        let n = if grey { 1 } else { 4 };
        let v = self.lanes(Kind::Float, n, |t, _| t.slot(true));
        let mut d = [NONE; 4];
        for (k, d) in d.iter_mut().enumerate().take(n.into()) {
            *d = v.lane(k);
        }
        self.ops.push(FOp::Sample { d, u: at.lane(0), v: at.lane(1), image, filter: info.filter, grey });
        Some(v)
    }

    /// An end of a random number's range: a number's first lane in single precision.
    fn end(&mut self, i: u32, unlinked: u32) -> Option<u32> {
        if i == NONE {
            return Some(unlinked);
        }
        let v = self.num(i)?;
        Some(self.rounded(v.lane(0)))
    }

    fn random(&mut self, i: u32) -> Option<Val> {
        let inst = self.c.insts.get(i as usize)?;
        let [a, b, s, _] = inst.ins;
        let one = |slot: u32| Some(Val { kind: Some(Kind::Float), n: 1, l: [slot; 4] });
        let state = self.var(self.c.var_names.len() as u32);
        let hi = self.end(b, T)?;
        let Some((site, k)) = self.c.lcg_draws.get(inst.x as usize).copied().flatten() else {
            let lo = self.end(a, F)?;
            let drawn = self.known(self.cell(state + 1).v.lane(0))?;
            let drawn = drawn as u32;
            let next = self.constant(f64::from(drawn.wrapping_add(1)));
            self.set_cell(state + 1, Cell { at: T, v: Val { kind: Some(Kind::Int), n: 1, l: [next; 4] } });
            let seed = self.env.seed.wrapping_add(self.c.seeds.get(inst.x as usize).copied().unwrap_or(0));
            let seed = seed.wrapping_add(drawn.wrapping_add(1).wrapping_mul(7919));
            let id = self.p.nodes.get(i as usize).map_or(0, |n| n.id);
            let r = self.op(K::Noise { x: (id as i32).wrapping_mul(131), y: self.env.index as i32, seed }, [F; 3]);
            return one(self.op(K::Lerp, [lo, hi, r]));
        };
        let seed = if s == NONE { F } else { self.val(s).and_then(|v| if v.is(Kind::Truth) { Some(F) } else { v.kind.map(|_| v.lane(0)) })? };
        let (start, (mul, add), steps) = match site {
            2 => (Some(K::StartAtZero), sr::FUNCTION, k),
            5 => (Some(K::Low24), sr::PARAMETER, k),
            1 => (Some(K::Start), sr::FUNCTION, 1),
            3 => (Some(K::Low24), sr::PARAMETER, 1),
            m => (None, sr::FX_SITES.get((m - 10).clamp(0, sr::FX_SITES.len() as i32 - 1) as usize).copied().unwrap_or(sr::FUNCTION), 1),
        };
        let begun = self.cell(state);
        let kept = !indexed_lcg_draw(site);
        let mut at = match start {
            _ if kept && self.holds(begun.at) == Some(true) => begun.v.lane(0),
            Some(k) => self.op1(k, seed),
            None => F,
        };
        if kept && self.holds(begun.at).is_none() {
            at = self.select(begun.at, begun.v.lane(0), at);
        }
        for _ in 0..steps {
            at = self.op1(K::Step(mul, add), at);
        }
        if kept {
            self.set_cell(state, Cell { at: T, v: Val { kind: Some(Kind::Int), n: 1, l: [at; 4] } });
        }
        let r = self.op1(K::Output, at);
        one(self.op2(K::Mul, hi, r))
    }
}
