// SPDX-License-Identifier: MIT OR Apache-2.0
//! Holds the fast interpreter to the reference tree walk: random functions, heavy on the things whose order matters
//! (variables, loops, random numbers, nodes shared between users), must give the same results, the same errors and
//! leave the same variables and random position.

use super::*;
use crate::math;
use crate::tex::Tex;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
    fn chance(&mut self, pct: usize) -> bool {
        self.below(100) < pct
    }
}

const VARS: [&str; 4] = ["a", "b", "c", "long_name"];

/// Text of a random function of about `n` nodes. `style` shifts what it is made of.
fn random_function(r: &mut Rng, n: usize, style: usize, callee: Option<&str>) -> String {
    let mut lines = Vec::new();
    let mut at = 2u32;
    let pick = |r: &mut Rng, at: u32| -> u32 {
        // mostly recent nodes, so chains build up and nodes get shared
        if at <= 2 {
            return 2;
        }
        if r.chance(70) { at - 1 - r.below((at as usize - 2).min(6)) as u32 } else { 2 + r.below(at as usize - 2) as u32 }
    };
    lines.push("node 2 f_float v=1.5".to_string());
    at += 1;
    for _ in 0..n {
        let (x, y, z) = (pick(r, at), pick(r, at), pick(r, at));
        let v = VARS[r.below(VARS.len())];
        let kinds = match style {
            0 => r.below(14),
            1 => [6, 7, 7, 8, 9, 9, 10, 0, 11, 8, 6, 13][r.below(12)],
            // what runs straight: float operations, and sequences (some whose first part sets a variable to a random number)
            3 => [0, 1, 2, 3, 3, 4, 5, 12, 19, 20, 21, 22, 23, 24, 29, 30, 30, 31, 32, 33, 33, 34, 8, 35, 35][r.below(25)],
            // what runs straight with branches: float operations, orderings and branches, sequences of those
            4 => [0, 1, 2, 3, 3, 4, 5, 12, 19, 20, 21, 22, 23, 24, 29, 30, 31, 32, 33, 34, 8, 9, 36, 36, 36, 36, 36][r.below(27)],
            // what runs straight with variables: single numbers mostly, so that few functions fail
            5 => [6, 6, 7, 7, 7, 8, 8, 8, 0, 1, 2, 12, 37, 38, 39, 40, 41, 36, 36, 36, 36, 42, 42, 43][r.below(24)],
            _ => r.below(30),
        };
        let line = match kinds {
            0 => format!("f_add a=@{x} b=@{y}"),
            1 => format!("f_mul a=@{x} b=@{y}"),
            2 => format!("f_float v={}", r.below(9) as f32 * 0.25 - 1.0),
            3 => "f_pos".to_string(),
            4 => format!("f_vec2 x=@{x} y=@{y}"),
            5 => format!("f_swizzle a=@{x} mask=\"{}\"", ["x", "yx", "xy", "z", "xxyy", "q"][r.below(6)]),
            6 => format!("f_set a=@{x} name=\"{v}\""),
            7 => format!("f_get name=\"{v}\""),
            8 => format!("f_sequence a=@{x} b=@{y}"),
            9 => {
                lines.push(format!("node {at} f_gt a=@{x} b=@{y}"));
                at += 1;
                format!("f_if cond=@{} a=@{y} b=@{z}", at - 1)
            }
            10 => match r.below(4) {
                0 => format!("f_random seed={} b=@{x} s=@{y} lcg={} k={}", r.below(3), [1, 2, 3, 5, 10, 12][r.below(6)], r.below(3)),
                _ => format!("f_random seed={} b=@{x}", r.below(3)),
            },
            11 => {
                if r.chance(50) {
                    format!("f_loop a=@{x} c=@{y} passes={}", r.below(4))
                } else {
                    lines.push(format!("node {at} f_gt a=@{x} b=@{z}"));
                    at += 1;
                    format!("f_loop a=@{x} b=@{} c=@{y} passes={}", at - 1, r.below(5))
                }
            }
            12 => format!("f_sub a=@{x} b=@{y}"),
            13 => format!("f_to_float a=@{x}"),
            14 => format!("f_to_int a=@{x}"),
            15 => format!("f_int v={}", r.below(6)),
            16 => format!("f_get name=\"{v}\" type={}", [0, 1, 3, 4, 5, 2][r.below(6)]),
            17 => "f_size".to_string(),
            18 => "f_index".to_string(),
            19 => format!("f_input name=\"p{}\" type={} v=0.25", r.below(3), r.below(6)),
            20 => format!("f_graph_input name=\"g{}\" type={} v=0.5", r.below(3), r.below(6)),
            21 => format!("f_sample_gray a=@{x}"),
            22 => format!("f_sample_color a=@{x} filter={}", r.below(4)),
            23 => format!("f_lerp a=@{x} b=@{y} c=@{z}"),
            24 => format!("f_div_large a=@{x} b=@{y}"),
            25 => format!("f_to_bool a=@{x}"),
            26 => match callee {
                Some(f) => format!("f_call fn=\"{f}\" a=@{x} b=@{y} d=@{z}"),
                None => "f_seed".to_string(),
            },
            27 => format!("f_string v=\"t{}\"", r.below(2)),
            28 => "f_image_avg".to_string(),
            30 => {
                let op = ["f_min", "f_max", "f_pow", "f_mod", "f_div", "f_atan2", "f_atan2_approx", "f_step"][r.below(8)];
                format!("{op} a=@{x} b=@{y}")
            }
            31 if r.chance(50) => format!("f_fma a=@{x} b=@{y} c=@{z}"),
            31 => format!("f_clamp a=@{x} b=@{y} c=@{z}"),
            32 => format!("f_smoothstep a=@{x} b=@{y} c=@{z}"),
            33 => {
                let op = ["f_neg", "f_abs", "f_sqrt", "f_exp", "f_log", "f_sin", "f_cos", "f_floor", "f_fract", "f_round", "f_saturate", "f_sign"]
                    [r.below(12)];
                format!("{op} a=@{x}")
            }
            34 => format!("f_vec4 x=@{x} y=@{y} z=@{z}"),
            35 => {
                // a sequence whose first part is the same at every pixel: a variable set to a random number (numbered
                // apart, so that nothing else reads it)
                let k = 10000 + 3 * at;
                lines.push(format!("node {k} f_float v={}", r.below(5)));
                lines.push(format!("node {} f_random seed={} b=@{k}{}", k + 1, r.below(3), if r.chance(50) { " lcg=2 k=1" } else { "" }));
                lines.push(format!("node {} f_set a=@{} name=\"{v}\"", k + 2, k + 1));
                format!("f_sequence a=@{} b=@{y}", k + 2)
            }
            36 => {
                // a branch that can run straight: an ordering of the first lanes of two nodes, and a node or its negation
                // (numbered apart, so that nothing else reads them)
                let (k, op) = (20000 + 4 * at, ["f_lt", "f_le", "f_gt", "f_ge"][r.below(4)]);
                lines.push(format!("node {k} f_swizzle a=@{x} mask=\"x\""));
                lines.push(format!("node {} f_swizzle a=@{y} mask=\"x\"", k + 1));
                lines.push(format!("node {} {op} a=@{k} b=@{}", k + 2, k + 1));
                lines.push(format!("node {} f_neg a=@{z}", k + 3));
                if r.chance(50) { format!("f_if cond=@{} a=@{z} b=@{}", k + 2, k + 3) } else { format!("f_if cond=@{} a=@{} b=@{z}", k + 2, k + 3) }
            }
            37 => {
                lines.push(format!("node {} f_pos", 30000 + 4 * at));
                format!("f_swizzle a=@{} mask=\"{}\"", 30000 + 4 * at, ["x", "y"][r.below(2)])
            }
            38 => format!("f_random seed={} b=@{x} s=@{y} lcg={} k={}", r.below(3), [1, 1, 1, 2, 3, 5, 10, 12][r.below(8)], r.below(3)),
            39 => format!("f_random seed={} a=@{y} b=@{x}", r.below(3)),
            40 => format!("{} a=@{x}", ["f_to_int", "f_to_float", "f_to_float", "f_neg", "f_abs", "f_floor", "f_sign"][r.below(7)]),
            41 => format!("{} a=@{x} b=@{y}", ["f_mod", "f_div", "f_div_large", "f_min", "f_max", "f_pow", "f_step"][r.below(7)]),
            42 => {
                // a branch by any truth, whose ways are sequences that set a variable
                let k = 40000 + 8 * at;
                let op = ["f_lt", "f_le", "f_gt", "f_ge", "f_eq", "f_ne"][r.below(6)];
                lines.push(format!("node {k} {op} a=@{x} b=@{y}"));
                lines.push(format!("node {} f_set a=@{} name=\"{v}\"", k + 1, [x, y, z][r.below(3)]));
                lines.push(format!("node {} f_sequence a=@{} b=@{z}", k + 2, k + 1));
                let (yes, no) = [(k + 2, z), (z, k + 2), (k + 2, y), (k + 2, k + 1)][r.below(4)];
                format!("f_if cond=@{k} a=@{yes} b=@{no}")
            }
            43 => {
                // the same number read by a type and through a vector
                let k = 50000 + 4 * at;
                lines.push(format!("node {k} f_vec3 x=@{x} y=@{y}"));
                format!("f_swizzle a=@{k} mask=\"{}\"", ["x", "y", "z"][r.below(3)])
            }
            _ => format!("f_vec3 x=@{x} z=@{y}"),
        };
        lines.push(format!("node {at} {line}"));
        at += 1;
    }
    // reach a good part of what was made, in sequence
    let mut last = at - 1;
    for _ in 0..if matches!(style, 3 | 4) { 0 } else { r.below(6) } {
        let x = 2 + r.below(at as usize - 2) as u32;
        lines.push(format!("node {at} f_sequence a=@{x} b=@{last}"));
        last = at;
        at += 1;
    }
    lines.push(format!("node 1 f_out in=@{last}"));
    lines.join("\n")
}

fn same_result(a: &Result<Value, String>, b: &Result<Value, String>) -> bool {
    match (a, b) {
        (Ok(Value::Num(x)), Ok(Value::Num(y))) => x.lanes == y.lanes && x.int == y.int && x.v.map(f64::to_bits) == y.v.map(f64::to_bits),
        _ => a == b,
    }
}

fn sorted(s: &FnState) -> Vec<(String, Value)> {
    let mut v = s.vars.clone();
    v.sort_by(|p, q| p.0.cmp(&q.0));
    // a variable set to what an unset one reads as is the same to everything that can look
    v.retain(|(_, x)| *x != Value::float(0.0));
    v
}

/// Whether `src` compiled, whether it ran, and how many pixels a row's run took through each operation together.
fn check(src: &str, lib: &BTreeMap<String, Graph>, images: &[(&str, &Tex)], ginputs: &BTreeMap<String, Value>) -> (bool, bool, usize) {
    let g = Graph::parse_unchecked(&format!("meta kind \"function\"\n{src}")).unwrap_or_else(|e| panic!("{e:?}\n{src}"));
    let Ok(p) = Prog::compile(&g, lib) else { return (false, false, 0) };
    let mut env = FnEnv::new([16.0, 32.0]);
    env.seed = 5;
    env.index = 3;
    env.graph_inputs = ginputs;
    env.images = images.iter().map(|(n, t)| (*n, (*t).into())).collect();
    env = env.with_stats();
    env.args.insert("p1".into(), Value::vec(2, [0.5, -0.5, 0.0, 0.0]));
    let mut frame = p.frame();
    p.bind(&env, &mut frame);
    let mut any_ok = false;
    // the same frame over several runs: what carries over must not show
    for pos in [[0.25, 0.75], [0.5, 0.5], [0.25, 0.75], [0.0, 1.0]] {
        let want = p.ref_run(&env, pos);
        let got = p.run_bound(&env, pos, &mut frame);
        assert!(same_result(&want, &got), "at {pos:?}: reference {want:?}, got {got:?}\n{src}");
        any_ok |= want.is_ok();
    }
    // carried state: a run that starts from what the last one left
    let (mut sa, mut sb) = (FnState::default(), FnState::default());
    let mut f2 = p.frame();
    p.bind(&env, &mut f2);
    for pos in [[0.25, 0.75], [0.5, 0.5], [0.5, 0.5]] {
        let want = p.ref_run_in(&env, pos, &mut sa);
        let got = p.run_in_bound(&env, pos, &mut sb, &mut f2);
        assert!(same_result(&want, &got), "in state at {pos:?}: reference {want:?}, got {got:?}\n{src}");
        assert_eq!(sa.rng, sb.rng, "random position differs\n{src}");
        assert_eq!(sa.lcg_state, sb.lcg_state, "generator state differs\n{src}");
        assert_eq!(sorted(&sa), sorted(&sb), "variables differ\n{src}");
    }
    // rows of pixels at a time: what each pixel gets one by one, and the frame left as those runs leave it (the first
    // row runs the binding before it runs straight, the second crosses the pieces that go together; positions repeat)
    let pos: Vec<[f64; 2]> = (0..150).map(|k| [f64::from((k * 37) % 101) / 100.0, if k % 50 < 25 { 0.75 } else { 0.25 }]).collect();
    let (mut one, mut many) = (p.frame(), p.frame());
    p.bind(&env, &mut one);
    p.bind(&env, &mut many);
    let (head, tail) = pos.split_at(3);
    let mut wide = 0;
    for part in [head, tail] {
        let mut got = vec![None; part.len()];
        wide += p.run_bound_many(&env, part, &mut many, |k, r| {
            if let Some(g) = got.get_mut(k) {
                assert!(g.is_none(), "pixel {k} given twice\n{src}");
                *g = Some(r);
            }
        });
        for (&q, got) in part.iter().zip(got) {
            let want = p.run_bound(&env, q, &mut one);
            let got = got.unwrap_or_else(|| panic!("no value at {q:?}\n{src}"));
            assert!(same_result(&want, &got), "a row at {q:?}: one by one {want:?}, got {got:?}\n{src}");
            let reference = p.ref_run(&env, q);
            assert!(same_result(&reference, &got), "a row at {q:?}: reference {reference:?}, got {got:?}\n{src}");
        }
    }
    let (want, got) = (p.run_bound(&env, [0.3, 0.6], &mut one), p.run_bound(&env, [0.3, 0.6], &mut many));
    assert!(same_result(&want, &got), "after the rows: one by one {want:?}, got {got:?}\n{src}");
    // a new binding: nothing from the old environment may survive
    env.seed = 9;
    env.index = 4;
    env.args.insert("p0".into(), Value::float(2.0));
    p.bind(&env, &mut frame);
    for pos in [[0.25, 0.75], [0.5, 0.5]] {
        let want = p.ref_run(&env, pos);
        let got = p.run_bound(&env, pos, &mut frame);
        assert!(same_result(&want, &got), "after rebinding at {pos:?}: reference {want:?}, got {got:?}\n{src}");
    }
    (true, any_ok, wide)
}

#[test]
fn random_functions_match_the_reference() {
    let tex = Tex::from_fn(4, 4, |u, v| [u, v, u * v, 1.0]);
    let images: Vec<(&str, &Tex)> = vec![("in", &tex)];
    let mut ginputs = BTreeMap::new();
    ginputs.insert("g1".to_string(), Value::int(3));
    ginputs.insert("g0".to_string(), Value::vec(3, [1.0, 2.0, 3.0, 0.0]));
    let mut r = Rng(0x9E3779B97F4A7C15);
    let (mut compiled, mut ran, mut wide, mut through) = (0, 0, 0, 0);
    let rounds = std::env::var("TC_FUZZ_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(6000);
    for round in 0..rounds {
        let n = 3 + r.below(if round % 10 == 0 { 45 } else { 18 });
        let mut lib = BTreeMap::new();
        let callee_src = random_function(&mut r, 6, round % 2, None);
        lib.insert(
            "callee".to_string(),
            Graph::parse_unchecked(&format!("meta kind \"function\"\nnode 90 f_input name=\"p0\"\nnode 91 f_input name=\"p1\" type=3\n{callee_src}"))
                .unwrap_or_else(|e| panic!("{e:?}")),
        );
        let src = random_function(&mut r, n, round % 3, Some("callee"));
        let (c, k, d) = check(&src, &lib, &images, &ginputs);
        compiled += c as usize;
        ran += k as usize;
        wide += usize::from(d > 0);
        through += usize::from(d > 0 && through_a_sequence(&src, &lib));
    }
    // a generator that only makes broken functions would prove nothing
    eprintln!("{rounds} functions: {compiled} compiled, {ran} ran, {wide} ran rows together, {through} of them through a sequence");
    assert!(compiled > rounds / 2 && ran > rounds / 4, "compiled {compiled}, ran {ran}");
}

/// A sequence whose first part fails at some pixels (it sets a variable to a string or a number by the position, then
/// adds 1 to it) is no straight run's: those pixels fail, the others give the second part.
#[test]
fn a_sequence_whose_first_part_reads_the_position_runs_at_every_pixel() {
    let src = "node 2 f_pos\nnode 3 f_swizzle a=@2 mask=\"x\"\nnode 4 f_float v=0.5\nnode 5 f_lt a=@3 b=@4\nnode 6 f_string v=\"t\"\n\
               node 7 f_set a=@6 name=\"v\"\nnode 8 f_float v=1\nnode 9 f_sequence a=@7 b=@8\nnode 10 f_set a=@8 name=\"v\"\n\
               node 11 f_sequence a=@10 b=@8\nnode 12 f_if cond=@5 a=@9 b=@11\nnode 13 f_get name=\"v\"\nnode 14 f_add a=@13 b=@8\n\
               node 15 f_sequence a=@12 b=@14\nnode 16 f_add a=@3 b=@8\nnode 17 f_sequence a=@15 b=@16\nnode 1 f_out in=@17";
    let lib = BTreeMap::new();
    let g = Graph::parse_unchecked(&format!("meta kind \"function\"\n{src}")).unwrap();
    let p = Prog::compile(&g, &lib).unwrap();
    assert!(p.run(&FnEnv::new([16.0, 16.0]), [0.25, 0.5]).is_err() && p.run(&FnEnv::new([16.0, 16.0]), [0.75, 0.5]) == Ok(Value::float(1.75)));
    assert_eq!(check(src, &lib, &[], &BTreeMap::new()).2, 0);
    // the same with a first part that is the same everywhere (and sets a number) does run straight
    let same = src.replace("node 5 f_lt a=@3 b=@4", "node 5 f_lt a=@8 b=@4");
    assert!(check(&same, &lib, &[], &BTreeMap::new()).2 > 0);
    // a first part that calls a function reading the position: the same as reading it
    let callee = src.replace(
        "node 15 f_sequence a=@12 b=@14\nnode 16 f_add a=@3 b=@8\nnode 17 f_sequence a=@15 b=@16\nnode 1 f_out in=@17",
        "node 15 f_sequence a=@12 b=@14\nnode 1 f_out in=@15",
    );
    let mut lib = BTreeMap::new();
    lib.insert("pick".to_string(), Graph::parse_unchecked(&format!("meta kind \"function\"\n{callee}")).unwrap());
    let src = "node 2 f_call fn=\"pick\"\nnode 3 f_pos\nnode 4 f_swizzle a=@3 mask=\"x\"\nnode 5 f_float v=1\nnode 6 f_add a=@4 b=@5\n\
               node 7 f_sequence a=@2 b=@6\nnode 1 f_out in=@7";
    assert_eq!(check(src, &lib, &[], &BTreeMap::new()).2, 0);
}

/// Whether what `src` gives depends on a node of the kind `op` tells.
fn reaches(src: &str, lib: &BTreeMap<String, Graph>, op: impl Fn(Op) -> bool) -> bool {
    let g = Graph::parse_unchecked(&format!("meta kind \"function\"\n{src}")).unwrap_or_else(|e| panic!("{e:?}"));
    let Ok(p) = Prog::compile(&g, lib) else { return false };
    let c = p.code();
    let (mut seen, mut todo) = (HashSet::new(), vec![c.out]);
    while let Some(i) = todo.pop() {
        let Some(inst) = c.insts.get(i as usize).filter(|_| seen.insert(i)) else { continue };
        if op(inst.op) {
            return true;
        }
        todo.extend(inst.ins);
    }
    false
}

fn through_a_sequence(src: &str, lib: &BTreeMap<String, Graph>) -> bool {
    reaches(src, lib, |op| op == Op::Seq)
}

/// Functions made of float operations, and sequences whose first part may do anything else, which run straight: rows of
/// their pixels go through each operation together, and must give what each pixel gets one by one.
#[test]
fn rows_of_straight_functions_match_one_by_one() {
    let tex = Tex::from_fn(4, 4, |u, v| [u, v, u * v, 1.0]);
    let images: Vec<(&str, &Tex)> = vec![("in", &tex)];
    let mut ginputs = BTreeMap::new();
    ginputs.insert("g1".to_string(), Value::float(3.0));
    ginputs.insert("g0".to_string(), Value::vec(3, [1.0, 2.0, 3.0, 0.0]));
    let mut r = Rng(0x2545F4914F6CDD1D);
    let (mut ran, mut wide, mut through) = (0, 0, 0);
    let rounds = std::env::var("TC_FUZZ_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(3000);
    for round in 0..rounds {
        let n = 3 + r.below(if round % 10 == 0 { 60 } else { 20 });
        // every other one computes in single precision, as compiled graphs do
        let meta = if round % 2 == 1 { "meta float32 \"1\"\n" } else { "" };
        let src = format!("{meta}{}", random_function(&mut r, n, 3, None));
        let (_, k, d) = check(&src, &BTreeMap::new(), &images, &ginputs);
        ran += k as usize;
        wide += usize::from(d > 0);
        through += usize::from(d > 0 && through_a_sequence(&src, &BTreeMap::new()));
    }
    eprintln!("{rounds} straight functions: {ran} ran, {wide} ran rows together, {through} of them through a sequence");
    assert!(wide > rounds / 8 && through > rounds / 40, "ran {ran}, rows together {wide}, through a sequence {through}");
}

fn through_a_branch(src: &str) -> bool {
    reaches(src, &BTreeMap::new(), |op| op == Op::If)
}

/// Functions of everything whose order matters (variables set and read in and out of branches, both kinds of random
/// numbers, integers, nodes shared by the ways of a branch and what follows it): those that run straight must give what
/// the reference gives at each pixel, and most must run straight.
#[test]
fn rows_of_functions_with_variables_match_the_reference() {
    let tex = Tex::from_fn(4, 4, |u, v| [u, v, u * v, 1.0]);
    let images: Vec<(&str, &Tex)> = vec![("in", &tex)];
    let mut ginputs = BTreeMap::new();
    ginputs.insert("g1".to_string(), Value::float(3.0));
    ginputs.insert("g0".to_string(), Value::vec(3, [1.0, 2.0, 3.0, 0.0]));
    let mut r = Rng(0x6C62272E07BB0142);
    let (mut ran, mut wide, mut set, mut drew) = (0, 0, 0, 0);
    let rounds = std::env::var("TC_FUZZ_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(4000);
    for round in 0..rounds {
        let n = 4 + r.below(if round % 10 == 0 { 80 } else { 25 });
        let meta = if round % 2 == 1 { "meta float32 \"1\"\n" } else { "" };
        let src = format!("{meta}{}", random_function(&mut r, n, 5, None));
        let (_, k, d) = check(&src, &BTreeMap::new(), &images, &ginputs);
        ran += k as usize;
        if d > 0 && through_a_branch(&src) {
            wide += 1;
            set += usize::from(reaches(&src, &BTreeMap::new(), |op| op == Op::Set) && reaches(&src, &BTreeMap::new(), |op| op == Op::Get));
            drew += usize::from(reaches(&src, &BTreeMap::new(), |op| op == Op::Random));
        }
    }
    eprintln!(
        "{rounds} functions with variables: {ran} ran, {wide} with a branch ran rows together, {set} of them with variables, {drew} with random numbers"
    );
    assert!(wide > rounds / 4 && set > rounds / 8 && drew > rounds / 8, "with a branch {wide}, variables {set}, random numbers {drew}");
}

/// Functions of float operations, orderings and branches, which run straight both ways: rows of their pixels must give
/// what each pixel gets one by one, and what the reference gives.
#[test]
fn rows_of_branching_functions_match_one_by_one() {
    let tex = Tex::from_fn(4, 4, |u, v| [u, v, u * v, 1.0]);
    let images: Vec<(&str, &Tex)> = vec![("in", &tex)];
    let mut ginputs = BTreeMap::new();
    ginputs.insert("g1".to_string(), Value::float(3.0));
    ginputs.insert("g0".to_string(), Value::vec(3, [1.0, 2.0, 3.0, 0.0]));
    let mut r = Rng(0x5851F42D4C957F2D);
    let (mut ran, mut wide, mut branched) = (0, 0, 0);
    let rounds = std::env::var("TC_FUZZ_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(3000);
    for round in 0..rounds {
        let n = 3 + r.below(if round % 10 == 0 { 60 } else { 20 });
        let meta = if round % 2 == 1 { "meta float32 \"1\"\n" } else { "" };
        let src = format!("{meta}{}", random_function(&mut r, n, 4, None));
        let (_, k, d) = check(&src, &BTreeMap::new(), &images, &ginputs);
        ran += k as usize;
        wide += usize::from(d > 0);
        branched += usize::from(d > 0 && through_a_branch(&src));
    }
    eprintln!("{rounds} branching functions: {ran} ran, {wide} ran rows together, {branched} of them with a branch");
    assert!(wide > rounds / 8 && branched > rounds / 40, "ran {ran}, rows together {wide}, with a branch {branched}");
}

/// A branch by the pixel, both ways floats of the same size, under each ordering (one that holds at its edge and one
/// that doesn't): it runs straight, though the first runs all took one way, and every pixel takes its own way.
#[test]
fn a_branch_by_the_pixel_runs_straight() {
    let tex = Tex::from_fn(4, 4, |u, v| [u, v, u * v, 1.0]);
    let images: Vec<(&str, &Tex)> = vec![("in", &tex)];
    for op in ["f_lt", "f_le", "f_gt", "f_ge"] {
        for meta in ["", "meta float32 \"1\"\n"] {
            let src = format!(
                "{meta}node 2 f_pos\nnode 3 f_swizzle a=@2 mask=\"x\"\nnode 4 f_float v=0.5\nnode 5 {op} a=@3 b=@4\n\
                 node 6 f_sample_color a=@2\nnode 7 f_mul a=@6 b=@3\nnode 8 f_vec4 x=@3 y=@4 z=@3 w=@4\nnode 9 f_if cond=@5 a=@7 b=@8\n\
                 node 10 f_swizzle a=@2 mask=\"y\"\nnode 11 f_le a=@10 b=@4\nnode 12 f_add a=@9 b=@10\nnode 13 f_if cond=@11 a=@9 b=@12\n\
                 node 1 f_out in=@13"
            );
            assert!(through_a_branch(&src), "{op}");
            let (_, ran, wide) = check(&src, &BTreeMap::new(), &images, &BTreeMap::new());
            assert!(ran && wide > 0, "{op}: ran {ran}, rows together {wide}");
        }
    }
}

/// A branch whose condition holds for the whole binding runs straight only the way it takes: as many operations as the
/// same function reading that way; a binding that takes the other way gives that way.
#[test]
fn a_branch_by_the_binding_runs_only_the_way_taken() {
    let tex = Tex::from_fn(4, 4, |u, v| [u, v, u * v, 1.0]);
    let images: Vec<(&str, &Tex)> = vec![("in", &tex)];
    let src = |pick: &str| {
        format!(
            "node 2 f_pos\nnode 3 f_swizzle a=@2 mask=\"x\"\nnode 4 f_graph_input name=\"g1\" type=0 v=0.5\nnode 5 f_float v=2\n\
             node 6 f_lt a=@4 b=@5\nnode 7 f_mul a=@3 b=@3\nnode 8 f_add a=@7 b=@3\nnode 9 f_mul a=@8 b=@8\nnode 10 f_sample_gray a=@2\n\
             node 11 f_sub a=@10 b=@3\n{pick}\nnode 13 f_add a=@12 b=@3\nnode 1 f_out in=@13"
        )
    };
    let ops = |src: &str, ginputs: &BTreeMap<String, Value>| {
        let g = Graph::parse_unchecked(&format!("meta kind \"function\"\n{src}")).unwrap_or_else(|e| panic!("{e:?}"));
        let p = Prog::compile(&g, &BTreeMap::new()).unwrap_or_else(|e| panic!("{e:?}"));
        let mut env = FnEnv::new([16.0, 32.0]);
        env.graph_inputs = ginputs;
        env.images = images.iter().map(|(n, t)| (*n, (*t).into())).collect();
        let mut frame = p.frame();
        p.bind(&env, &mut frame);
        for pos in [[0.25, 0.75], [0.5, 0.5]] {
            assert!(p.run_bound(&env, pos, &mut frame).is_ok());
        }
        frame.straight_ops().unwrap_or_else(|| panic!("not straight\n{src}"))
    };
    let branch = src("node 12 f_if cond=@6 a=@9 b=@11");
    for (g1, way) in [(1.0, 9), (3.0, 11)] {
        let ginputs: BTreeMap<String, Value> = [("g1".to_string(), Value::float(g1))].into_iter().collect();
        let alone = src(&format!("node 12 f_pin a=@{way}"));
        assert_eq!(ops(&branch, &ginputs), ops(&alone, &ginputs), "g1 {g1}");
        assert!(check(&branch, &BTreeMap::new(), &images, &ginputs).2 > 0, "g1 {g1}");
    }
}

/// A branch by the pixel whose ways differ in size (a number and a pair) or in kind (an integer and a float) gives a
/// value of another shape at some pixels (the first runs take the float): it doesn't run straight, and every pixel
/// gives what the reference gives.
#[test]
fn ways_of_another_size_or_kind_run_by_the_interpreter() {
    for way in ["node 6 f_pin a=@2", "node 6 f_int v=1"] {
        let src = format!(
            "node 2 f_pos\nnode 3 f_swizzle a=@2 mask=\"x\"\nnode 4 f_float v=0.5\nnode 5 f_gt a=@3 b=@4\n{way}\n\
             node 7 f_if cond=@5 a=@6 b=@3\nnode 1 f_out in=@7"
        );
        let (_, ran, wide) = check(&src, &BTreeMap::new(), &[], &BTreeMap::new());
        assert!(ran && wide == 0, "{way}: ran {ran}, rows together {wide}");
    }
}

/// A variable set in one way of a branch by the pixel and read after it, a node that ran in one way only and is read
/// after it (setting the variable at the other pixels then), and the generator moved on in one way only: all run straight,
/// and each pixel gets what its own way leaves.
#[test]
fn what_one_way_of_a_branch_leaves_is_kept_by_the_pixel() {
    let head = "node 2 f_pos\nnode 3 f_swizzle a=@2 mask=\"x\"\nnode 4 f_float v=0.5\nnode 5 f_lt a=@3 b=@4\nnode 6 f_float v=3";
    let variable = "node 7 f_set a=@6 name=\"v\"\nnode 8 f_if cond=@5 a=@7 b=@4\nnode 9 f_get name=\"v\"\nnode 10 f_add a=@8 b=@9";
    let node = "node 7 f_get name=\"v\"\nnode 8 f_add a=@7 b=@6\nnode 9 f_set a=@8 name=\"v\"\nnode 11 f_if cond=@5 a=@9 b=@4\n\
                node 12 f_set a=@4 name=\"v\"\nnode 13 f_sequence a=@11 b=@12\nnode 14 f_sequence a=@13 b=@9\nnode 15 f_get name=\"v\"\n\
                node 10 f_add a=@14 b=@15";
    let drawn = "node 7 f_random b=@6 s=@4 lcg=1\nnode 8 f_if cond=@5 a=@7 b=@4\nnode 9 f_random b=@6 s=@6 lcg=1\nnode 10 f_add a=@8 b=@9";
    for body in [variable, node, drawn] {
        for meta in ["", "meta float32 \"1\"\n"] {
            let src = format!("{meta}{head}\n{body}\nnode 1 f_out in=@10");
            let (_, ran, wide) = check(&src, &BTreeMap::new(), &[], &BTreeMap::new());
            assert!(ran && wide > 0, "ran {ran}, rows together {wide}\n{src}");
        }
    }
}

/// Differences and quotients of single numbers both ways round, which random functions seldom run in rows: rows of
/// pixels give what each pixel gets one by one, in double and in single precision.
#[test]
fn rows_of_scalar_differences_match_one_by_one() {
    let tex = Tex::from_fn(4, 4, |u, v| [u, v, u * v, 1.0]);
    let images: Vec<(&str, &Tex)> = vec![("in", &tex)];
    let src = "node 2 f_float v=1.5\nnode 3 f_pos\nnode 4 f_swizzle a=@3 mask=\"x\"\nnode 5 f_sample_gray a=@3\n\
               node 6 f_sub a=@4 b=@5\nnode 7 f_sub a=@2 b=@6\nnode 8 f_div_large a=@7 b=@4\nnode 9 f_div_large a=@5 b=@8\n\
               node 10 f_sub a=@9 b=@2\nnode 1 f_out in=@10";
    for meta in ["", "meta float32 \"1\"\n"] {
        let (compiled, ran, wide) = check(&format!("{meta}{src}"), &BTreeMap::new(), &images, &BTreeMap::new());
        assert!(compiled && ran && wide > 0, "compiled {compiled}, ran {ran}, rows together {wide}");
    }
}

/// A sum of terms where each term sets variables from the sum before it, reading that sum twice: each node runs once.
fn doubling(terms: usize) -> String {
    let mut s = String::from("node 2 f_float v=1\nnode 3 f_set a=@2 name=\"v\"\n");
    let mut sum = 3u32;
    let mut at = 4u32;
    for k in 0..terms {
        s += &format!("node {at} f_float v={}\n", k as f32 * 0.5);
        s += &format!("node {} f_set a=@{at} name=\"v\"\n", at + 1);
        s += &format!("node {} f_set a=@{sum} name=\"w\"\n", at + 2);
        s += &format!("node {} f_sequence a=@{} b=@{}\n", at + 3, at + 1, at + 2);
        s += &format!("node {} f_add a=@{sum} b=@{}\n", at + 4, at + 3);
        sum = at + 4;
        at += 5;
    }
    s += &format!("node 1 f_out in=@{sum}\n");
    s
}

#[test]
fn chains_that_read_themselves_twice_stay_linear() {
    let lib = BTreeMap::new();
    let env = FnEnv::new([8.0, 8.0]);
    let small = Graph::parse_unchecked(&format!("meta kind \"function\"\n{}", doubling(12))).unwrap();
    let p = Prog::compile(&small, &lib).unwrap();
    assert_eq!(p.ref_run(&env, [0.5, 0.5]), p.run(&env, [0.5, 0.5]));
    let large = Graph::parse_unchecked(&format!("meta kind \"function\"\n{}", doubling(200))).unwrap();
    let p = Prog::compile(&large, &lib).unwrap();
    let mut f = p.frame();
    p.bind(&env, &mut f);
    p.run_bound(&env, [0.5, 0.5], &mut f).unwrap();
    assert!(f.counts.computed < 10_000, "{:?}", f.counts);
}

/// Not a test: `TC_COUNT_GRAPH=x.tcgraph cargo test --release --lib func::differential::count -- --ignored --nocapture` shows how
/// much a run of each function of a graph computes, which is where its time goes.
#[test]
#[ignore]
fn count_work_of_a_graph() {
    let path = std::env::var("TC_COUNT_GRAPH").unwrap_or_default();
    let g = Graph::parse(&std::fs::read_to_string(path).unwrap_or_default()).unwrap_or_else(|e| panic!("{e:?}"));
    let tex = Tex::from_fn(8, 8, |u, v| [u, v, u * v, 1.0]);
    let names: Vec<&String> = g.subgraphs.iter().filter(|(_, f)| is_function(f)).map(|(k, _)| k).collect();
    let ginputs = graph_inputs(&g);
    let mut rows = Vec::new();
    for name in names {
        let Ok(p) = compile_named(&g.subgraphs, name) else { continue };
        let mut env = FnEnv::new([64.0, 64.0]);
        env.graph_inputs = &ginputs;
        for slot in crate::graph::IMAGE_SLOTS {
            env.images.push((slot, (&tex).into()));
        }
        env = env.with_stats();
        let mut f = p.frame();
        p.bind(&env, &mut f);
        let first = p.run_bound(&env, [0.3, 0.7], &mut f);
        let c1 = f.counts;
        for k in 0..20 {
            let _ = p.run_bound(&env, [0.3 + 0.01 * k as f64, 0.2], &mut f);
        }
        let c2 = f.counts;
        let t = std::time::Instant::now();
        let mut runs = 0;
        while t.elapsed().as_secs_f64() < 0.02 && runs < 2000 {
            let _ = p.run_bound(&env, [0.3 + 0.001 * (runs % 500) as f64, 0.2], &mut f);
            runs += 1;
        }
        let per_run = t.elapsed().as_secs_f64() / runs as f64 * 1e6;
        rows.push((c2.computed - c1.computed, name.clone(), p.nodes.len(), c1, c2, per_run, first.is_ok()));
    }
    rows.sort_by_key(|r| std::cmp::Reverse(r.0));
    for r in rows.iter().take(8) {
        println!("{:>12} per 20 runs  {} nodes={} first={:?} after={:?} {:.1}us/run ok={}", r.0, r.1, r.2, r.3, r.4, r.5, r.6);
    }
}

/// Not a test by default: `TC_GRAPH_CORPUS=dir cargo test --release --lib func::differential::corpus -- --ignored --nocapture` runs
/// every function of every `.tcgraph` in `dir` with the reference and the fast form, at a few positions over one frame. Functions
/// the reference can't finish within its step budget are counted as skipped, not as matching.
#[test]
#[ignore]
fn corpus_functions_match_the_reference() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let dir = std::env::var("TC_GRAPH_CORPUS").unwrap_or_default();
    let budget = std::env::var("TC_GRAPH_BUDGET").ok().and_then(|v| v.parse().ok()).unwrap_or(3_000_000u64);
    let threads = std::env::var("TC_GRAPH_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(8usize);
    let filter = std::env::var("TC_GRAPH_ONLY").unwrap_or_default();
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "tcgraph") && p.to_string_lossy().contains(&filter))
        .collect();
    files.sort();
    let tex = Tex::from_fn(16, 16, |u, v| [u, v, math::sin(u * 37.0).abs(), 0.5 + 0.5 * math::cos(v * 23.0)]);
    let next = AtomicUsize::new(0);
    let (same, skipped, failed, errors) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).stack_size(64 << 20).build().unwrap();
    pool.scope(|s| {
        for _ in 0..threads {
            s.spawn(|_| {
                loop {
                    let Some(path) = files.get(next.fetch_add(1, Ordering::Relaxed)) else { return };
                    let Ok(g) = Graph::parse(&std::fs::read_to_string(path).unwrap_or_default()) else { continue };
                    let ginputs = graph_inputs(&g);
                    let (mut ok, mut skip, mut bad, mut err) = (0, 0, 0, 0);
                    for (name, f) in g.subgraphs.iter().filter(|(_, f)| is_function(f)) {
                        let Ok(p) = compile_named(&g.subgraphs, name) else { continue };
                        let _ = f;
                        let mut env = FnEnv::new([64.0, 128.0]);
                        env.graph_inputs = &ginputs;
                        env.seed = 3;
                        for slot in crate::graph::IMAGE_SLOTS.iter().take(4) {
                            env.images.push((slot, (&tex).into()));
                        }
                        if p.uses_stats {
                            env = env.with_stats();
                        }
                        let mut frame = p.frame();
                        p.bind(&env, &mut frame);
                        for pos in [[0.5, 0.5], [0.1, 0.8], [0.73, 0.21], [0.1, 0.8]] {
                            let want = p.ref_run_budget(&env, pos, budget);
                            let got = p.run_bound(&env, pos, &mut frame);
                            if matches!(&want, Err(e) if e == reference::OVER_BUDGET) {
                                skip += 1;
                            } else if same_result(&want, &got) {
                                ok += 1;
                                err += want.is_err() as usize;
                            } else {
                                bad += 1;
                                eprintln!("DIFF {} {name} at {pos:?}: reference {want:?}, got {got:?}", path.display());
                            }
                        }
                    }
                    println!("{} same {ok} (errors {err}) skipped {skip} different {bad}", path.file_stem().unwrap_or_default().to_string_lossy());
                    same.fetch_add(ok, Ordering::Relaxed);
                    skipped.fetch_add(skip, Ordering::Relaxed);
                    failed.fetch_add(bad, Ordering::Relaxed);
                    errors.fetch_add(err, Ordering::Relaxed);
                }
            });
        }
    });
    println!(
        "TOTAL same {} (of which errors {}) skipped {} different {}",
        same.into_inner(),
        errors.into_inner(),
        skipped.into_inner(),
        failed.load(Ordering::Relaxed)
    );
    assert_eq!(failed.load(Ordering::Relaxed), 0);
}
