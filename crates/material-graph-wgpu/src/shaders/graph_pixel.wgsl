@group(0) @binding(0) var<storage, read> parameters: array<vec4f>;

fn tc_wrap(i: vec2i, size: vec2i) -> vec2i {
    let remainder = i % size;
    return select(remainder, remainder + size, remainder < vec2i(0));
}

fn tc_sample_position(uv: vec2f) -> vec2f {
    let finite = (bitcast<vec2u>(uv) & vec2u(0x7f800000u)) != vec2u(0x7f800000u);
    return select(vec2f(0.0), uv, finite);
}

fn tc_nearest(position: vec2f, n: vec2i, mode: u32) -> vec2i {
    let size = vec2f(n);
    if ((mode & 2u) != 0u) {
        return clamp(vec2i(floor(clamp(position, vec2f(0.0), vec2f(1.0)) * size)), vec2i(0), n - 1);
    }
    return tc_wrap(vec2i(floor(position * size)), n);
}

struct SampleFootprint {
    a: vec2i,
    b: vec2i,
    t: vec2f,
}

fn tc_bilinear(position: vec2f, n: vec2i, mode: u32) -> SampleFootprint {
    let size = vec2f(n);
    var uv = position;
    if ((mode & 2u) != 0u) {
        let edge = 0.5 / size;
        uv = clamp(uv, edge, 1.0 - edge);
    }
    let texel = uv * size - 0.5;
    let base = floor(texel);
    let a = tc_wrap(vec2i(base), n);
    let b = select(a + 1, vec2i(0), a + 1 == n);
    return SampleFootprint(a, b, texel - base);
}

fn tc_sample(input: texture_2d<f32>, uv: vec2f, mode: u32) -> vec4f {
    let n = vec2i(textureDimensions(input));
    let position = tc_sample_position(uv);
    if ((mode & 1u) == 0u) {
        return textureLoad(input, tc_nearest(position, n, mode), 0);
    }
    let sample = tc_bilinear(position, n, mode);
    let p00 = textureLoad(input, sample.a, 0);
    let p10 = textureLoad(input, vec2i(sample.b.x, sample.a.y), 0);
    let p01 = textureLoad(input, vec2i(sample.a.x, sample.b.y), 0);
    let p11 = textureLoad(input, sample.b, 0);
    let top = p00 + (p10 - p00) * sample.t.x;
    let bottom = p01 + (p11 - p01) * sample.t.x;
    return top + (bottom - top) * sample.t.y;
}

// Read packed grayscale values in the same normalized units as an uploaded float image.
fn tc_sample_steps(input: texture_2d<u32>, uv: vec2f, mode: u32, div: f32) -> f32 {
    let n = vec2i(textureDimensions(input));
    let position = tc_sample_position(uv);
    if ((mode & 1u) == 0u) {
        return f32(textureLoad(input, tc_nearest(position, n, mode), 0).x) / div;
    }
    let sample = tc_bilinear(position, n, mode);
    let p00 = f32(textureLoad(input, sample.a, 0).x) / div;
    let p10 = f32(textureLoad(input, vec2i(sample.b.x, sample.a.y), 0).x) / div;
    let p01 = f32(textureLoad(input, vec2i(sample.a.x, sample.b.y), 0).x) / div;
    let p11 = f32(textureLoad(input, sample.b, 0).x) / div;
    let top = p00 + (p10 - p00) * sample.t.x;
    let bottom = p01 + (p11 - p01) * sample.t.x;
    return top + (bottom - top) * sample.t.y;
}

fn tc_lum(p: vec4f) -> f32 {
    return 0.2126 * p.x + 0.7152 * p.y + 0.0722 * p.z;
}

fn tc_div_large(p: f32, q: f32) -> f32 {
    if (q != 0.0) { return tc_div(p, q); }
    return sign(p) * 1e30;
}

// A sum, a difference or a product as the program wrote it, rounded once and on its own: what comes out of here the adapter's compiler
// cannot see through, so it cannot fold the step into its neighbours (a*b + a*c into a*(b + c), (x + 1) + 2 into x + 3), which moves
// the last bit. The bits pass through an exclusive or with the sign of the width, a zero known only when the shader runs.
fn tc_hold1(v: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(v) ^ (bitcast<u32>(parameters[0].x) >> 31u));
}

fn tc_hold2(v: vec2f) -> vec2f {
    return bitcast<vec2f>(bitcast<vec2u>(v) ^ vec2u(bitcast<u32>(parameters[0].x) >> 31u));
}

fn tc_hold3(v: vec3f) -> vec3f {
    return bitcast<vec3f>(bitcast<vec3u>(v) ^ vec3u(bitcast<u32>(parameters[0].x) >> 31u));
}

fn tc_hold4(v: vec4f) -> vec4f {
    return bitcast<vec4f>(bitcast<vec4u>(v) ^ vec4u(bitcast<u32>(parameters[0].x) >> 31u));
}

// Whole-number arithmetic for the steps a hash magnifies. An adapter's `fma` rounds once or twice by its maker and its cosine is only
// roughly right (on an Intel Arc `fma` is a product and a sum, and `cos` near 1 is up to 3e-5 off), while `fract(cos(..) * 12345.7)`
// shows every bit of either. A 64-bit number is its (high, low) words.
fn tc_shl64(v: vec2u, n: u32) -> vec2u {
    if (n == 0u) { return v; }
    if (n >= 32u) { return vec2u(v.y << (n - 32u), 0u); }
    return vec2u((v.x << n) | (v.y >> (32u - n)), v.y << n);
}

// Shifted right; what is shifted out stays as the lowest bit, so a later rounding still sees that it was there.
fn tc_shr64_sticky(v: vec2u, n: u32) -> vec2u {
    if (n == 0u) { return v; }
    if (n >= 64u) { return vec2u(0u, select(0u, 1u, (v.x | v.y) != 0u)); }
    if (n == 32u) { return vec2u(0u, v.x | select(0u, 1u, v.y != 0u)); }
    if (n > 32u) {
        let m = n - 32u;
        return vec2u(0u, (v.x >> m) | select(0u, 1u, ((v.x << (32u - m)) | v.y) != 0u));
    }
    return vec2u(v.x >> n, (v.y >> n) | (v.x << (32u - n)) | select(0u, 1u, (v.y << (32u - n)) != 0u));
}

fn tc_sub64(a: vec2u, b: vec2u) -> vec2u {
    return vec2u(a.x - b.x - select(0u, 1u, a.y < b.y), a.y - b.y);
}

// The 64-bit product of two 32-bit numbers.
fn tc_mul32(a: u32, b: u32) -> vec2u {
    let al = a & 0xffffu;
    let ah = a >> 16u;
    let bl = b & 0xffffu;
    let bh = b >> 16u;
    let ll = al * bl;
    let lh = al * bh;
    let hl = ah * bl;
    let middle = (ll >> 16u) + (lh & 0xffffu) + (hl & 0xffffu);
    return vec2u(ah * bh + (lh >> 16u) + (hl >> 16u) + (middle >> 16u), (middle << 16u) | (ll & 0xffffu));
}

// The high half of the product of two 64-bit numbers, up to three of its last steps short.
fn tc_mulhi64(a: vec2u, b: vec2u) -> vec2u {
    let high = tc_mul32(a.x, b.x);
    let p = tc_mul32(a.x, b.y).x;
    let q = tc_mul32(a.y, b.x).x;
    let first = high.y + p;
    let low = first + q;
    return vec2u(high.x + select(0u, 1u, first < p) + select(0u, 1u, low < q), low);
}

// The float nearest to `m * 2^exponent`, ties to even, of a nonzero `m`; `fallback` where that is outside the normal range.
fn tc_pack(m: vec2u, exponent: i32, negative: bool, fallback: f32) -> f32 {
    let lead = select(countLeadingZeros(m.x), 32u + countLeadingZeros(m.y), m.x == 0u);
    let n = tc_shl64(m, lead);
    var mantissa = n.x >> 8u;
    let half = (n.x & 0x80u) != 0u;
    let below = ((n.x & 0x7fu) | n.y) != 0u;
    if (half && (below || (mantissa & 1u) == 1u)) { mantissa += 1u; }
    var field = exponent - i32(lead) + 190;
    if (mantissa == 0x1000000u) {
        mantissa = 0x800000u;
        field += 1;
    }
    if (field <= 0 || field >= 255) { return fallback; }
    return bitcast<f32>(select(0u, 0x80000000u, negative) | (u32(field) << 23u) | (mantissa & 0x7fffffu));
}

// `a * b + c` rounded once, to nearest and ties to even, whatever the adapter's own `fma` does. A zero, a subnormal, an infinity or a
// NaN among the operands, and a result outside the normal range, take the plain product and sum.
fn tc_fma(a: f32, b: f32, c: f32) -> f32 {
    let plain = a * b + c;
    let ua = bitcast<u32>(a);
    let ub = bitcast<u32>(b);
    let uc = bitcast<u32>(c);
    let ea = (ua >> 23u) & 0xffu;
    let eb = (ub >> 23u) & 0xffu;
    let ec = (uc >> 23u) & 0xffu;
    if (ea == 0u || eb == 0u || ec == 0u || ea == 255u || eb == 255u || ec == 255u) { return plain; }
    // both with their top bit at 61 or 62, and the exponent of their lowest bit
    let product = tc_shl64(tc_mul32((ua & 0x7fffffu) | 0x800000u, (ub & 0x7fffffu) | 0x800000u), 15u);
    let addend = vec2u(((uc & 0x7fffffu) | 0x800000u) << 7u, 0u);
    let product_exponent = i32(ea) + i32(eb) - 315;
    let addend_exponent = i32(ec) - 189;
    let product_negative = ((ua ^ ub) >> 31u) != 0u;
    let addend_negative = (uc >> 31u) != 0u;
    var x = product;
    var y = addend;
    var exponent = product_exponent;
    if (product_exponent >= addend_exponent) {
        y = tc_shr64_sticky(addend, u32(product_exponent - addend_exponent));
    } else {
        x = tc_shr64_sticky(product, u32(addend_exponent - product_exponent));
        exponent = addend_exponent;
    }
    var sum: vec2u;
    var negative = product_negative;
    if (product_negative == addend_negative) {
        let low = x.y + y.y;
        sum = vec2u(x.x + y.x + select(0u, 1u, low < x.y), low);
    } else {
        let y_larger = y.x > x.x || (y.x == x.x && y.y > x.y);
        sum = tc_sub64(select(x, y, y_larger), select(y, x, y_larger));
        negative = product_negative != y_larger;
    }
    if ((sum.x | sum.y) == 0u) { return 0.0; }
    return tc_pack(sum, exponent, negative, plain);
}

// `p / q` rounded to nearest by long division: an adapter's own quotient may be a step or two off (a quarter of them are one step off
// on an Intel Arc). A zero, a subnormal, an infinity or a NaN among the operands, and a quotient outside the normal range, take the
// adapter's.
fn tc_div(p: f32, q: f32) -> f32 {
    let plain = p / q;
    let up = bitcast<u32>(p);
    let uq = bitcast<u32>(q);
    let ep = (up >> 23u) & 0xffu;
    let eq = (uq >> 23u) & 0xffu;
    if (ep == 0u || eq == 0u || ep == 255u || eq == 255u) { return plain; }
    let d = (uq & 0x7fffffu) | 0x800000u;
    var n = ((up & 0x7fffffu) | 0x800000u) << 7u;
    var quotient = n / d;
    var rest = n % d;
    for (var i = 0; i < 3; i++) {
        n = rest << 8u;
        quotient = (quotient << 8u) | (n / d);
        rest = n % d;
    }
    return tc_pack(vec2u(quotient, select(0u, 1u, rest != 0u)), i32(ep) - i32(eq) - 63, ((up ^ uq) >> 31u) != 0u, plain);
}

// `x / 2 pi` with the product cut toward zero at single precision, less its floor: the quarter turn nearest to it and what is left of
// it, in turns and at most an eighth.
fn tc_turn(x: f32) -> vec2f {
    let bits = bitcast<u32>(x);
    let e = (bits >> 23u) & 0xffu;
    var t = x * 0.15915494;
    if (e > 3u && e < 255u) {
        let p = tc_mul32((bits & 0x7fffffu) | 0x800000u, 0xa2f983u);
        let wide = (p.x & 0x8000u) != 0u;
        let mantissa = select((p.x << 9u) | (p.y >> 23u), (p.x << 8u) | (p.y >> 24u), wide);
        let field = select(e - 3u, e - 2u, wide);
        t = bitcast<f32>((bits & 0x80000000u) | (field << 23u) | (mantissa & 0x7fffffu));
    }
    // below zero the floor leaves more bits than a float holds: rounded to nearest here, as the CPU does, not as the adapter might
    var part = t - floor(t);
    let turn_bits = bitcast<u32>(t);
    let turn_exponent = (turn_bits >> 23u) & 0xffu;
    if (t < 0.0 && turn_exponent > 0u && turn_exponent < 255u) {
        part = select(1.0, 0.0, turn_exponent >= 150u);
        if (turn_exponent >= 86u && turn_exponent < 150u) {
            // the part of |t| after the point, of 2^64, and what is left of one
            let after = tc_shl64(vec2u(0u, (turn_bits & 0x7fffffu) | 0x800000u), turn_exponent - 86u);
            if ((after.x | after.y) == 0u) {
                part = 0.0;
            } else {
                part = tc_pack(tc_sub64(vec2u(0u, 0u), after), -64, false, 1.0);
            }
        }
    }
    let quarter = floor(part * 4.0 + 0.5);
    return vec2f(quarter, part - quarter * 0.25);
}

// The sine (`sine` set) or the cosine of `part` of a turn, at most an eighth either way, rounded from 62 bits: the series in
// `(4 part)^2`, its terms (pi/2)^2k / (2k)! for the cosine and (pi/2)^2k / (2k+1)! for the sine over its angle, as parts of 2^62.
fn tc_turn_wave(part: f32, sine: bool) -> f32 {
    let bits = bitcast<u32>(part);
    let e = (bits >> 23u) & 0xffu;
    let plain = part * 6.2831855;
    if (e == 0u) { return select(1.0, plain, sine); }
    let m = (bits & 0x7fffffu) | 0x800000u;
    // 4 |part| as a part of 2^64, and its square
    var u = vec2u(0u, 0u);
    if (e >= 84u) {
        u = tc_shl64(vec2u(0u, m), e - 84u);
    } else if (e > 60u) {
        u = vec2u(0u, m >> (84u - e));
    }
    let w = tc_mulhi64(u, u);
    var acc = select(vec2u(0x00000006u, 0xdb893d13u), vec2u(0x00000000u, 0x75092634u), sine);
    acc = tc_sub64(select(vec2u(0x000001f9u, 0xd38a3764u), vec2u(0x00000026u, 0xe8e33f56u), sine), tc_mulhi64(w, acc));
    acc = tc_sub64(select(vec2u(0x000069b4u, 0x7ca8812au), vec2u(0x0000099cu, 0x0b552304u), sine), tc_mulhi64(w, acc));
    acc = tc_sub64(select(vec2u(0x000f0fa8u, 0x3448dd5du), vec2u(0x0001ac68u, 0x05cf350au), sine), tc_mulhi64(w, acc));
    acc = tc_sub64(select(vec2u(0x0155d3c7u, 0xe3cbffa0u), vec2u(0x0030d51cu, 0x8e41b6ceu), sine), tc_mulhi64(w, acc));
    acc = tc_sub64(select(vec2u(0x103c1f08u, 0x1b5ac3b3u), vec2u(0x033f3968u, 0x05788d8au), sine), tc_mulhi64(w, acc));
    acc = tc_sub64(select(vec2u(0x4ef4f326u, 0xf9177969u), vec2u(0x1a51a662u, 0x5307d323u), sine), tc_mulhi64(w, acc));
    acc = tc_sub64(vec2u(0x40000000u, 0u), tc_mulhi64(w, acc));
    if (!sine) { return tc_pack(acc, -62, false, 1.0); }
    // the sine is 2 pi |part| times that: 2 pi as parts of 2^61, then the 24 bits of `part` times the 62 of the product, exactly
    let k = tc_mulhi64(vec2u(0xc90fdaa2u, 0x2168c235u), acc);
    let high = tc_mul32(m, k.x);
    let low = tc_mul32(m, k.y);
    let middle = high.y + low.x;
    let top = high.x + select(0u, 1u, middle < low.x);
    return tc_pack(vec2u(top, middle | select(0u, 1u, low.y != 0u)), i32(e) - 177, (bits >> 31u) != 0u, plain);
}

fn tc_sin_turns(x: f32) -> f32 {
    let t = tc_turn(x);
    let quarter = u32(t.x) & 3u;
    let v = tc_turn_wave(t.y, (quarter & 1u) == 0u);
    return select(v, -v, quarter >= 2u);
}

fn tc_cos_turns(x: f32) -> f32 {
    let t = tc_turn(x);
    let quarter = u32(t.x) & 3u;
    let v = tc_turn_wave(t.y, (quarter & 1u) == 1u);
    return select(v, -v, quarter == 1u || quarter == 2u);
}

fn tc_sin_poly(x: f32) -> f32 {
    let turns = x / 6.2831855;
    let u = x - sign(turns) * floor(abs(turns) + 0.5) * 6.2831855;
    let v = select(abs(u), 3.1415927 - abs(u), abs(u) > 1.5707964);
    let q = v * v;
    return sign(u) * v * (1.0 + q * (-1.0 / 6.0 + q * (1.0 / 120.0 + q * -0.000191765)));
}

fn tc_cos_poly(x: f32) -> f32 { return tc_sin_poly(1.5707964 - x); }

fn tc_atan2(y: f32, x: f32) -> f32 {
    let ax = abs(x);
    let ay = abs(y);
    if (max(ax, ay) == 0.0) { return 0.0; }
    let t = min(ax, ay) / max(ax, ay);
    let p = t * (1.0024898 + t * (-0.0123815 + t * (-0.34731436 + t * 0.14260462)));
    let r = select(p, 1.5707964 - p, ay > ax);
    let angle = select(r, 3.1415927 - r, x < 0.0);
    return select(angle, -angle, y < 0.0);
}

fn tc_smooth(lo: f32, hi: f32, x: f32) -> f32 {
    let t = select(saturate((x - lo) / (hi - lo)), step(lo, x), abs(hi - lo) < 1e-12);
    return t * t * (3.0 - 2.0 * t);
}

fn tc_pow(p: f32, q: f32) -> f32 {
    if (p >= 0.0) { return pow(p, q); }
    if (fract(q) != 0.0) { return 0.0; }
    return select(pow(-p, q), -pow(-p, q), q % 2.0 != 0.0);
}
