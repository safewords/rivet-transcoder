#!/usr/bin/env python3
"""Retargets rustc's nvptx64 LLVM IR (text) to OpenCL-flavour spirv64 IR.

    retarget.py in.ll out.ll

What it does, and nothing else:
 * every `ptr` becomes generic, `ptr addrspace(4)`. Allocas stay private and
   tables go to addrspace(1) (CrossWorkgroup); both are cast to generic.
 * `ptx_kernel` -> `spir_kernel` with a global params pointer, `fastcc` ->
   `spir_func`, `rivet_item()` -> `(u32)get_global_id(0)`.
 * drops what only helps an optimiser (metadata, attributes, assume, lifetime,
   nuw/nsw/exact/inbounds/...) and `freeze`; undef and poison become zero.
   With no poison left to stop, `freeze` is the identity.
 * expands what SPIR-V has no plain form of: integers of odd widths, their
   bitreverse, ucmp, and constant-size memmove (all loads, then all stores).
Anything of these kinds that it does not know is an error, not a guess.
"""
import re, struct, sys

G = 'ptr addrspace(4)'
NAME = r'(?:"[^"]*"|[-a-zA-Z$._0-9]+)'
V = r'(?:%' + NAME + r'|-?\d+)'
ODD = re.compile(r'(?<![%@\w.$"-])i(?!(?:1|8|16|32|64)\b)\d+\b')
def hold(w): return next(p for p in (8, 16, 32, 64) if p >= w)
def die(why, line): sys.exit(f'retarget: {why}: {line}')

def flt(m):
    t = m.group(0)
    v = (struct.unpack('>f', bytes.fromhex(t[3:]))[0] if t.startswith('f0x')
         else struct.unpack('>f', struct.pack('>f', float(t)))[0])
    return '0x' + struct.pack('>d', v).hex().upper()

n = 0
def tmp():
    global n; n += 1
    return f'%rt.{n}'

def odd(line):
    """An operation on iN held, zero-extended, in the next wider real type."""
    m = re.match(rf'  (%{NAME}) = (\w+) (.*)$', line)
    if not m: die('odd-width integer', line)
    d, op, rest = m.groups()
    if op in ('and', 'or', 'lshr', 'shl'):
        m = re.fullmatch(rf'i(\d+) ({V}), ({V})', rest) or die('operand', line)
        w = int(m[1]); p = hold(w); mask = (1 << w) - 1
        a, b = (x if x[0] == '%' else str(int(x) & mask) for x in (m[2], m[3]))
        if op != 'shl': return [f'  {d} = {op} i{p} {a}, {b}']
        t = tmp()
        return [f'  {t} = shl i{p} {a}, {b}', f'  {d} = and i{p} {t}, {mask}']
    if op == 'trunc':
        m = re.fullmatch(rf'i(\d+) ({V}) to i(\d+)', rest) or die('operand', line)
        f, x, t = int(m[1]), m[2], int(m[3]); pf = hold(f)
        if t in (1, 8, 16, 32, 64):
            return [f'  {d} = trunc i{pf} {x} to i{t}' if pf > t else die('trunc', line)]
        p = hold(t); mask = (1 << t) - 1
        if p == pf: return [f'  {d} = and i{p} {x}, {mask}']
        y = tmp()
        return [f'  {y} = trunc i{pf} {x} to i{p}', f'  {d} = and i{p} {y}, {mask}']
    if op == 'zext':
        m = re.fullmatch(rf'i(\d+) ({V}) to i(\d+)', rest) or die('operand', line)
        a, b = hold(int(m[1])), hold(int(m[3]))
        return [f'  {d} = zext i{a} {m[2]} to i{b}' if a < b else f'  {d} = or i{a} {m[2]}, 0']
    if op == 'call' and (m := re.fullmatch(rf'i(\d+) @llvm\.bitreverse\.i\1\(i\1 ({V})\)', rest)):
        w = int(m[1]); p = hold(w); out = []; acc = '0'
        for i in range(w):
            a, b, c, e = tmp(), tmp(), tmp(), (d if i == w - 1 else tmp())
            out += [f'  {a} = lshr i{p} {m[2]}, {i}', f'  {b} = and i{p} {a}, 1',
                    f'  {c} = shl i{p} {b}, {w - 1 - i}', f'  {e} = or i{p} {acc}, {c}']
            acc = e
        return out
    die('odd-width integer', line)

def memmove(line):
    m = re.search(rf'\({re.escape(G)} (?:align (\d+) )?({V}), {re.escape(G)} (?:align (\d+) )?({V}), i64 (\d+), i1 false\)', line)
    if not m or int(m[5]) > 256: die('memmove', line)
    al = min(int(m[1] or 1), int(m[3] or 1), 4); size = int(m[5])
    if size % al: al = 1
    ld, st = [], []
    for o in range(0, size, al):
        a, b, v = tmp(), tmp(), tmp()
        ld += [f'  {a} = getelementptr i8, {G} {m[4]}, i64 {o}', f'  {v} = load i{8*al}, {G} {a}, align {al}']
        st += [f'  {b} = getelementptr i8, {G} {m[2]}, i64 {o}', f'  store i{8*al} {v}, {G} {b}, align {al}']
    return ld + st

FLAGS = re.compile(r'(?<![%@\w.$"-])(?:nuw|nsw|nusw|exact|disjoint|inbounds|nneg|samesign|nsz|nnan|ninf|arcp|contract|afn|reassoc|fast|tail|notail|musttail) ')
ATTRS = re.compile(r'(?<![%@\w.$"-])(?:noalias|nofree|noundef|nonnull|readonly|readnone|writeonly|writable|immarg|'
                   r'captures\([^)]*\)|dereferenceable(?:_or_null)?\(\d+\)|range\([^)]*\)|dead_on_return(?:\(\d+\))?|dead_on_unwind)(?: |(?=[,)]))')
DROP = re.compile(r'@llvm\.(?:assume|lifetime\.(?:start|end)|experimental\.noalias\.scope\.decl)\b')

def main(src, dst):
    lines = open(src).read().split('\n')
    # Strings (table bytes) and the panic handler's body are not touched / kept.
    tables = {m[1] for l in lines if (m := re.match(rf'@({NAME}) = ', l))}
    out = ['target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"',
           'target triple = "spirv64v1.2-unknown-unknown"', '']
    calls_item = False; skip = False; pending = None; decls = []; atomics = set()
    for l in lines:
        if skip:
            skip = l != '}'; continue
        if not l or l[0] in ';!' or l.startswith(('source_filename', 'target ', 'attributes ')): continue
        if l[0] == '@':
            m = re.match(rf'(@{NAME}) = (?:private|internal) (?:unnamed_addr )?constant (.*)$', l) or die('global', l)
            body = re.sub(r', !\w+ !\d+', '', m[2])
            if '@' in re.sub(r'c"[^"]*"', '', body): die('table with an address in it', l)
            if ' c"' not in body: body = re.sub(r'f0x[0-9A-F]{8}|[+-]inf\b|-?\d+\.\d+e[+-]\d+', flt, body)
            out.append(f'{m[1]} = internal unnamed_addr addrspace(1) constant ' + re.sub(r'\b(poison|undef)\b', 'zeroinitializer', body) if ' c"' not in body
                       else f'{m[1]} = internal unnamed_addr addrspace(1) constant {body}')
            continue
        if 'rust_begin_unwind' in l and l.startswith('define'): skip = True; continue
        if DROP.search(l) or '@llvm.trap' in l and l.startswith('declare'): continue
        if re.match(rf'{NAME}:', l): 
            out.append(l.split(';')[0].rstrip())
            if pending: out.append(pending); pending = None
            continue
        if l == '}': out += [l, '']; continue
        # The IEEE 754-2019 pair, which LLVM 22 cannot select; OpenCL's fmin and
        # fmax differ from them only for signalling NaNs.
        l = l.replace('@llvm.minimumnum.', '@llvm.minnum.').replace('@llvm.maximumnum.', '@llvm.maxnum.')
        # Instructions, definitions and declarations.
        l = re.sub(r'(?:,)? !(?:noalias|alias\.scope|noundef|guid|range|prof|nonnull|align|unpredictable|tbaa|llvm\.loop|nosanitize|srcloc|callees|dereferenceable) !\d+', '', l)
        if re.search(r'![\w.]', l): die('metadata', l)
        l = re.sub(r' #\d+', '', l); l = FLAGS.sub('', l)
        call = l.startswith(('define', 'declare')) or re.search(r'(?:= |^  )call ', l)
        if call: l = ATTRS.sub('', l); l = re.sub(r' (?=[,)])', '', l)
        l = re.sub(r'(?<![%@\w.$"-])(?:poison|undef)\b', 'zeroinitializer', l)
        l = re.sub(r'(?<![\w.$"%@-])(?:f0x[0-9A-F]{8}|[+-]inf\b|-?\d+\.\d+e[+-]\d+)', flt, l)
        l = re.sub(r'(?<![%@\w.$"-])ptr\b(?![\w.$"-])', G, l)
        if l.startswith('define'):
            l = l.replace(' unnamed_addr', '')
            l = re.sub(r'\([^@]*$', lambda m: re.sub(r' align \d+', '', m[0]), l)
            if 'ptx_kernel' in l:
                m = re.fullmatch(rf'define ptx_kernel void @(\w+)\({re.escape(G)} (%{NAME}), i32 (%{NAME}), i32 (%{NAME})\) \{{', l) or die('kernel', l)
                l = f'define spir_kernel void @{m[1]}(ptr addrspace(1) %rt.params, i32 {m[3]}, i32 {m[4]}) {{'
                pending = f'  {m[2]} = addrspacecast ptr addrspace(1) %rt.params to {G}'
            else: l = l.replace('fastcc', 'spir_func')
            out.append(l); continue
        if l.startswith('declare'):
            if 'rivet_item' in l or 'memmove' in l or 'ucmp' in l or ODD.search(l): continue
            decls.append(re.sub(r'\.p0\b', '.p4', l)); continue
        l = l.replace('call fastcc ', 'call spir_func ')
        if m := re.fullmatch(rf'  (%{NAME}) = call i32 @rivet_item\(\)', l):
            t = tmp(); calls_item = True
            out += [f'  {t} = call spir_func i64 @_Z13get_global_idj(i32 0)', f'  {m[1]} = trunc i64 {t} to i32']; continue
        if m := re.fullmatch(rf'  (%{NAME}) = (alloca .*)', l):
            t = tmp(); out += [f'  {t} = {m[2]}', f'  {m[1]} = addrspacecast ptr {t} to {G}']; continue
        if m := re.fullmatch(rf'  (%{NAME}) = freeze (.*) ({V})', l):
            if m[2] not in ('i8', 'i16', 'i32', 'i64'): die('freeze', l)
            out.append(f'  {m[1]} = or {m[2]} {m[3]}, 0'); continue
        if 'freeze' in l: die('freeze', l)
        if m := re.fullmatch(rf'  (%{NAME}) = call i(\d+) @llvm\.ucmp\.i\2\.(i\d+)\(\3 ({V}), \3 ({V})\)', l):
            a, b, c, e = tmp(), tmp(), tmp(), tmp()
            out += [f'  {a} = icmp ugt {m[3]} {m[4]}, {m[5]}', f'  {b} = icmp ult {m[3]} {m[4]}, {m[5]}',
                    f'  {c} = zext i1 {a} to i{m[2]}', f'  {e} = zext i1 {b} to i{m[2]}', f'  {m[1]} = sub i{m[2]} {c}, {e}']; continue
        if '@llvm.memmove' in l: out += memmove(l); continue
        if ODD.search(l): out += odd(l); continue
        l = re.sub(r'(@llvm\.mem\w+)((?:\.p0)+)', lambda m: m[1] + m[2].replace('p0', 'p4'), l)
        if m := re.fullmatch(rf'  (%{NAME}) = atomicrmw (\w+) {re.escape(G)} (\S+), i32 ({V}) monotonic, align 4', l):
            # In a function of its own: llc puts an atomic's scope constants where
            # its machine verifier then finds later uses of them undominated.
            # Scope: the items of one launch, on one device (Rust's is CrossDevice).
            atomics.add(m[2])
            l = f'  {m[1]} = call spir_func i32 @rt.atomic.{m[2]}({G} {m[3]}, i32 {m[4]})'
        elif 'atomicrmw' in l: die('atomic', l)
        l = re.sub(rf'@({NAME})', lambda m: f'addrspacecast (ptr addrspace(1) @{m[1]} to {G})' if m[1] in tables else m[0], l)
        out.append(l)
    if not calls_item: sys.exit('retarget: no item index')
    for op in sorted(atomics):
        out += [f'define internal spir_func i32 @rt.atomic.{op}({G} %p, i32 %v) {{',
                # They are all on global memory, and OpenCL C 1.2 has no other.
                f'  %g = addrspacecast {G} %p to ptr addrspace(1)',
                f'  %r = atomicrmw {op} ptr addrspace(1) %g, i32 %v syncscope("device") monotonic, align 4', '  ret i32 %r', '}', '']
    out += sorted(decls) + ['declare spir_func i64 @_Z13get_global_idj(i32)', '',
            '!opencl.ocl.version = !{!0}', '!opencl.spir.version = !{!0}', '!0 = !{i32 2, i32 0}', '']
    open(dst, 'w').write('\n'.join(out))
main(*sys.argv[1:])
