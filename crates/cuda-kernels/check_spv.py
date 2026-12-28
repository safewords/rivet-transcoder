#!/usr/bin/env python3
"""Reads a SPIR-V binary on its own terms (not LLVM's): checks it, and with
--c writes it out as C, so that the very module a GPU would get can be run on a CPU.

    check_spv.py in.spv [--c out.c --set NAME]

It is no spirv-val. It checks: header and instruction framing, only known
opcodes, ids below the bound and defined once, operand types of arithmetic,
memory and conversions, phis against the real predecessors, that every
definition dominates its uses, Generic pointers made only by a cast or an
address, capabilities, extensions, and that nothing is imported.
"""
import re, struct, sys, collections
src = sys.argv[1]; opt = dict(zip(sys.argv[2::2], sys.argv[3::2]))
def die(*a): sys.exit(f'{src}: ' + ' '.join(map(str, a)))
raw = open(src, 'rb').read(); W = struct.unpack(f'<{len(raw)//4}I', raw)
if len(raw) % 4 or W[0] != 0x07230203 or W[4]: die('header')
version, bound = f'{W[1]>>16&255}.{W[1]>>8&255}', W[3]
def text(ws):
    b = struct.pack(f'<{len(ws)}I', *ws); e = b.index(0); return b[:e].decode(), e // 4 + 1
ins = []; i = 5
while i < len(W):
    n, op = W[i] >> 16, W[i] & 0xffff
    if not n or i + n > len(W): die('framing at word', i)
    ins.append((op, W[i+1:i+n])); i += n
CAPS = {4:'Addresses', 5:'Linkage', 6:'Kernel', 10:'Float64', 11:'Int64', 22:'Int16', 38:'GenericPointer', 39:'Int8'}
SC = {0:'UniformConstant', 1:'Input', 5:'CrossWorkgroup', 7:'Function', 8:'Generic'}
BIN = {128:'+', 130:'-', 132:'*', 197:'|', 198:'^', 199:'&', 134:'/', 137:'%'}
FBIN = {129:'+', 131:'-', 133:'*', 136:'/'}
CMP = {170:('==',0), 171:('!=',0), 172:('>',0), 173:('>',1), 174:('>=',0), 175:('>=',1), 176:('<',0), 177:('<',1), 178:('<=',0), 179:('<=',1)}
FCMP = {180:'==', 182:'O!=', 184:'<', 186:'>', 188:'<=', 190:'>=', 181:'U==', 183:'!=', 185:'U<', 187:'U>', 189:'U<=', 191:'U>='}
ty = {}; const = {}; names = {}; of = {}; var = {}; caps = []; exts = []; entries = {}; link = []; builtin = {}; sat = set(); modes = collections.Counter()
funcs = []; f = b = None; defs = set(); used = collections.Counter(); extnames = collections.Counter()
def define(r, t=None):
    if r in defs or r >= bound: die('id', r, 'defined twice or out of bound')
    defs.add(r)
    if t is not None:
        if t not in ty: die('type', t, 'not declared')
        of[r] = t
for op, a in ins:
    used[op] += 1
    if op == 251: die('a switch, which Intel\'s translator gets wrong (see build-intel.sh)')
    if op == 250 and a[1] == a[2]: die('both ways of a branch go to one block, likewise')
    if op == 17: caps.append(CAPS.get(a[0], f'?{a[0]}'))
    elif op == 10: exts.append(text(a)[0])
    elif op == 11:
        define(a[0]); 
        if text(a[1:])[0] != 'OpenCL.std': die('import set', text(a[1:])[0])
    elif op == 14:
        if a != (2, 2): die('memory model', a)
    elif op == 15: 
        if a[0] != 6: die('execution model', a[0])
        nm, k = text(a[2:]); entries[a[1]] = (nm, a[2+k:])
    elif op == 16: modes[a[1]] += 1
    elif op in (3, 5): names[a[0]] = text(a[1:])[0] if op == 5 else ''
    elif op == 71:
        if a[1] == 41: link.append((a[0], text(a[2:])[0], a[-1]))
        elif a[1] == 11: builtin[a[0]] = a[2]
        elif a[1] == 28: sat.add(a[0])
        elif a[1] not in (22, 38, 44): die('decoration', a)
    elif op in (19, 20): define(a[0]); ty[a[0]] = ('void',) if op == 19 else ('bool',)
    elif op == 21: 
        define(a[0]); ty[a[0]] = ('int', a[1])
        if a[1] not in (8, 16, 32, 64): die('integer width', a[1])
    elif op == 22: define(a[0]); ty[a[0]] = ('float', a[1])
    elif op == 23: define(a[0]); ty[a[0]] = ('vec', a[1], a[2])
    elif op == 28: define(a[0]); ty[a[0]] = ('arr', a[1], const[a[2]][1])
    elif op == 30: define(a[0]); ty[a[0]] = ('struct', a[1:])
    elif op == 32: define(a[0]); ty[a[0]] = ('ptr', a[1], a[2])
    elif op == 33: define(a[0]); ty[a[0]] = ('fn', a[1], a[2:])
    elif op == 43: define(a[1], a[0]); const[a[1]] = ('n', a[2] | (a[3] << 32 if len(a) > 3 else 0))
    elif op in (41, 42): define(a[1], a[0]); const[a[1]] = ('n', int(op == 41))
    elif op in (46, 1): define(a[1], a[0]); const[a[1]] = ('0',)
    elif op == 44: define(a[1], a[0]); const[a[1]] = ('c', a[2:])
    elif op == 52: define(a[1], a[0]); const[a[1]] = ('op', a[2], a[3:])
    elif op == 59 and f is None: define(a[1], a[0]); var[a[1]] = (a[2], a[3] if len(a) > 3 else None)
    elif op == 54: define(a[1], a[0]); f = dict(id=a[1], ret=a[0], ty=a[3], params=[], blocks=[]); funcs.append(f)
    elif op == 55: define(a[1], a[0]); f['params'].append(a[1])
    elif op == 56: f = None
    elif op == 248: define(a[0]); b = dict(id=a[0], ins=[]); f['blocks'].append(b)
    elif f is not None:
        b['ins'].append((op, a))
        if op not in (62, 64, 249, 250, 251, 253, 254, 255): of[a[1]] = a[0]
    elif op not in (3, 8): die('opcode', op, 'at module scope')
fty = {f['id']: ty[f['ty']] for f in funcs}
for v, (sc, init) in var.items():
    if sc == 5 and init is None and not any(l[0] == v for l in link): die('variable', v, 'has no initialiser')
for i_, n_, kind in link:
    if kind == 1 and i_ not in builtin: die('unresolved import', n_)
if any(c[0] == '?' for c in caps) or exts: print('  ATTENTION', caps, exts)

# ---- as C ---------------------------------------------------------------
decl = []; tn = {}
def size(t):
    k = ty[t]
    if k[0] in ('int', 'float'): return k[1] // 8
    if k[0] == 'ptr': return 8
    if k[0] == 'arr': return size(k[1]) * k[2]
    if k[0] == 'vec': return size(k[1]) * k[2]
    die('size of', k)
def ct(t):
    if t in tn: return tn[t]
    k = ty[t]
    r = {'void': lambda: 'void', 'bool': lambda: 'u8', 'int': lambda: f'u{k[1]}', 'float': lambda: {32:'float'}[k[1]],
         'ptr': lambda: 'char*'}.get(k[0], lambda: None)()
    if r is None:
        r = f'T{t}'
        if k[0] in ('arr', 'vec'): decl.append(f'typedef struct {{ {ct(k[1])} e[{k[2]}]; }} {r};')
        elif k[0] == 'struct': decl.append('typedef struct { ' + ' '.join(f'{ct(m)} m{i};' for i, m in enumerate(k[1])) + f' }} {r};')
        else: die('type', k)
    tn[t] = r; return r
def lit(c):
    t, v = of[c], const[c]; k = ty[t]
    if v[0] == 'n': return f'F(0x{v[1]:x}u)' if k[0] == 'float' else f'({ct(t)})0x{v[1]:x}ull'
    if v[0] == '0': return '0' if k[0] in ('int','bool','float','ptr') else f'({ct(t)}){{0}}'
    if v[0] == 'c': return f'({ct(t)}){{{{' + ','.join(lit(x) if ty[of[x]][0] != 'float' else lit(x) for x in v[1]) + '}}'
    if v[0] == 'op':
        o, args = v[1], v[2]
        if o in (121, 124): return ref(args[0])
        if o in (67, 70): return chain(args[0], args[1:])
        if o == 117: return f'({ct(t)})(u64){ref(args[0])}'
    die('constant', v)
def ref(x):
    if x in const: return '(' + lit(x) + ')'
    if x in var: return f'((char*)&g{x})'
    return f'v{x}'
def chain(base, idx):
    k = ty[of[base]]; 
    if k[0] != 'ptr': die('access chain on', k)
    t = k[2]; e = f'(char*)((u64){ref(base)}'
    for n_, x in enumerate(idx):
        if n_:
            k = ty[t]
            if k[0] not in ('arr', 'vec'): die('chain into', k)
            t = k[1]
        w = ty[of[x]][1]; e += f'+(u64)(i64)(i{w}){ref(x)}*{size(t)}ull'
    return e + ')'
def lanes(t): k = ty[t]; return (k[1], k[2]) if k[0] == 'vec' else (t, 0)
out = []
def function(f):
    bl = f['blocks']; at = {b['id']: i for i, b in enumerate(bl)}
    succ = []
    for b in bl:
        op, a = b['ins'][-1]
        s = {249: lambda: [a[0]], 250: lambda: list(a[1:3]), 251: lambda: None, 253: lambda: [], 254: lambda: [], 255: lambda: []}.get(op, lambda: die('block ends in', op))()
        if op == 251:
            w = 2 if ty[of[a[0]]][1] == 64 else 1
            b['cases'] = [(a[j] | (a[j+1] << 32 if w == 2 else 0), a[j+w]) for j in range(2, len(a), w + 1)]
            s = [a[1]] + [c[1] for c in b['cases']]
        succ.append([at[x] for x in s])
    pred = collections.defaultdict(set)
    for i, s in enumerate(succ):
        for x in s: pred[x].add(i)
    # Dominators, over reverse postorder.
    seen = {0}; order = []; st = [(0, iter(succ[0]))]
    while st:
        n_, it = st[-1]
        for x in it:
            if x not in seen: seen.add(x); st.append((x, iter(succ[x]))); break
        else: order.append(n_); st.pop()
    order.reverse(); num = {n_: i for i, n_ in enumerate(order)}; idom = {0: 0}; again = True
    while again:
        again = False
        for n_ in order[1:]:
            ps = [p for p in pred[n_] if p in idom]; d = ps[0]
            for p in ps[1:]:
                while d != p:
                    while num[p] > num[d]: p = idom[p]
                    while num[d] > num[p]: d = idom[d]
            if idom.get(n_) != d: idom[n_] = d; again = True
    def dom(x, y):
        while num[y] > num[x]: y = idom[y]
        return x == y
    where = {}
    for i, b in enumerate(bl):
        for j, (op, a) in enumerate(b['ins']):
            if op in (62, 64, 249, 250, 251, 253, 254, 255): continue
            if op not in KNOWN: die('opcode', op)
            define(a[1], a[0]); where[a[1]] = (i, j)
    for p in f['params']: where[p] = (0, -1)
    lines = []; locs = []; cur = None
    def use(x):
        if x in const or x in var: return ref(x)
        if x not in where: die('id', x, 'is not a value here')
        i, j = where[x]; ci, cj = cur
        if ci in num and not (j < cj if i == ci else dom(i, ci)): die('id', x, 'does not dominate its use', cur)
        return ref(x)
    def same(*xs):
        if len({of[x] for x in xs}) != 1: die('types differ', [ty[of[x]] for x in xs], cur)
    def go(i, target):
        nonlocal cur
        t = at[target]; cp = []; keep = cur
        for op, a in bl[t]['ins']:
            if op != 245: continue
            inc = dict(zip(a[3::2], a[2::2]))
            if {at[x] for x in inc} != pred[t]: die('phi', a[1], 'and predecessors')
            cur = (i, 1 << 30); x = inc[bl[i]['id']]
            if of[x] != a[0]: die('phi type', a[1])
            cp.append((a[1], use(x)))
        cur = keep
        s = ''.join(f'{ct(of[d])} p{d}={v};' for d, v in cp) + ''.join(f'v{d}=p{d};' for d, v in cp)
        return f'{{{s} goto L{target};}}'
    def lane(t, r, ops, fn):
        e, n_ = lanes(t)
        if not n_: return [f'v{r}={fn(*[use(x) for x in ops])};']
        return [f'v{r}.e[{i}]={fn(*[f"{use(x)}.e[{i}]" for x in ops])};' for i in range(n_)]
    for i, b in enumerate(bl):
        lines.append(f'L{b["id"]}:;')
        for j, (op, a) in enumerate(b['ins']):
            cur = (i, j); L = lines.append
            if op == 249: L(go(i, a[0])); continue
            if op == 250: L(f'if({use(a[0])}) {go(i, a[1])} else {go(i, a[2])}'); continue
            if op == 251:
                L(f'switch({use(a[0])}) {{'); [L(f'case {v}ull: {go(i, t)}') for v, t in b['cases']]; L(f'default: {go(i, a[1])} }}'); continue
            if op == 253: L('return;'); continue
            if op == 254: L(f'return {use(a[0])};'); continue
            if op == 255: L('__builtin_trap();'); continue
            if op == 62:
                pt = ty[of[a[0]]]
                if pt[0] != 'ptr' or pt[2] != of[a[1]]: die('store types', a)
                L(f'{{{ct(of[a[1]])} t={use(a[1])}; memcpy({use(a[0])},&t,sizeof t);}}'); continue
            if op == 64: L(f'memcpy({use(a[0])},{use(a[1])},{use(a[2])});'); continue
            t, r = a[0], a[1]; et, n_ = lanes(t); k = ty[et]; T = ct(et)
            if op == 59: 
                if len(a) > 3: die('initialised local')
                locs.append(f'{ct(ty[t][2])} s{r}; v{r}=(char*)&s{r};' if False else (r, ty[t][2])); locs_decl = 1; continue
            locs.append((r, None))
            if op == 245: continue
            if op == 61:
                if ty[of[a[2]]][2] != t: die('load types', a)
                L(f'memcpy(&v{r},{use(a[2])},sizeof v{r});')
            elif op in BIN:
                same(r, a[2], a[3]); L(' '.join(lane(t, r, a[2:4], lambda x, y: f'({T})((u64){x}{BIN[op]}(u64){y})' if op not in (134,137) else f'({T})({x}{BIN[op]}{y})')))
            elif op == 135: same(r, a[2], a[3]); L(' '.join(lane(t, r, a[2:4], lambda x, y: f'({T})((i{k[1]}){x}/(i{k[1]}){y})')))
            elif op in FBIN: same(r, a[2], a[3]); L(' '.join(lane(t, r, a[2:4], lambda x, y: f'{x}{FBIN[op]}{y}')))
            elif op == 127: L(f'v{r}=-{use(a[2])};')
            elif op in (194, 195, 196):
                m = k[1] - 1; c = {194: lambda x, y: f'({T})({x}>>({y}&{m}))', 195: lambda x, y: f'({T})((i{k[1]}){x}>>({y}&{m}))', 196: lambda x, y: f'({T})((u64){x}<<({y}&{m}))'}[op]
                same(r, a[2]); L(' '.join(lane(t, r, a[2:4], c)))
            elif op in CMP or op in FCMP:
                same(a[2], a[3]); q = ty[lanes(of[a[2]])[0]]
                if op in FCMP:
                    o = FCMP[op]
                    c = (lambda x, y: f'!isunordered({x},{y})&&({x}{o[1:]}{y})') if o[0] == 'O' else (lambda x, y: f'isunordered({x},{y})||({x}{o[1:]}{y})') if o[0] == 'U' else (lambda x, y: f'{x}{o}{y}')
                    if q[0] != 'float': die('float compare of', q)
                else:
                    if q[0] not in ('int', 'ptr'): die('compare of', q)
                    o, sg = CMP[op]; c = lambda x, y: f'(i{q[1]}){x}{o}(i{q[1]}){y}' if sg else f'{x}{o}{y}'
                L(' '.join(lane(t, r, a[2:4], c)))
            elif op in (401, 402): L(f'v{r}={use(a[2])}{"==" if op == 401 else "!="}{use(a[3])};')
            elif op in (164, 165, 166, 167): L(' '.join(lane(t, r, a[2:4], lambda x, y: f'{x}{ {164:"==",165:"!=",166:"|",167:"&"}[op]}{y}')))
            elif op == 168: L(' '.join(lane(t, r, a[2:3], lambda x: f'!{x}')))
            elif op == 169:
                same(r, a[3], a[4])
                L(f'v{r}={use(a[2])}?{use(a[3])}:{use(a[4])};' if ty[of[a[2]]][0] == 'bool' else ' '.join(lane(t, r, a[2:5], lambda c, x, y: f'{c}?{x}:{y}')))
            elif op in (113, 114):
                q = ty[lanes(of[a[2]])[0]]
                if q[0] != 'int' or q == k: die('integer conversion', q, k)
                L(' '.join(lane(t, r, a[2:3], lambda x: f'({T})(i{q[1]}){x}' if op == 114 else f'({T}){x}')))
            elif op in (109, 110):
                s = 'us'[op == 110]; L(f'v{r}=({T})f2{s}({use(a[2])},{k[1]});' + ('' if r in sat else f'CHECK{s}({use(a[2])},{k[1]});'))
            elif op == 111: q = ty[of[a[2]]]; L(f'v{r}=(float)(i{q[1]}){use(a[2])};')
            elif op == 112: L(f'v{r}=(float){use(a[2])};')
            elif op == 117: L(f'v{r}=({T})(u64){use(a[2])};')
            elif op == 205: L(f'v{r}=({T})__builtin_popcountll((u64){use(a[2])});')
            elif op == 120: L(f'v{r}=(char*)(u64){use(a[2])};')
            elif op == 121:
                p, q = ty[of[a[2]]], ty[t]
                if q[1] != 8 or p[1] not in (5, 7) or p[2] != q[2]: die('cast to generic', p, q)
                L(f'v{r}={use(a[2])};')
            elif op == 122:
                p, q = ty[of[a[2]]], ty[t]
                if p[1] != 8 or q[1] != 5 or p[2] != q[2]: die('cast from generic', p, q)
                L(f'v{r}={use(a[2])};')
            elif op == 124:
                p, q = ty[of[a[2]]], ty[t]
                if p[0] == 'ptr' and (q[0] != 'ptr' or p[1] != q[1]): die('bitcast', p, q)
                L(f'v{r}={use(a[2])};' if p[0] == 'ptr' else f'{{{ct(of[a[2]])} t={use(a[2])}; _Static_assert(sizeof t==sizeof v{r},""); memcpy(&v{r},&t,sizeof t);}}')
            elif op in (67, 70):
                if ty[t][1] != ty[of[a[2]]][1]: die('chain changes storage class')
                L(f'v{r}={chain(a[2], a[3:])};'); [use(x) for x in a[2:]]
            elif op == 81:
                k2 = ty[of[a[2]]]; L(f'v{r}={use(a[2])}.' + (f'm{a[3]};' if k2[0] == 'struct' else f'e[{a[3]}];'))
            elif op == 82:
                k2 = ty[of[a[3]]]; L(f'v{r}={use(a[3])}; v{r}.' + (f'm{a[4]}' if k2[0] == 'struct' else f'e[{a[4]}]') + f'={use(a[2])};')
            elif op == 79:
                n1 = lanes(of[a[2]])[1]
                L(' '.join(f'v{r}.e[{q}]=' + ('0' if s == 0xffffffff else f'{use(a[2])}.e[{s}]' if s < n1 else f'{use(a[3])}.e[{s-n1}]') + ';' for q, s in enumerate(a[4:])))
            elif op == 57:
                g = fty[a[2]]
                if [of[x] for x in a[3:]] != list(g[2]) or g[1] != t: die('call types', a)
                L((f'v{r}=' if k[0] != 'void' else '') + f'f{a[2]}({",".join(use(x) for x in a[3:])});')
                if k[0] == 'void': locs.pop()
            elif op in (229, 234, 235, 239):
                if ty[of[a[2]]][1] != 5: die('atomic on memory that is not global')
                if const[a[3]][-1] not in (1, '1') : die('atomic scope', const[a[3]])
                if op == 229 or op == 234 or op == 235: L(f'v{r}={ {229:"__atomic_exchange_n",234:"__atomic_fetch_add",235:"__atomic_fetch_sub"}[op]}((u32*){use(a[2])},{use(a[5])},0);')
                else: L(f'{{u32*q=(u32*){use(a[2])}; u32 n={use(a[5])}, o=__atomic_load_n(q,0); while(!__atomic_compare_exchange_n(q,&o,o>n?o:n,1,0,0)); v{r}=o;}}')
            elif op == 12:
                e = a[3]; extnames[e] += 1; x = a[4:]; w = k[1]
                for y in x: same(r, y)
                fn = X.get(e) or die('extended instruction', e)
                L(' '.join(lane(t, r, x, lambda *z: fn(w, T, *z))))
            else: die('opcode', op)
    ps = ', '.join(f'{ct(of[p])} v{p}' for p in f['params'])
    head = f'static {ct(f["ret"])} f{f["id"]}({ps or "void"})'
    body = [f'{ct(of[r])} v{r};' if m is None else f'{ct(m)} s{r}; char*v{r}=(char*)&s{r}; memset(v{r},0x5a,sizeof s{r});' for r, m in locs]
    return head, body + [f'goto L{bl[0]["id"]};'] + lines
KNOWN = set(BIN) | set(FBIN) | set(CMP) | set(FCMP) | {59,61,205,245,135,127,194,195,196,401,402,164,165,166,167,168,169,109,110,111,112,113,114,117,120,121,122,124,67,70,81,82,79,57,229,234,235,239,12}
mm = lambda o, s: (lambda w, T, x, y: f'(({s}{w}){x}{o}({s}{w}){y}?{x}:{y})')
X = {141: lambda w, T, x: f'(({T})((i{w}){x}<0?-(u64){x}:(u64){x}))',
     151: lambda w, T, x: f'({T})({x}?__builtin_clzll((u64){x})-{64-w}:{w})', 152: lambda w, T, x: f'({T})({x}?__builtin_ctzll((u64){x}):{w})',
     156: mm('>', 'i'), 157: mm('>', 'u'), 158: mm('<', 'i'), 159: mm('<', 'u'),
     144: lambda w, T, x, y: f'({T})(({T})({x}+{y})<{x}?~({T})0:({T})({x}+{y}))', 
     163: lambda w, T, x, y: f'({T})({x}>{y}?{x}-{y}:0)',
     23: lambda w, T, x: f'fabsf({x})', 27: lambda w, T, x, y: f'fmaxf({x},{y})', 28: lambda w, T, x, y: f'fminf({x},{y})'}
# From 1.4 every module variable is listed, before it the inputs and outputs.
need = {v for v in var if version >= '1.4' or ty[of[v]][1] == 1}
for nm, face in entries.values():
    if len(set(face)) != len(face) or set(face) != need: die(nm, 'does not list its variables once each')
fs = [(f, *function(f)) for f in funcs]
print(f'  SPIR-V {version}, ids {len(defs)}/{bound}, {len(funcs)} functions, {len(entries)} kernels, capabilities {" ".join(sorted(caps))}, extensions {exts or "none"}, '
      f'execution modes {dict(modes)}, imports none, extended instructions {dict(extnames)}')
if '--c' in opt:
    pre = ['#include <stdint.h>', '#include <string.h>', '#include <math.h>', '#pragma STDC FP_CONTRACT OFF'] + \
          [f'typedef {"u" if s == "u" else ""}int{w}_t {s}{w};' for s in 'ui' for w in (8, 16, 32, 64)] + ['''
static inline float F(u32 b){float f;memcpy(&f,&b,4);return f;}
static inline i64 f2s(float x,int w){double lo=-ldexp(1,w-1),hi=ldexp(1,w-1)-1;return x!=x?0:x<=lo?(i64)lo:x>=hi?(i64)(((u64)1<<(w-1))-1):(i64)x;}
static inline u64 f2u(float x,int w){double hi=ldexp(1,w)-1;return !(x>0)?0:x>=hi?(w==64?~0ull:(1ull<<w)-1):(u64)x;}
#define CHECKs(x,w) ((void)0)
#define CHECKu(x,w) ((void)0)
extern _Thread_local uint64_t spv_gid[3];''']
    gl = []
    for v, (sc, init) in var.items():
        t = ty[of[v]][2]
        if v in builtin:
            if builtin[v] != 28: die('built-in', builtin[v])
            gl.append(f'#define g{v} spv_gid'); continue
        k = ty[t]
        def flat(c):
            if const[c][0] == 'c': return '{{' + ','.join(flat(x) for x in const[c][1]) + '}}'
            if const[c][0] == '0': return '0' if ty[of[c]][0] in ('int', 'float') else '{{0}}'
            if ty[of[c]][0] == 'float': return repr(struct.unpack('<f', struct.pack('<I', const[c][1]))[0])
            return str(const[c][1]) + 'u'
        gl.append(f'static const {ct(t)} __attribute__((aligned(16))) g{v} = {flat(init)};')
    prot = [h + ';' for _, h, _ in fs]; body = []
    for f, h, l in fs: body += [h + ' {'] + l + ['}']
    s = opt['--set']
    tab = []
    for f, _, _ in fs:
        if f['id'] in entries: tab.append(f'{{"{entries[f["id"]][0]}", "{s}", f{f["id"]}}},')
    if len(tab) != len(entries): die('entry points without a body')
    open(opt['--c'], 'w').write('\n'.join(pre + decl + gl + prot + body +
        ['typedef struct { const char*name,*set; void(*fn)(char*,u32,u32); } Lifted;', f'const Lifted lifted_{s}[] = {{', *tab, '{0,0,0}};']))
