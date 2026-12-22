"""Additional integer adapters; logical results come from independent test references."""
from tests.harness import autocase_profiles
from tests.harness.case import source
from tests.refs import integer, warp

OPS = {'VIADD', 'IADD', 'R2UR', 'VABSDIFF4', 'UVIMNMX', 'UI2IP', 'I2I', 'MOV64IUR'}
FAMILIES = {op: 'int_simd' if op in ('UVIMNMX', 'VABSDIFF4') else 'conversions' if op in ('UI2IP', 'I2I') else 'int_alu' for op in OPS}


def generate(c, k, form, profiles):
    from tests.harness import autocases
    op = k.mnemonic
    if profiles != autocase_profiles.names(op, k.name, form):
        raise autocases.Unsupported('incompatible additional integer profiles')
    if op == 'R2UR':
        if k.name != 'r2ur__noOR' or form:
            raise autocases.Unsupported('R2UR OR/fill/broadcast rows remain unresolved')
        return r2ur(c, k, form)
    if op == 'VABSDIFF4':
        if set(form) - {'fmt', 'red'} or form.get('fmt') not in ('U8', 'S8') or form.get('red') not in ('ACC', 'SIMD_MRG'):
            raise autocases.Unsupported('unsupported byte-difference format/reduction')
        for j, (a, b, acc, _, _) in enumerate(v for profile in profiles for v in autocase_profiles.vectors(profile)):
            s = autocases.Inputs(c, k, form)
            s.operand(('Ra',), a, 4)
            s.operand(('Rb', 'Sb', 'URb'), b, 6)
            s.operand(('Rc', 'Sc', 'URc'), acc, 8)
            result = integer.vabsdiff4(a, b, acc, form['fmt'] == 'S8', form['red'])
            s.add({s.output(('Rd',), (4, 6, 8, 2)[j % 4]): result}, form)
        return c
    if op == 'I2I':
        if set(form) - {'dstfmt', 'srcfmt', 'SAT'}:
            raise autocases.Unsupported('unhandled integer narrowing modifiers')
        dst = form.get('dstfmt')
        if dst not in ('U8', 'S8', 'U16', 'S16') or form.get('srcfmt', 'S32') != 'S32' or form.get('SAT', 'SAT') != 'SAT':
            raise autocases.Unsupported('unsupported integer narrowing format')
        for j, value in enumerate(autocase_profiles.values('integer_narrowing')):
            s = autocases.Inputs(c, k, form)
            s.operand(('Rb', 'Sb', 'URb'), value & 0xffffffff, 2)
            result = integer.i2i(value, int(dst[1:]), dst.startswith('S'))
            s.add({s.output(('Rd',), 2 if j % 3 == 0 else 8): result}, form)
        return c
    if op == 'MOV64IUR':
        if form: raise autocases.Unsupported('unhandled pair move modifiers')
        for j, value in enumerate(autocase_profiles.values('move64')):
            s = autocases.Inputs(c, k, form)
            s.operand(('Sb', 'URb'), value, 4, size=8)
            rd = 4 if j & 1 else 2
            out = s.output(('Rd',), rd)
            result = integer.mov(value, 64)
            s.add({out: result & 0xffffffff, 'R'+str(rd+1): result >> 32}, form)
        return c
    if op == 'UI2IP':
        return pack(c, k, form)
    bname = source(k, 'Sb', 'Rb', 'URb')
    if op == 'IADD' and k.name in ('iadd_64_noimm__RRR_RRR', 'iadd_64_noimm__RUR_RUR', 'iadd_64_imm__RsIR_RIR'):
        if set(form) - {'size', 'Ra@negate', bname+'@negate'}:
            raise autocases.Unsupported('unhandled wide add modifiers')
        for a,b,_,_,_ in autocase_profiles.vectors('iadd64_edges'):
            for rd in (2,4,6):
                s = autocases.Inputs(c,k,form)
                s.operand(('Ra',),a,4,size=8)
                if bname == 'Sb':
                    b = integer.sext(b & 0xffffffff, 32)
                    s.fields['Sb'] = b
                else: s.operand((bname,),b,6,size=8)
                result = integer.iadd64(a,b,form.get('Ra@negate')=='set',form.get(bname+'@negate')=='set')
                dest = s.output(('Rd',),rd)
                s.add({dest:result & 0xffffffff,'R'+str(rd+1):result >> 32},form)
        return c
    if op in ('VIADD', 'IADD'):
        allowed = {'fmt', 'isat', 'Ra@negate', bname+'@negate'}
        if set(form)-allowed: raise autocases.Unsupported('unhandled integer add modifiers')
        if form.get('fmt', '32') not in ('32', 'U32', 'S32') or form.get('isat', 'noisat') != 'noisat':
            raise autocases.Unsupported('packed and saturating VIADD remain unresolved')
        if op == 'IADD' and not k.name.startswith(('iadd_noimm__', 'iadd_imm__')):
            raise autocases.Unsupported('IADD extended/wide rows remain unresolved')
    else:
        if set(form)-{'fmt', 'relu', 'UPp@not'}:
            raise autocases.Unsupported('unhandled uniform min/max modifiers')
        if form.get('fmt') not in ('U32','S32','U16x2','S16x2','U8x4','S8x4'):
            raise autocases.Unsupported('unsupported uniform min/max format')
        if form.get('relu') not in ('norelu', 'RELU'):
            raise autocases.Unsupported('unknown uniform min/max RELU')
        if form.get('relu') == 'RELU' and form['fmt'].startswith('U'):
            raise autocases.Unsupported('unsigned RELU remains unresolved')
    vectors = (v for profile in profiles for v in autocase_profiles.vectors(profile))
    for j, (a, b, _, pred, _) in enumerate(vectors):
        s = autocases.Inputs(c, k, form)
        s.operand(('Ra', 'URa'), a, 4)
        s.operand((bname,), b, 6)
        if op in ('VIADD', 'IADD'):
            result = integer.iadd3(a, b, 0, (form.get('Ra@negate')=='set',
                                          form.get(bname+'@negate')=='set', False))[0]
        else:
            s.predicate(('UPp',), pred, 0)
            effective = pred ^ (form.get('UPp@not') == 'set')
            width = 16 if '16' in form['fmt'] else 8 if '8' in form['fmt'] else 32
            result = integer.vminmax((a,b), width, form['fmt'].startswith('S'),
                                    effective, form['relu']=='RELU')
        dest = s.output(('Rd', 'URd'), (4,6,2)[j % 3])
        s.add({dest: result}, form)
    return c


def pack(c, k, form):
    from tests.harness import autocases
    allowed = {'dstfmt', 'satrelu', 'extract_limited'}
    if set(form)-allowed: raise autocases.Unsupported('unhandled uniform integer pack modifiers')
    dst = form.get('dstfmt')
    if dst not in ('S2','U2','S4','U4','S8','U8','S16','U16'):
        raise autocases.Unsupported('unknown uniform integer pack format')
    mode = form.get('satrelu')
    if mode not in ('nosatrelu_ui2ip', 'SAT', 'RELU'):
        raise autocases.Unsupported('reserved uniform integer pack saturation')
    extract = form.get('extract_limited')
    if extract not in ('H0','H1','24','28'):
        raise autocases.Unsupported('unknown uniform integer pack extraction')
    # SATRELU_ui2ip assigns both SATRELU and RELU to code 2: RELU is a
    # spelling alias for saturation plus rectification (MD _04_REGISTERS).
    spec = autocase_profiles.PROFILES['packed_conversion_forms']
    words = spec['integers']
    width = int(dst[1:])
    for j,a in enumerate(words):
        b = words[(j+3)%len(words)]
        preserved = (spec['preserved']+j*0x10203)&0xffffffff
        s = autocases.Inputs(c,k,form)
        s.operand(('URa',),a,4)
        s.operand(('Sb','URb'),b,6)
        s.operand(('URc',),preserved,8)
        result = integer.i2ip(integer.sext(a,32), integer.sext(b,32), preserved,
                              width,dst.startswith('S'),mode in ('SAT','RELU'),mode=='RELU',extract)
        s.add({s.output(('URd',),(4,6,8,2)[j%4]):result},form)
    return c


def r2ur(c, k, form):
    from tests.harness.autocases import Inputs
    full, sparse = 0xffffffff, 0x80008
    distinct = list(range(32))
    mixed = [0x80000000 if lane in (0, 3, 19) else 0xffffffff for lane in range(32)]
    for value in autocase_profiles.values('move32'):
        s = Inputs(c, k, form)
        s.operand(('Ra',), value, 2)
        s.fields['Pu'] = 'PT'
        s.add({s.output(('URd',), 8): integer.mov(value)}, form)
    for values, active, lane, guard, ud, pu, ra in (
        ([7] * 32, full, 5, None, 8, 0, 2),
        (distinct, full, 31, None, 8, 0, 2),
        (mixed, full, 3, None, 'URZ', 0, 2),
        (mixed, full, 31, None, 'URZ', 0, 2),
        (mixed, sparse, 19, None, 8, 0, 2),
        (distinct, sparse, 19, None, 8, 'PT', 2),
        (distinct, 1 << 31, 31, None, 8, 0, 2),
        (distinct, full, 3, (sparse, False), 8, 1, 2),
        (distinct, full, 19, (sparse, True), 8, 1, 2),
        (distinct, full, 3, (0, False), 8, 0, 2),
        ([0] * 32, sparse, 19, None, 8, 0, 'RZ'),
        (distinct, sparse, 19, None, 'URZ', 'PT', 2),
    ):
        s = Inputs(c, k, form)
        s.fields.update(Ra=ra, Pu=pu, URd=ud)
        s.registers.update(P0=1, UR8=0x76543210)
        if ra != 'RZ': s.registers['R2'] = values[lane]
        active, hardware, taken = warp_inputs(s, lane, active, guard)
        result, predicates = (0, [0] * 32) if c.discovery or not taken else warp.r2ur(values, active)
        out_p, out_ur = predicate_output(pu), 'URZ' if ud == 'URZ' else 'UR8'
        expected = {out_ur: 0 if ud == 'URZ' else result if taken else s.registers[out_ur],
                    out_p: 1 if pu == 'PT' else predicates[lane] if taken else s.registers[out_p]}
        s.add(expected, form, context={'warp': dict(lane=lane, active=active, values=values)}, hardware=hardware)
    return c


def predicate_output(index):
    return 'PT' if index == 'PT' else f'P{index}'


def warp_inputs(s, lane, active, guard):
    hardware = {'adapter': 'warp', 'active': active}
    if guard is None: return active, hardware, True
    mask, invert = guard
    raw = mask ^ (0xffffffff if invert else 0)
    hardware['guard_predicates'] = raw
    s.fields.update(Pg=1, **{'Pg@not': int(invert)})
    s.registers['P1'] = raw >> lane & 1
    return active & mask, hardware, bool(mask >> lane & 1)
