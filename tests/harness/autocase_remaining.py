"""Memory, collective and environment-contract profiles for the remaining modeled operations.

MUFU scalar profiles use the independently formulated SM89 fixed-point reference.
Synchronization profiles verify environment events, not a simulated multithread scheduler.
"""
from tests.refs import warp, memory, mufu
from tests.harness import autocase_profiles

MEMORY = set('LD LDG LDL LDS ST STG STL STS'.split())
WARP = set('ELECT MATCH REDUX SHFL VOTE VOTEU'.split())
SYNC = set('BAR BMOV BREAK BSSY BSYNC WARPSYNC'.split())
OPS = MEMORY | WARP | SYNC | {'MUFU'}
FAMILIES = {op:'memory' if op in MEMORY else 'threads' if op in WARP else 'control' for op in OPS}
FAMILIES['MUFU'] = 'mufu'


def blocked_reason(op, cls, form):
    if op != 'MUFU': return None
    match form.get('mufuop', form.get('op')), cls.startswith('mufu__'), form.get('fmt', form.get('width', 'F16')):
        case ('SIN' | 'COS' | 'TANH'), True, _: return None
        case ('RCP' | 'RSQ' | 'RCP64H' | 'RSQ64H' | 'EX2' | 'SQRT'), True, _: return None
        case ('RCP' | 'RSQ' | 'EX2' | 'SQRT'), False, 'F16' if cls.startswith('mufu_fp16__'): return None
        case _: return 'MUFU numerical approximation oracle unavailable; generated error contracts are not value coverage'


def generate(c,k,form,profiles):
    from tests.harness.autocases import Unsupported
    if k.mnemonic == 'MUFU' and not blocked_reason('MUFU', k.name, form):
        match profiles:
            case ['mufu_sincos']: return trigonometric(c, k, form)
            case ['mufu_reciprocal' | 'mufu_root_exp' | 'mufu_tanh']: return scalar(c, k, form, profiles[0])
            case _: raise Unsupported('incompatible MUFU profile')
    if profiles != ['remaining_forms']: raise Unsupported('incompatible remaining-operation profile')
    if k.mnemonic in MEMORY: return access(c,k,form)
    if k.name == 'elect_Pp_': return elect_predicate(c, k, form)
    if k.mnemonic in WARP: return collective(c,k,form)
    return environment(c,k,form)


def trigonometric(c, k, form):
    from tests.harness.autocases import Inputs, Unsupported
    from tests.harness.case import source
    src = source(k, 'Rb', 'Sb', 'URb')
    if src is None or set(form) - {'mufuop', 'op', src+'@absolute', src+'@negate'}:
        raise Unsupported('unhandled MUFU source/modifiers')
    for index, value in enumerate(autocase_profiles.PROFILES['mufu_sincos']['words']):
        s = Inputs(c, k, form)
        if k.operand_types[src].type == 'F64Imm':
            # convertFloatType chooses the encoded F32 bits for SIN/COS.
            s.fields[src] = value
        else:
            s.operand((src,), value, 2)
        result = mufu.sincos(value, form.get('mufuop', form.get('op')),
            form.get(src+'@absolute') == 'set', form.get(src+'@negate') == 'set')
        s.add({s.output(('Rd',), 2 if index % 3 == 0 else 8): result}, form)
    return c


def scalar(c, k, form, profile):
    from tests.harness.autocases import Inputs, Unsupported
    from tests.harness.case import source
    src = source(k, 'Rb', 'Sb', 'URb')
    op = form.get('mufuop', form.get('op'))
    fmt = '64H' if op.endswith('64H') else 'F32' if k.name.startswith('mufu__') else form.get('fmt', form.get('width', 'F16'))
    if src is None or fmt not in ('F32', '64H', 'F16'): raise Unsupported('unresolved MUFU precision')
    if k.name.startswith('mufu_fp16_simd'): raise Unsupported('SIMD MUFU packing remains unresolved')
    spec = autocase_profiles.PROFILES[profile]
    values = c.input_profile.values if c.input_profile else spec[{'F16': 'halves', '64H': 'high_words', 'F32': 'words'}[fmt]]
    for index, value in enumerate(values):
        s = Inputs(c, k, form)
        immediate = k.operand_types[src].type in ('F16Imm', 'F32Imm', 'F64Imm')
        selected = int(form.get('extract', 'H0')[1])
        physical = value
        if fmt == 'F16' and not immediate:
            physical = value << 16 | 0x7e01 if selected else value | 0xfc01 << 16
        match k.operand_types[src].type:
            case 'F16Imm' | 'F32Imm' | 'F64Imm': s.fields[src] = value
            case _: s.operand((src,), physical, 2)
        sign = 0x8000 if fmt == 'F16' else 0x80000000
        modified = value & ~sign if form.get(src+'@absolute') == 'set' else value
        if form.get(src+'@negate') == 'set': modified ^= sign
        dest = c.input_profile.destination if c.input_profile else 2 if index % 3 == 0 else 8
        output = s.output(('Rd',), dest)
        # Discovery must never consult a prospective reference.
        match c.discovery, fmt, profile:
            case True, _, _: expected = {output: 0}
            case _, 'F16', _: expected = {output: mufu.half_outputs(op)[modified]}
            case _, _, 'mufu_tanh': expected = {output: mufu.tanh_words()[modified]}
            case _, _, 'mufu_root_exp': expected = {output: mufu.root_exp(modified, op)}
            case _: expected = {output: mufu.reciprocal(modified, op, fmt)}
        if not c.discovery: expected['__mufu'] = dict(op=op, fmt=fmt, accuracy='exact')
        if not immediate and k.operand_types[src].type == 'Register': s.registers['R3'] = 0xdeadbeef
        s.add(expected, form)
        if not c.discovery and index == 0:
            original = s.registers
            s.fields['Pg'] = 0
            s.registers = dict(original, P0=0, **{output: 0x13579bdf})
            s.add({output: 0x13579bdf}, form)
            s.fields.pop('Pg')
            s.registers = original
            s.fields['Rd'] = 255
            s.add({'R255': 0}, form)
    return c


def environment(c,k,form):
    from tests.harness.autocases import Inputs
    spec=autocase_profiles.PROFILES['remaining_forms']
    for index,value in enumerate(spec['words']):
        s=Inputs(c,k,form)
        # Physical register/constant placement is independent of the environment response.
        for n,t in k.operand_types.items():
            if n in form or n=='Pg' or n.endswith(('_bank','_addr','_offset')): continue
            if t.type in ('Register','UniformRegister','SImm','UImm','RSImm','F16Imm','F32Imm','F64Imm','C','CX'):
                if t.type in ('RSImm','F16Imm','F32Imm','F64Imm'): s.fields[n]=0
                else: s.operand((n,), value if t.type not in ('SImm','UImm') else index*4, 2 if n!='Rd' else 8)
        if 'Pp' in k.operand_types: s.predicate(('Pp',),index%2,1)
        reduction = k.mnemonic == 'BAR' and k.name.startswith('bar__RED')
        active=True if reduction else (index%2) ^ (form.get('Pp@not')=='set') if 'Pp' in k.operand_types else True
        expected={};context={}
        if k.mnemonic=='MUFU': expected={'error':'MUFU approximation'}
        else:
            handler=True
            if 'Rd' in k.operand_types:
                # BMOV's read: the environment's value for the state's encoding.
                handler={str(c.md.enums[k.operand_types['cbu_state'].type][form.get('cbu_state','B0')]):value}
                expected[s.output(('Rd',),8)]=value if active else 0
                s.registers['R8']=0
            context={'synchronization':{k.mnemonic.lower():handler}}
            expected['__events']=int(bool(active))
            expected['__userops'] = ['sass_prim_' + name if name in ('lane', 'active') else 'sass_ordered_' + name
                                    for name in synchronization_effects(k, form, s.fields)]
        s.add(expected,form,context=context,hardware={'skip':'environment synchronization contract or unresolved MUFU approximation'})
    return c


def synchronization_effects(k, form, fields):
    deferred = 'defer_blocking' in k.operand_types
    match k.mnemonic:
        case 'BAR':
            mode = form['barmode']
            if mode in ('ARV', 'SYNC', 'RED') and not {'Rb', 'Rc'} <= k.operand_types.keys():
                count = 'Sc' if 'Sc' in k.operand_types else 'Rc'
                arrivals = ['implicit', 'counted'] if count == 'Rc' else ['implicit' if fields.get(count, 0) == 0 else 'counted']
                return ['block_barrier_arrive_' + name for name in arrivals] + (
                    [] if mode == 'ARV' else ['block_barrier_defer' if deferred else 'block_barrier_wait_ready']
                ) + ['block_barrier_release_ticket']
            match mode:
                case 'ARV': name = 'packed_arrive'
                case 'SYNC': name = 'packed_defer' if deferred else 'packed_wait'
                case 'RED': name = 'packed_reduce_defer' if deferred else 'packed_reduce'
                case 'SYNCALL': name = 'all_defer' if deferred else 'all'
                case 'SCAN': name = 'scan'
                case _: raise ValueError(mode)
            return ['barrier_' + name + '_ack']
        case 'WARPSYNC':
            if k.name in ('warpsync__RIR', 'warpsync__RRR', 'warpsync__RUR'):
                exclusive = 'EXCLUSIVE' in (form.get('ex'), form.get('div'))
                return ['warp_sync_arrive_exclusive' if exclusive else 'warp_sync_arrive',
                        'warp_sync_wait', 'warp_sync_release_ticket']
            if 'sImm' not in k.operand_types: return ['warp_mask_ack']
            name = ('relative_' if 'rel' in k.operand_types else 'collective_') + ('all' if 'all' in k.operand_types else 'mask')
            return ['warp_' + name + '_ack']
        case 'BSSY' | 'BSYNC':
            mode = form.get('reliability')
            suffix = '_' + mode.lower() if mode else ''
            if k.mnemonic == 'BSSY':
                return ['cooperative_context', 'lane', 'active', 'barrier_eligible_lanes', 'warp_capture_predicate',
                        'snapshot_ballot', 'snapshot_release', 'convergence_enter' + suffix,
                        'convergence_ack_enter_mode' if mode else 'convergence_ack_enter']
            return ['cooperative_context', 'convergence_arrive' + suffix,
                    'convergence_wait', 'convergence_release_ticket',
                    'convergence_ack_wait_mode' if mode else 'convergence_ack_wait']
        case 'BREAK': return ['convergence_break']
        case 'BMOV':
            match k.name:
                case 'bmov_clear__Rd': name = 'state_read_clear' if form['clear'] == 'CLEAR' else 'state_read'
                case 'bmov_clear_barrier_': name = 'barrier_copy'
                case 'bmov_clear_bd__Bd': name = 'state_import'
                case name if name.startswith('bmov_dst64__'): name = 'exit_pc_write'
                case _: name = 'barrier_write' if 'barReg' in k.operand_types else 'state_write'
            return ['convergence_' + name]
        case _: raise ValueError(k.mnemonic)


def elect_predicate(c, k, form):
    from tests.harness.autocases import Inputs, Unsupported
    from tests.harness.autocase_integer_extra import predicate_output, warp_inputs
    if form.get('ignoreKill') != 'noignore_kill': raise Unsupported('ELECT.IGNOREKILL remains unresolved')
    invert = form.get('Pp@not') == 'set'
    full, sparse = 0xffffffff, 0x80008
    for members, active, lane, guard, pu, ud, pp in (
        (full, full, 0, None, 0, 8, 'PT'),
        (full, full, 31, None, 0, 'URZ', 'PT'),
        (sparse, full, 0, None, 0, 8, 2),
        (sparse, full, 3, None, 2, 8, 2),
        (sparse, full, 19, None, 2, 8, 2),
        (sparse | 1, sparse, 19, None, 'PT', 8, 2),
        (1, sparse, 19, None, 0, 8, 2),
        (1 << 31, full, 31, None, 0, 8, 2),
        (sparse | 1, full, 19, (sparse, False), 1, 8, 2),
        (sparse | 1, full, 3, (sparse, True), 1, 8, 2),
        (full, full, 3, (0, False), 0, 8, 'PT'),
        (sparse, sparse, 19, None, 'PT', 'URZ', 2),
    ):
        raw = full if pp == 'PT' else members ^ (full if invert else 0)
        predicates = [raw >> lane & 1 for lane in range(32)]
        s = Inputs(c, k, form)
        s.fields.update(Pp=pp, Pu=pu, URd=ud)
        s.registers.update(P0=1, UR8=0x76543210)
        if pp != 'PT': s.registers['P2'] = predicates[lane]
        active, hardware, taken = warp_inputs(s, lane, active, guard)
        leader, flags = (0, [0] * 32) if c.discovery or not taken else warp.elect_predicate(predicates, active, invert)
        out_p, out_ur = predicate_output(pu), 'URZ' if ud == 'URZ' else 'UR8'
        expected = {out_ur: 0 if ud == 'URZ' else leader if taken else s.registers[out_ur],
                    out_p: 1 if pu == 'PT' else flags[lane] if taken else s.registers[out_p]}
        s.add(expected, form, context={'warp': dict(lane=lane, active=active, predicates=predicates)}, hardware=hardware)
    return c


def collective(c,k,form):
    from tests.harness.autocases import Inputs, Unsupported
    for index,mask in enumerate((0xffffffff,0x0000ffff,0xaaaaaaaa)):
        lane=(0,3,5)[index]
        values=[(i%3 if index==0 else (0x80000000+i if i%2 else 0x7fffffff-i) if index==1 else 7) for i in range(32)]
        predicates=[int(i%3==0) if index==0 else int(index==1) for i in range(32)]
        context={'warp':dict(lane=lane,active=mask,values=values,predicates=predicates)}
        s=Inputs(c,k,form);expected={};op=k.mnemonic
        if op in ('VOTE','VOTEU'):
            s.predicate(('Pp',),predicates[lane],1)
            ps=[p ^ (form.get('Pp@not')=='set') for p in predicates]
            ballot,any_,all_=warp.vote_members(ps,[i for i in range(32) if mask>>i&1])
            result={'ANY':any_,'ALL':all_,'EQ':any_==all_}[form['voteop']]
            expected[s.output(('Rd','URd'),8)]=ballot
            expected[s.output(('Pu','UPu'),0)]=int(result)
        elif op=='REDUX':
            s.operand(('Ra',),values[lane],2)
            expected[s.output(('URd','Rd'),8)]=warp.redux('add' if form['op']=='SUM' else form['op'].lower(),[v for i,v in enumerate(values) if mask>>i&1],form.get('sz')=='S32')
        elif op=='MATCH':
            if form.get('sz')=='U64':
                values=[v | ((i%2)<<32) for i,v in enumerate(values)]
                context['warp']['values']=values
            s.operand(('Ra',),values[lane],2,size=8 if form.get('sz')=='U64' else 4)
            selected=[v for i,v in enumerate(values) if mask>>i&1]
            equal=sum(1<<i for i,v in enumerate(values) if mask>>i&1 and v==values[lane])
            if form['op']=='ANY':result=equal
            else:
                _,ok=warp.match_all(selected);result=mask if ok else 0
                expected[s.output(('Pu',),0)]=ok
            expected[s.output(('Rd',),8)]=result
        elif op=='ELECT':
            member=mask if index!=1 else 0xfff0
            if 'URa' in k.operand_types: s.operand(('URa',),member,4)
            else: raise Unsupported('ELECT predicate member selection remains unresolved')
            effective=(~member & 0xffffffff) if form.get('URa@invert')=='set' else member
            leader,flags=warp.elect(mask & effective)
            if leader<0: raise Unsupported('ELECT profile has no active member')
            expected[s.output(('URd',),8)]=leader
            expected[s.output(('Pu',),0)]=flags[lane]
        else:
            b=(5,35,41)[index];control=(31,0,0x181f)[index]
            s.operand(('Ra',),values[lane],2)
            if 'Sb' in k.operand_types: b &= 31
            s.operand(('Rb','Sb'),b,4);s.operand(('Rc','Sc'),control,6)
            result,ok=warp.shfl(form['shflmd'].lower(),values,[b]*32,[control]*32)[lane]
            # Use distinguishable lane ids to identify the chosen source, then apply the active mask.
            target,_=warp.shfl(form['shflmd'].lower(),list(range(32)),[b]*32,[control]*32)[lane]
            if ok and not mask>>target&1: result=0
            expected[s.output(('Rd',),8)]=result
            expected[s.output(('Pu',),0)]=ok
        s.add(expected,form,context=context,hardware={'adapter':'warp'})
    return c


def access(c,k,form):
    from tests.harness.autocases import Inputs,Unsupported
    widths={'U8':1,'S8':1,'U16':2,'S16':2,'32':4,'64':8,'128':16}
    if c.arch == 'SM75' and k.mnemonic == 'LDG': widths['U.128'] = 16
    if k.mnemonic=='LDS':widths|={'U':4,**{'U.'+n:v for n,v in widths.items()}}
    dual = k.name in ('ldg_256_memdesc__Ra64', 'stg_256_memdesc__Ra64')
    label = '256' if dual else form.get('sz')
    if dual: widths[label] = 32
    if label not in widths: raise Unsupported('unknown memory access width')
    if form.get('ad','IA')!='IA': raise Unsupported('unresolved memory addressing selector')
    if any(str(v).startswith('INVALID') for v in form.values()):
        raise Unsupported('reserved memory control')
    if not dual and {'Rd2','Rb2'}.intersection(k.operand_types):
        raise Unsupported('unresolved dual memory registers')
    size=widths[label];load=k.mnemonic.startswith('LD')
    masks = (0xff, 0x55, 0x8b, 0x0a, 0xb0, 0, 0x81, 0xff, 0x55)
    inputs = masks if dual else autocase_profiles.PROFILES['remaining_forms']['words']
    for sample,value in enumerate(inputs):
        index = sample % 3
        if size > 4:
            value = autocase_profiles.PROFILES['remaining_forms']['wide_words'][index] & ((1 << (size * 8)) - 1)
        if dual:
            mask = masks[sample]
            value = int.from_bytes(bytes(range(32)), 'little')
        s=Inputs(c,k,form);base=0x100;offset=(-16,0,16)[index] * (2 if dual else 1)
        explicit32 = 'input_reg_sz_32_dist' in k.operand_types
        if explicit32 and form.get('e') == 'E': base = (0x100, 0xfffffff0, 0x10)[index]
        stride={'X1':1,'X4':4,'X8':8,'X16':16}[form.get('stride','X1')]
        ra = 4 if load and size >= 16 else 2
        if k.operand_types['Ra'].type=='ZeroRegister':s.fields['Ra']='RZ';base=0;offset=16*(index+1)
        else:
            s.fields['Ra']=ra
            s.registers.update({f'R{ra}':base,f'R{ra+1}':0xdeadbeef if explicit32 else 0})
        uniform=0
        for n in ('Ra_URb','Ra_URc'):
            if n in k.operand_types:
                s.fields[n]=4
                uniform=0 if 'memoryDescriptor' in k.operand_types else 0x40
                if explicit32 and form.get('e') == 'E' and 'memoryDescriptor' not in k.operand_types: uniform += 1 << 32
                s.registers.update(UR4=uniform & 0xffffffff,UR5=uniform >> 32)
        for n in ('Ra_offset','Sa_offset'):
            if n in k.operand_types:s.fields[n]=offset
        address=memory.uniform_address(base, 32 if explicit32 else 64, uniform, offset, stride)
        space={'LD':'ram','LDG':'ram','ST':'ram','LDL':'localmem','STL':'localmem','LDS':'shared','STS':'shared','STG':'ram'}[k.mnemonic]
        # Generic profiles explicitly choose global memory, with both windows disjoint.
        if k.mnemonic in ('LD','ST'):
            s.registers.update(SR_SWINLO=0x10000,SR_SWINHI=0,SR_SWINSZ=0x100,SR_LWINLO=0x20000,SR_LWINHI=0,SR_LWINSZ=0x100)
            assert memory.generic(address,(0x10000,0x100),(0x20000,0x100))==(space,address)
        data=(value & ((1<<(size*8))-1)).to_bytes(size,'little')
        expected={};extras={}
        if load:
            s.memory.append(dict(space=space,address=address,hex=data.hex()))
            result=memory.constant(data,label.removeprefix('U.').startswith('S'))
            dest=ra if index==1 else 8
            if dual:
                s.fields.update(Rd=dest if mask & 15 else 255, Rd2=dest+4 if mask >> 4 else 255, word_mask=mask)
                expected = memory.packed_load(data, mask, (dest, dest+4))
            else:
                expected[s.output(('Rd',),dest)]=result&0xffffffff
                for j in range(1,max(1,size//4)):expected['R'+str(dest+j)]=result>>(32*j)&0xffffffff
            if 'Pnz' in k.operand_types:
                pred=int(sample != 6) if dual else index%2;s.predicate(('Pnz',),pred,1)
                expected['P1']=pred
                if not (pred ^ (form.get('Pnz@not')=='set')):
                    for n in list(expected):
                        if n.startswith('R'):expected[n]=0
            if k.mnemonic=='LDG' and 'Pu' in k.operand_types:
                # A distinct old true output, plus Pu/Pnz aliasing on an issued load.
                pu=1 if index==1 and 'Pnz' in k.operand_types else 0
                s.predicate(('Pu',),1,pu)
                expected[s.output(('Pu',),pu)]=memory.load_predicate(1)
                if index==2:
                    s.fields['Pg']=2;s.registers['P2']=0;expected['P2']=0
                    for n in list(expected):
                        if n.startswith('R'):s.registers[n]=expected[n]=0xdeadbeef
                    expected[f'P{pu}']=memory.load_predicate(1,False)
        elif dual:
            zero = sample == 7
            s.fields.update(Rb=8 if mask & 15 and not zero else 255, Rb2=12 if mask >> 4 and not zero else 255, word_mask=mask)
            s.registers.update({f'R{j}':j for j in range(8,16)})
            s.memory.append(dict(space=space,address=address,hex='ff'*size))
            halves = ((0,)*4,)*2 if zero else (range(8,12), range(12,16))
            expected['__memory'] = memory.packed_store(bytes([255])*size, mask, halves)
            extras['observe_memory']=[dict(space=space,address=address,size=size)]
        else:
            s.operand(('Rb',),value,4 if size==16 else 6,size=size)
            if size == 16:
                s.registers.update({f'R{s.fields["Rb"]+j}': value >> (32*j) & 0xffffffff for j in range(4)})
            expected['__memory']=data.hex()
            extras['observe_memory']=[dict(space=space,address=address,size=size)]
        if dual and sample == 8:
            s.fields['Pg'] = 2
            s.registers['P2'] = 0
            if load:
                for n in expected:
                    if n.startswith('R'): s.registers[n] = expected[n] = 0xdeadbeef
            else:
                expected['__memory'] = 'ff' * size
        # Exact named runtime effects are legitimate native memory operations.
        effects=['sass_memory_order']+(['sass_memory_descriptor'] if 'memoryDescriptor' in k.operand_types else [])
        expected['__events']=1
        expected['__event_values'] = memory_event(c, k, form)
        if s.fields.get('Pg')==2:
            expected['__events']=0;expected['__event_values']=[]
        # Generic window routing contains branches; value and event checks cover that native form.
        expected['__max_ops']=dict(count=128,userops=effects)
        if dual or k.mnemonic in ('LD','ST') or 'Pnz' in k.operand_types or s.fields.get('Pg')==2:
            expected['__max_ops']['branches']=True
        s.add(expected,form,hardware={'adapter':'memory'},**extras)
    return c


def memory_event(c, k, form):
    """The documented ordering-event ABI, from the test inputs, not lifted semantics."""
    controls = []
    for name in ('sem', 'sco', 'cop', 'cop2', 'private'):
        if name not in k.operand_types: continue
        atom = k.operand_types[name]
        label = form.get(name, atom.default)
        controls.append(c.md.enums[atom.type][label])
    return [dict(op=k.mnemonic, controls=controls)]


def issued_accesses(c):
    """Neutral-variant anchors exercise an issued, nonzero access, from inputs alone.

    A zero-filled load or a zero store into a zeroed arena would not detect a lost
    access. Selection never depends on reference outputs or emulator inspection.
    """
    from sass.decode import pydecode
    from tests.harness.autocases import Unsupported
    out = []
    for case in c:
        decoded = pydecode.decode(c.arch, bytes.fromhex(case.request['word']))
        if 'Pnz' in decoded.env:
            n = decoded.env['Pnz']
            value = 1 if n == 7 else case.request['registers'].get(f'P{n}', 0)
            if not (value ^ decoded.env.get(('Pnz', 'not'), 0)): continue
        if decoded.klass.mnemonic.startswith(('LD', 'ULDC')):
            nonzero = any(any(bytes.fromhex(m['hex'])) for m in case.request.get('memory', []))
        else:
            n = decoded.env.get('Rb', 255)
            nonzero = n != 255 and bool(case.request['registers'].get(f'R{n}', 0))
        if nonzero: out.append(case)
    if not out: raise Unsupported('neutral memory profile needs an issued nonzero access')
    return out
