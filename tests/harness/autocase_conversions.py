"""Scalar IEEE conversion form adapters using independent numerical references."""
from tests.harness import autocase_profiles, autocase_extended
from tests.harness.case import source, pair
from tests.refs import float, fpformat

OPS = {'F2I','UF2I','I2F','I2FP','UI2F','UI2FP','F2F'}
MODES = {'ROUND':'RN','FLOOR':'RM','CEIL':'RP','TRUNC':'RZ','RN':'RN','RM':'RM','RP':'RP','RZ':'RZ'}


def generate(c,k,form,profiles):
    from tests.harness import autocases
    if profiles != ['conversion_forms','conversion_boundaries']: raise autocases.Unsupported('incompatible conversion profiles')
    allowed={'srcfmt','dstfmt','dstfmt.srcfmt','rnd','ftz','ntz','hsel','bsel'}
    if any(n not in allowed and not n.endswith(('@absolute','@negate')) for n in form):
        raise autocases.Unsupported('unhandled conversion modifiers')
    if any(n in k.operand_types for n in ('Pu','Pv')): raise autocases.Unsupported('conversion predicate outputs')
    op=k.mnemonic.removeprefix('U')
    if op=='F2F': dst,src=form['dstfmt.srcfmt'].split('.')
    else: src,dst=form['srcfmt'],form['dstfmt']
    bf16 = (op, src, dst) == ('F2F', 'F32', 'BF16')
    floats={'F16','F32','F64'}; integers={s+str(w) for s in 'SU' for w in (8,16,32,64)}
    if (src not in (integers if op in ('I2F','I2FP') else floats)
            or not bf16 and dst not in (integers if op=='F2I' else floats)):
        raise autocases.Unsupported('conversion format outside scalar IEEE profile')
    sw,dw=int(src[1:]),16 if bf16 else int(dst[1:])
    if op=='F2F' and form.get('ftz','noftz')!='noftz' and (src,dst)!=('F32','F64') and not bf16:
        raise autocases.Unsupported('uninvestigated F2F FTZ direction')
    name=source(k,'Sb','Rb','URb'); dest=source(k,'Rd','URd')
    if not name or not dest: raise autocases.Unsupported('unsupported conversion source layout')
    mode=MODES.get(form.get('rnd','RN'))
    if mode is None: raise autocases.Unsupported('unknown conversion rounding')
    spec=autocase_profiles.PROFILES['conversion_forms']
    values=spec['integers'] if op in ('I2F','I2FP') else spec['floats'][sw]
    if op=='F2I' and dw < 32:
        values=tuple(dict.fromkeys((*values, *autocase_profiles.narrow_conversion_values(sw,dw,dst.startswith('S')))))
    if c.exhaustive and not c.input_profile and op == 'F2I' and src == 'F16' and (
            form.get('ftz'), form.get('rnd'), form.get('ntz'), form.get('hsel')) == ('FTZ', 'TRUNC', 'NTZ', 'H0'):
        values=tuple(dict.fromkeys((*values, *autocase_profiles.V16,
                                   *autocase_profiles.narrow_conversion_values(sw,dw,dst.startswith('S')))))
    if op=='F2F' and (src,dst)==('F32','F64'):
        values=tuple(dict.fromkeys((*values,*autocase_profiles.PROFILES['f2f_widening_ftz'])))
    if bf16:
        boundaries = (0, 1, 0x7fff, 0x8000, 0x8001, 0x7f7fff, 0x7f8000,
                      0x7fffff, 0x800000, 0x3f808000, 0x3f818000,
                      0x7f7f7fff, 0x7f7f8000, 0x7f7fffff,
                      0x7f800000, 0x7f800001, 0x7fc01234)
        values = tuple(dict.fromkeys((*boundaries, *(x | 0x80000000 for x in boundaries), *values)))
    dense=autocase_profiles.PROFILES['conversion_boundaries']
    if k.operand_types[name].type in ('Register','UniformRegister') and form.get('ftz','noftz')=='noftz' and not any(n.endswith(('@absolute','@negate')) and v=='set' for n,v in form.items()):
        extra=dense['integers'] if op in ('I2F','I2FP') else dense['f2f16'] if op=='F2F' and sw==16 else dense['floats'][sw]
        values=tuple(dict.fromkeys((*values,*extra)))
    if c.input_profile:
        values = c.input_profile.values
    for j,raw in enumerate(values):
        s=autocases.Inputs(c,k,form)
        value=raw & ((1<<sw)-1)
        selector=form.get('hsel',form.get('bsel'))
        shift=int(selector[1:])*sw if selector else 0
        word=(spec['filler'] & ~(((1<<sw)-1)<<shift)) | (value<<shift) if selector else value
        kind=k.operand_types[name].type
        if op in ('I2F','I2FP'):
            # Integer 64-bit immediates supply the high word, as the literal -1 case documents.
            encoded=(word>>32) if sw==64 and kind in ('SImm','UImm') else word
            s.operand((name,),encoded,4,size=max(sw,32)//8)
            effective=(encoded<<32) if sw==64 and kind in ('SImm','UImm') else word
            value=(effective>>shift)&((1<<sw)-1)
            result=float.i2f(value,sw,src.startswith('S'),dw,mode)
        else:
            effective=autocase_extended.operand(s,name,word,4,max(sw,32))
            value=(effective>>shift)&((1<<sw)-1)
            value=float.conversion_source(value,sw,form.get(name+'@absolute')=='set',form.get(name+'@negate')=='set')
            if op=='F2I':
                result=float.f2i_register(value,sw,dw,dst.startswith('S'),mode if c.fp=='exact' else 'RZ',form.get('ntz')=='NTZ',form.get('ftz')=='FTZ')
            elif bf16:
                result = fpformat.scalar_f32_to_bf16(value, mode, form.get('ftz') == 'FTZ')
            else:
                rounding=mode if c.fp=='exact' else 'RN'
                if c.fp=='readable' and float.conversion_underflow(value,sw,dw): continue
                result=float.f2f(value,sw,dw,rounding,form.get('ftz')=='FTZ')
        out=s.output((dest,),c.input_profile.destination if c.input_profile else 4 if j%2 else 2)
        expected=pair(out,result) if dw==64 else {out:result}
        s.add(expected,form,portable=True)
    return c
