from collections import defaultdict
from pathlib import Path

import benchmark
from oracle_audit import membership_key


def issues(row, scores):
    result = []
    if row['status'] != 'ok': result.append(row['status'])
    if row['status'] == 'ok' and not row['tensors']: result.append('no buffers recovered')
    incomplete = [t for t in row['tensors'] if not t.get('complete', False)]
    if incomplete: result.append(f'{len(incomplete)} incomplete buffer bounds')
    result.extend(f"{s['parameter']}: {s['size']}" for s in scores
                  if s['size'] not in ('exact', 'conditional_exact', 'no_oracle'))
    result.extend(f"{s['parameter']}: incorrect dtype" for s in scores if s['dtype'] == 'incorrect')
    return result


def inventory(manifest, rows, scores):
    cases = {case['id']: case for case in manifest['cases']}
    indexed = {(row['case'], row['analyzer'], row['track']): row for row in rows}
    return [{**score, 'arch': cases[score['case']].get('arch', 'unknown'),
             'row': indexed[score['case'], score['analyzer'], score['track']],
             'issues': issues(indexed[score['case'], score['analyzer'], score['track']], score['scores'])}
            for score in scores if score['analyzer'] == 'current']


def latest(manifest, data, oracles, argument_score):
    if not data: return []
    cases = {case['id']: case for case in manifest['cases']}
    result = []
    for update in data['cases']:
        case = cases[update['id']]
        row = update['results']['after']
        tensors = {t['offset']: t for t in row['tensors']}
        track = 'binary' if 'before' in update['results'] else 'context' if case['ranges'] else 'binary'
        for member in update['memberships']:
            truths = oracles.get(membership_key(case['id'], member), case['oracle'])
            scores = [{**argument_score(tensors.get(t['offset']), t, case['arch']), 'parameter': t['parameter'],
                       'offset': t['offset'], 'expected_shape': t.get('shape'),
                       'expected_expression': t.get('numel_expr')}
                      for t in truths]
            result.append({'case': case['id'], 'entry': case['entry'], 'arch': case['arch'],
                           'membership': member, 'track': track, 'status': row['status'], 'scores': scores,
                           'row': {**row, 'raw': update.get('raw', str(benchmark.DIRECTORY / 'launch-comparison' / f"{case['id']}.after.json"))},
                           'issues': issues(row, scores)})
    return result


def cell(value): return str(value).replace('|', r'\|').replace('\n', ' ').replace('\r', ' ')
def cohort(record):
    member = record['membership']
    return tuple(member[k] for k in ('corpus', 'directory', 'model', 'toolkit')) + (record['track'],)


def kernel_table(records):
    lines = ['| Corpus / target / model / build / track | Kernel | Status | Complete / buffers | Recovered dimensions or count | Gaps | Evidence |',
             '|---|---|---|---:|---|---|---|']
    for record in sorted((r for r in records if r['issues']), key=lambda r: (cohort(r), r['entry'])):
        row = record['row']
        tensors = row['tensors']
        def recovered(tensor):
            value = tensor.get('dimensions') or tensor.get('numel_expr') or tensor.get('numel')
            return f"cb{tensor['offset']:x}: {value if value is not None and value != [] else '?'}" + (' (incomplete)' if not tensor.get('complete') else '')
        raw = Path(row['raw']) if row.get('raw') else None
        evidence = (f"[{record['case']}](../{raw.relative_to(benchmark.ROOT)})"
                    if raw and raw.is_relative_to(benchmark.ROOT) else record['case'])
        gaps = '; '.join(record['issues'])
        if row.get('diagnostic'): gaps += '; ' + row['diagnostic'].splitlines()[0][:200]
        fields = (' / '.join(cohort(record)), record['entry'], record['status'],
                  f"{sum(t.get('complete', False) for t in tensors)} / {len(tensors)}",
                  '; '.join(map(recovered, tensors)) or 'none', gaps, evidence)
        lines.append('| ' + ' | '.join(map(cell, fields)) + ' |')
    return lines


def render(baseline, updated):
    groups = defaultdict(list)
    for record in baseline: groups[cohort(record)].append(record)
    unique = {(r['case'], r['track']) for r in baseline}
    failed = {(r['case'], r['track']) for r in baseline if r['issues']}
    latest_unique = {(r['case'], r['track']) for r in updated}
    latest_failed = {(r['case'], r['track']) for r in updated if r['issues']}
    lines = ['## Models and kernels with recovery gaps', '',
             f'The frozen baseline has gaps in **{len(failed):,} of {len(unique):,} distinct kernel/track runs**. '
             f'Among the separately rerun measurements, **{len(latest_failed)} of {len(latest_unique)}** still have gaps. '
             'A kernel can appear under multiple model memberships below.', '',
             'These inventories show nvdisasm-re results. A gap means a failed analyzer process, no recovered buffers, '
             'incomplete coordinate bounds, a mapped argument without exact numeric/symbolic count agreement, or an '
             'incorrect dtype. Grid-compatible counts remain weaker than exact agreement. Missing reference shapes '
             'alone are not failures. A model can have an exact input count and still have incomplete internal buffers.', '',
             '### Latest measured kernels', '',
             'This table uses only the separately rerun kernels, with their recorded binary/context tracks. '
             'It includes intermediate buffers and lists only entries with gaps. Complete handwritten context '
             'results are omitted when no gap remains. Other models have only the baseline measurements below.', '',
             *kernel_table(updated), '',
             '### Models with gaps in the frozen full-corpus baseline', '',
             'Each row identifies a corpus, target, model, build, and analysis track. Kernel counts retain artifact '
             'memberships; repeated binaries can belong to several models. Gap categories can overlap. '
             '“Non-exact arguments” counts mapped arguments with available reference counts, including missing, '
             'unresolved, symbolic, grid-compatible, and over/under results. No-reference cases are excluded.', '',
             '| Corpus / target / model / build / track | Kernels with gaps / tested | Process failures | Incomplete buffers | Non-exact arguments | Incorrect dtypes |',
             '|---|---:|---:|---:|---:|---:|']
    for key, records in sorted(groups.items()):
        failed = sum(bool(r['issues']) for r in records)
        if not failed: continue
        fields = (' / '.join(key), f'{failed} / {len(records)}',
                  sum(r['status'] != 'ok' for r in records),
                  sum(not t.get('complete', False) for r in records for t in r['row']['tensors']),
                  sum(s['size'] not in ('exact', 'conditional_exact', 'no_oracle') for r in records for s in r['scores']),
                  sum(s['dtype'] == 'incorrect' for r in records for s in r['scores']))
        lines.append('| ' + ' | '.join(map(cell, fields)) + ' |')
    return lines + ['', '### Kernels with gaps in the frozen full-corpus baseline', '',
                    'Search by model, kernel, target, or gap in the HTML table. `?` means no dimension/count was '
                    'recovered. Partial dimensions are marked incomplete. Evidence links open raw per-kernel results; '
                    'baseline cache links require the local evaluation cache. Missing processes have no buffer '
                    'denominator, so `0 / 0` does not mean success.', '', *kernel_table(baseline), '']
