# /// script
# requires-python = ">=3.13"
# dependencies = ["lz4", "z3-solver==5.3.3"]
# ///
import argparse
import html
import json
import re
from pathlib import Path

import benchmark
import completeness
import failures
import report
from oracle_audit import membership_key


STYLE = """
:root{color-scheme:light;--ink:#172b41;--muted:#52667b;--line:#d8e2ec;--paper:#fff}
*{box-sizing:border-box}body{margin:0;background:#f3f6fa;color:var(--ink);font:1rem/1.7 system-ui,sans-serif}
main{padding:1rem;max-width:1660px;margin:auto}
.table-block{background:var(--paper);border:1px solid var(--line);border-radius:9px;overflow:hidden}
.table-tools{display:flex;align-items:center;gap:1rem;flex-wrap:wrap;padding:.8rem 1rem;background:#edf3fa}
.table-tools label{font-size:.875rem;font-weight:600}
.table-tools input{font:inherit;min-width:180px;max-width:100%;border:1px solid #a6b9ce;border-radius:5px;padding:.35rem .6rem;background:var(--paper);color:var(--ink)}
.table-tools output{font-size:.875rem;color:var(--muted);margin-left:auto}
.scroll{overflow:auto;max-height:calc(100vh - 8rem)}table{border-collapse:separate;border-spacing:0;width:100%;font-size:.875rem;font-variant-numeric:tabular-nums}
th,td{padding:.8rem 1rem;text-align:right;border-bottom:1px solid var(--line);white-space:nowrap}
th{position:sticky;top:0;background:#e8eff8;color:#243f60}th,td{text-align:left}td:nth-child(3),td:nth-child(11){white-space:normal;min-width:250px;max-width:500px;overflow-wrap:anywhere}a{color:#175bc0}
tr[data-kernel]:nth-child(4n+3) td{background:#f8fafd}tbody tr[data-kernel]:hover td{background:#edf4ff}tr:last-child td{border-bottom:0}
tr[data-kernel]{cursor:pointer}tr[data-kernel]:focus-visible{outline:2px solid #175bc0;outline-offset:-2px}
tbody tr.incomplete td{background:#fff1f2;border-bottom-color:#fecdd3}
tbody tr.incomplete:hover td{background:#ffe4e6}
tbody tr.incomplete td:first-child{border-left:4px solid #be123c}
td.outcome-fail{color:#a10f2b;font-weight:750}td.outcome-pass{color:#166534;font-weight:750}
.shapes{white-space:normal}
.shapes dl{margin:.5rem 0}.shapes dt{font-weight:650}.shapes dd{margin:0 0 .6rem 1rem;overflow-wrap:anywhere}
[hidden]{display:none!important}
@media(max-width:600px){main{padding:.5rem}.table-tools output{margin-left:0}.table-tools input{width:100%}th,td{padding:.65rem}}
@media print{.table-tools{display:none}main{padding:0}body{background:white}th,td{white-space:normal;padding:4px}}
"""

SCRIPT = """
document.querySelectorAll('.table-block').forEach((block,i)=>{
  const table=block.querySelector('table'),body=table.tBodies[0],rows=[...body.querySelectorAll('tr[data-kernel]')];
  const text=rows.map(row=>(row.textContent+' '+row.nextElementSibling.textContent).toLowerCase());
  const toggle=row=>{
    const expanded=row.getAttribute('aria-expanded')!=='true';
    row.setAttribute('aria-expanded',String(expanded));row.nextElementSibling.hidden=!expanded;
  };
  body.addEventListener('click',event=>{
    if(event.target.closest('a,summary,button,input,select,textarea')||window.getSelection()?.toString())return;
    const row=event.target.closest('tr[data-kernel]');
    if(row)toggle(row);
  });
  body.addEventListener('keydown',event=>{
    if(!event.target.matches('tr[data-kernel]')||!['Enter',' '].includes(event.key))return;
    event.preventDefault();toggle(event.target);
  });
  const tools=document.createElement('div');tools.className='table-tools';
  const label=document.createElement('label');label.htmlFor=`filter-${i}`;label.textContent='Filter rows';
  const input=document.createElement('input');input.type='search';input.id=label.htmlFor;input.placeholder='Search this table…';
  const output=document.createElement('output');output.setAttribute('aria-live','polite');
  const update=()=>{const query=input.value.trim().toLowerCase();rows.forEach((row,j)=>{
    row.hidden=!text[j].includes(query);
    row.nextElementSibling.hidden=row.hidden||row.getAttribute('aria-expanded')!=='true';
  });output.textContent=`${rows.filter(row=>!row.hidden).length} of ${rows.length} rows`;};
  input.addEventListener('input',update);tools.append(label,input,output);block.prepend(tools);update();
});
"""


def measurements(manifest, rows, scores, comparisons=(), oracles=None):
    key = lambda record: (record['case'], *failures.cohort(record))
    label = 'Refreshed' if manifest.get('provenance', {}).get('baseline_manifest_sha256') else 'Baseline'
    result = {key(record): {**record, 'measurement': label}
              for record in failures.inventory(manifest, rows, scores)}
    for comparison in comparisons:
        for record in failures.latest(manifest, comparison, oracles or {}, report.argument_score):
            result[key(record)] = {**record, 'measurement': 'Rerun'}
    return sorted(result.values(), key=lambda record: (int(record['arch'][2:]), failures.cohort(record), record['entry']))


def accuracy_cell(scores, field, correct, absent):
    scored = [s for s in scores if s[field] not in absent]
    if not scored:
        return '<td>No ground truth</td>'
    matched = sum(s[field] in correct for s in scored)
    details = '; '.join(
        f"{s['parameter']}: {s[field]}; expected "
        f"{s.get('expected_expression') or s.get('expected_numel')} / inferred {s.get('numel_expr') or s.get('numel')}"
        + ("; full allocation size is not established" if s[field] == 'under' else "")
        if field == 'size' else
        f"{s['parameter']}: {s[field]}; expected {s.get('expected_dtype')} / inferred {s.get('dtype_got')}"
        for s in scored)
    outcome = 'outcome-pass' if matched == len(scored) else 'outcome-fail'
    return f'<td class="{outcome}" title="{html.escape(details, quote=True)}">{matched} / {len(scored)} match</td>'


def shape_details(record):
    tensors = {t['offset']: t for t in record['row']['tensors']}
    truths = {s['offset']: s for s in record['scores'] if 'offset' in s}
    entries = []
    for offset in sorted(tensors.keys() | truths.keys()):
        tensor, truth = tensors.get(offset), truths.get(offset)
        name = f"cb{offset:x}" + (f" — {truth['parameter']}" if truth else '')
        inferred = 'Not recovered'
        if tensor:
            dimensions = tensor.get('dimensions')
            inferred = f"[{', '.join(map(str, dimensions))}]" if dimensions else 'Shape unresolved'
            count = tensor.get('numel_expr') or tensor.get('numel')
            if count is not None: inferred += f"; elements: {count}"
            inferred += f"; type: {tensor.get('dtype') or 'unknown'}"
            if not tensor.get('complete'): inferred += '; incomplete bounds'
            if tensor.get('remaining_index'):
                inferred += '; unresolved index remainders: ' + ', '.join(tensor['remaining_index'])
        reference = 'No ground truth'
        if truth:
            shape = truth.get('expected_shape')
            reference = f"{shape} (source order)" if shape is not None else 'Shape unavailable'
            count = truth.get('expected_expression') or truth.get('expected_numel')
            if count is not None: reference += f"; elements: {count}"
            reference += f"; type: {truth.get('expected_dtype') or 'unknown'}"
        if truth and truth.get('size') == 'under':
            inferred += '; full allocation size is not established'
        entries.append(f'<dt>{html.escape(name)}</dt><dd>Recovered access bounds: {html.escape(inferred)}'
                       f'<br>Reference allocation: {html.escape(reference)}</dd>')
    accesses = completeness.unresolved(record['row'])
    coverage = ('<p>Global-memory access coverage unknown.</p>' if accesses is None else
                '<p>Unresolved global-memory accesses:</p><ul>' + ''.join(
                    f'<li>{html.escape(a["origin"])}: {html.escape(a["reason"])}</li>' for a in accesses) + '</ul>'
                if accesses else '<p>Every reachable global-memory access is accounted for.</p>')
    return (('<p>Access dimensions run from innermost to outermost. Source axes may differ.</p>'
             '<dl>' + ''.join(entries) + '</dl>' if entries else '<p>No buffers or mapped ground truth</p>') + coverage)


def kernel_row(record, index=0):
    row, member = record['row'], record['membership']
    tensors = row['tensors']
    complete = sum(t.get('complete', False) for t in tensors)
    failed = bool(record['issues'])
    status = completeness.classify(row)
    counts = f"{complete} / {len(tensors)}" if tensors else '—'
    target = re.match(r'sm_(\d+)(?:_|$)', member['directory'])
    architecture = f'SM{target[1]}' if target else record['arch']
    fields = [architecture, member['model'], record['entry'],
              f"{member['directory']} / {member['corpus']}", member['toolkit'], record['track'],
              counts, status, '', '', '; '.join(record['issues']) or '—']
    cells = [f'<td>{html.escape(str(value))}</td>' for value in fields]
    if architecture != record['arch']:
        cells[0] = f'<td title="Decoder family: {html.escape(record["arch"], quote=True)}">{architecture}</td>'
    outcome = 'outcome-pass' if status == 'COMPLETE' else 'outcome-fail'
    cells[7] = f'<td class="{outcome}">{html.escape(status)}</td>'
    cells[8] = accuracy_cell(record['scores'], 'size', ('exact', 'conditional_exact'), ('no_oracle',))
    cells[9] = accuracy_cell(
        [s for s in record['scores'] if s.get('expected_dtype') or s['dtype'] != 'unknown'],
        'dtype', ('correct',), ())
    if complete < len(tensors): cells[6] = f'<td class="outcome-fail">{counts}</td>'
    raw = Path(row['raw']) if row.get('raw') else None
    evidence = (f'<a href="{html.escape("../" + str(raw.relative_to(benchmark.ROOT)), quote=True)}">{record["case"]}</a>'
                if raw and raw.is_relative_to(benchmark.ROOT) else html.escape(record['case']))
    return (f'<tr class="{"incomplete" if failed else "complete"}" data-kernel tabindex="0"'
            f' aria-expanded="false" aria-controls="shapes-{index}" title="Click to expand shape details">'
            + ''.join(cells) + f'<td>{evidence}</td></tr>'
            + f'<tr id="shapes-{index}" hidden><td class="shapes" colspan="{len(cells) + 1}">'
            + shape_details(record) + '</td></tr>')


def render(records):
    headers = ('Architecture', 'Model', 'Kernel', 'Target / corpus', 'Build', 'Track',
               'Proved / recovered buffers', 'Inference completeness',
               'Size accuracy (mapped arguments)', 'Type accuracy (mapped arguments)',
               'Gaps', 'Evidence')
    heading = ''.join(f'<th scope="col">{name}</th>' for name in headers)
    content = '\n'.join(kernel_row(record, index) for index, record in enumerate(records))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Shape inference comparison</title><style>{STYLE}</style></head>
<body><main aria-label="Recorded shape recovery"><div class="table-block"><div class="scroll">
<table><thead><tr>{heading}</tr></thead><tbody>{content}</tbody></table>
</div></div></main><script>{SCRIPT}</script></body></html>
"""


def main():
    parser = argparse.ArgumentParser()
    refreshed = benchmark.DIRECTORY / 'refreshed-results'
    ready = all((refreshed / name).exists() for name in ('results.run.json', 'scores.jsonl', 'oracles.json'))
    parser.add_argument("--results", type=Path, default=refreshed if ready else benchmark.DIRECTORY / "results")
    parser.add_argument("--comparisons", type=Path, nargs="*")
    parser.add_argument("--output", type=Path, default=Path("docs/shape-inference-comparison.html"))
    args = parser.parse_args()
    manifest = benchmark.read_json(args.results / 'manifest.json')
    read_lines = lambda name: [json.loads(line) for line in (args.results / name).read_text().splitlines()]
    truth = benchmark.read_json(args.results / 'oracles.json')
    oracles = {membership_key(record['case'], record['membership']): record['oracle'] for record in truth['entries']}
    comparisons = args.comparisons
    if comparisons is None:
        comparisons = [] if manifest['provenance'].get('baseline_manifest_sha256') else [
            benchmark.DIRECTORY / name / 'comparison.json'
            for name in ('launch-comparison', 'bounds-comparison', 'thread-limits-comparison', 'row-comparison', 'sum-comparison')]
    records = measurements(manifest, read_lines('results.jsonl'), read_lines('scores.jsonl'),
                           [benchmark.read_json(path) for path in comparisons if path.exists()], oracles)
    args.output.write_text(render(records))
    print(f'{args.output}: {len(records)} kernel rows')


if __name__ == "__main__":
    main()
