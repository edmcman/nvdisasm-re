# /// script
# requires-python = ">=3.13"
# dependencies = ["markdown-it-py>=3"]
# ///
import argparse
import base64
import hashlib
import html
import json
import re
from pathlib import Path

from markdown_it import MarkdownIt


STYLE = """
:root{color-scheme:light;--ink:#172b41;--muted:#52667b;--blue:#175bc0;--line:#d8e2ec;--paper:#fff;--bg:#f3f6fa}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:2rem}
body{margin:0;background:var(--bg);color:var(--ink);font:1rem/1.7 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
a{color:var(--blue);text-underline-offset:3px}a:hover{text-decoration-thickness:2px}
button,input{font:inherit}button{cursor:pointer;border:1px solid var(--line);border-radius:7px;background:var(--paper);color:var(--ink);padding:.5rem .8rem}
button:hover{border-color:var(--blue)}a:focus-visible,button:focus-visible,input:focus-visible{outline:3px solid #df8c24;outline-offset:3px}
.layout{display:grid;grid-template-columns:245px minmax(0,1fr);max-width:1660px;margin:auto}
aside{position:sticky;top:0;height:100vh;padding:2rem 1.4rem;overflow:auto;border-right:1px solid var(--line)}
.brand{font-weight:750;letter-spacing:.12em;font-size:.875rem;color:var(--blue)}
aside p{font-size:.875rem;color:var(--muted)}nav a{display:block;font-size:.875rem;padding:.45rem .65rem;text-decoration:none;color:var(--muted);border-radius:6px}
nav a:hover,nav a[aria-current]{background:#e1ebfa;color:var(--blue)}
main{min-width:0;padding:3rem clamp(1.25rem,4vw,4rem) 5rem}
.eyebrow{font-size:.875rem;font-weight:650;letter-spacing:.1em;text-transform:uppercase;color:var(--blue)}
.hero h1{font-size:clamp(2.3rem,4vw,3.8rem);line-height:1.12;letter-spacing:-.045em;margin:.7rem 0 1rem}
.hero>p{max-width:760px;color:var(--muted);font-size:1.125rem}
.actions{display:flex;flex-wrap:wrap;gap:1rem;align-items:center;margin:1.4rem 0 2rem;font-size:.875rem}
.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:1rem;margin-bottom:2.5rem}
.card{background:var(--paper);padding:1.2rem;border:1px solid var(--line);border-radius:10px}
.card strong{display:block;font-size:2rem;line-height:1.3;font-variant-numeric:tabular-nums;letter-spacing:-.04em}
.card span{font-size:.875rem;color:var(--muted)}
article>p,article>ul{max-width:88ch}article>h1{display:none}
h2{margin:3rem 0 1rem;font-size:1.65rem;letter-spacing:-.025em;border-top:1px solid var(--line);padding-top:1.8rem}
p{margin:.9rem 0}li{margin:.5rem 0}code{font: .875em/1.5 ui-monospace,SFMono-Regular,Consolas,monospace;background:#e8eef5;border-radius:4px;padding:.12em .3em;overflow-wrap:anywhere}
pre{overflow:auto;background:#e8eef5;padding:1rem}pre code{padding:0}
.table-block{margin:1.5rem 0;background:var(--paper);border:1px solid var(--line);border-radius:9px;overflow:hidden}
.table-tools{display:flex;align-items:center;gap:1rem;flex-wrap:wrap;padding:.8rem 1rem;background:#edf3fa}
.table-tools label{font-size:.875rem;font-weight:600}.table-tools input{min-width:180px;max-width:100%;border:1px solid #a6b9ce;border-radius:5px;padding:.35rem .6rem;background:var(--paper);color:var(--ink)}
.table-tools output{font-size:.875rem;color:var(--muted);margin-left:auto}
.scroll{overflow:auto;max-height:620px}table{border-collapse:separate;border-spacing:0;width:100%;font-size:.875rem;font-variant-numeric:tabular-nums}
th,td{padding:.8rem 1rem;text-align:right;border-bottom:1px solid var(--line);vertical-align:top;white-space:nowrap}
th{position:sticky;top:0;background:#e8eff8;color:#243f60;font-size:.875rem;z-index:1}
th:first-child,td:first-child{text-align:left;white-space:normal;min-width:220px;max-width:420px;overflow-wrap:anywhere}
tr:nth-child(even) td{background:#f8fafd}tbody tr:hover td{background:#edf4ff}tr:last-child td{border-bottom:0}
tbody tr.incomplete td{background:#fff1f2;border-bottom-color:#fecdd3}
tbody tr.incomplete:hover td{background:#ffe4e6}
tbody tr.incomplete td:first-child{border-left:4px solid #be123c}
td.outcome-fail{color:#a10f2b;font-weight:750}
td.outcome-pass{color:#166534;font-weight:750}
td code{white-space:normal}table caption{text-align:left;padding:1rem;font-weight:650}
.note{padding:1rem 1.2rem;background:#e7effb;border-left:3px solid var(--blue);border-radius:0 7px 7px 0;max-width:88ch}
footer{margin-top:3rem;border-top:1px solid var(--line);padding-top:1rem;color:var(--muted);font-size:.875rem}
[hidden]{display:none!important}
@media(max-width:1000px){.layout{grid-template-columns:1fr}aside{position:static;height:auto;border-right:0;border-bottom:1px solid var(--line);padding:1rem 1.5rem}aside p{display:none}nav{display:flex;flex-wrap:wrap;margin-top:.5rem}nav a{padding:.3rem .55rem}main{padding-top:2rem}}
@media(max-width:600px){.cards{grid-template-columns:repeat(2,1fr);gap:.6rem}.card{padding:.9rem}.card strong{font-size:1.65rem}.table-tools output{margin-left:0}.table-tools input{width:100%}th,td{padding:.65rem}.scroll{max-height:480px}}
@media print{aside,.actions,.table-tools{display:none}.layout{display:block}main{padding:0}.cards{grid-template-columns:repeat(4,1fr)}body{background:white;font-size:10pt}.scroll{max-height:none;overflow:visible}table{font-size:7pt}th,td{white-space:normal;min-width:0!important;padding:4px}th{position:static}.table-block{overflow:visible;break-inside:auto}h2{break-after:avoid}a{color:inherit}.hero h1{font-size:28pt}}
"""

SCRIPT = """
document.querySelectorAll('.table-block').forEach((block,i)=>{
  const table=block.querySelector('table'),rows=[...table.tBodies[0].rows];
  const tools=document.createElement('div');tools.className='table-tools';
  const label=document.createElement('label');label.htmlFor=`filter-${i}`;label.textContent='Filter rows';
  const input=document.createElement('input');input.type='search';input.id=label.htmlFor;input.placeholder='Search this table…';
  const output=document.createElement('output');output.setAttribute('aria-live','polite');
  const update=()=>{const query=input.value.trim().toLowerCase();rows.forEach(row=>row.hidden=!row.textContent.toLowerCase().includes(query));output.textContent=`${rows.filter(row=>!row.hidden).length} of ${rows.length} rows`;};
  input.addEventListener('input',update);tools.append(label,input,output);block.prepend(tools);update();
});
document.getElementById('print').addEventListener('click',()=>{
  document.querySelectorAll('.table-tools input').forEach(input=>{input.value='';input.dispatchEvent(new Event('input'));});
  window.print();
});
const observer=new IntersectionObserver(entries=>{
  entries.filter(entry=>entry.isIntersecting).forEach(entry=>{
    document.querySelectorAll('nav a').forEach(link=>{
      if(link.hash===`#${entry.target.id}`)link.setAttribute('aria-current','location');
      else link.removeAttribute('aria-current');
    });
  });
},{rootMargin:'0px 0px -65% 0px'});
document.querySelectorAll('article h2').forEach(heading=>observer.observe(heading));
"""


def style_outcomes(tokens):
    headers, cells, row = [], [], None
    for token in tokens:
        match token.type:
            case 'table_open': headers = []
            case 'tr_open': row, cells = token, []
            case 'th_open' | 'td_open': cells.append([token, ''])
            case 'inline' if cells: cells[-1][1] = token.content
            case 'tr_close':
                if cells and cells[0][0].type == 'th_open':
                    headers = [text for _, text in cells]
                    continue
                columns = {name: cell for name, cell in zip(headers, cells)}
                for name in ('Recovery status', 'Gaps'):
                    if name not in columns: continue
                    cell, text = columns[name]
                    failed = name == 'Gaps' or text.startswith('INCOMPLETE')
                    cell.attrSet('class', 'outcome-fail' if failed else 'outcome-pass')
                    if failed: row.attrSet('class', 'incomplete')
                if 'Buffers' in columns:
                    total = int(columns['Buffers'][1])
                    for name in ('Complete before', 'Complete after'):
                        if name in columns and int(columns[name][1]) < total:
                            columns[name][0].attrSet('class', 'outcome-fail')


def render(source, results):
    markdown = source.read_text()
    headings = []
    parser = MarkdownIt("commonmark", {"html": False}).enable("table")
    tokens = parser.parse(markdown)
    style_outcomes(tokens)
    for i, token in enumerate(tokens):
        if token.type == "heading_open" and token.tag == "h2":
            title = tokens[i + 1].content
            anchor = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
            token.attrSet("id", anchor)
            headings.append((anchor, title))
    content = parser.renderer.render(tokens, parser.options, {})
    content = re.sub(r"<table>(.*?)</table>", r'<div class="table-block"><div class="scroll"><table>\1</table></div></div>', content, flags=re.S)
    rows = [json.loads(line) for line in (results / "results.jsonl").read_text().splitlines()]
    counts = {status: sum(row["status"] == status for row in rows) for status in ("ok", "unsupported", "timeout")}
    cards = [(len(rows), "Baseline analyzer runs"), (counts["ok"], "Returned successfully"),
             (counts["unsupported"], "Unsupported analysis"), (counts["timeout"], "600-second timeouts")]
    navigation = "".join(f'<a href="#{anchor}">{html.escape(title)}</a>' for anchor, title in headings)
    metrics = "".join(f'<div class="card"><strong>{value:,}</strong><span>{label}</span></div>' for value, label in cards)
    download = base64.b64encode(markdown.encode()).decode()
    sha = hashlib.sha256(markdown.encode()).hexdigest()
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="description" content="A reproducible evaluation of nvdisasm-re and find-tensors across 7,252 analyzer runs.">
<title>Shape inference comparison · Evaluation</title><style>{STYLE}</style></head>
<body><div class="layout"><aside><div class="brand">SHAPE INFERENCE</div><p>Evaluation · 03 Dec 2026</p><nav aria-label="Report sections">{navigation}</nav></aside>
<main><header class="hero"><div class="eyebrow">nvdisasm-re × find-tensors</div><h1>Shape inference,<br>compared in practice.</h1>
<p>Two analyzers, the same binaries, and distinct kinds of evidence. A full-corpus baseline with separate measurements of launch-layout, convolution-bound, and cubin launch-limit improvements.</p>
<div class="actions"><button id="print" type="button">Print report</button><a download="{source.name}" href="data:text/markdown;base64,{download}">Download source report</a><a href="#results-frozen-baseline">Explore results</a></div>
<div class="cards" aria-label="Evaluation status">{metrics}</div>
<p class="note">A successful return can contain unresolved shapes. Exact element counts, symbolic equality, grid compatibility, and complete coordinate bounds are reported separately.</p>
</header><article>{content}</article>
<footer>Standalone, offline-readable evaluation. Tables can be searched independently. Linked evidence files require the accompanying repository.<br>
Source report SHA-256: <code>{sha}</code></footer></main></div><script>{SCRIPT}</script></body></html>
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("docs/shape-inference-comparison.md"))
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--output", type=Path, default=Path("docs/shape-inference-comparison.html"))
    args = parser.parse_args()
    args.output.write_text(render(args.source, args.results))
    print(args.output)


if __name__ == "__main__":
    main()
