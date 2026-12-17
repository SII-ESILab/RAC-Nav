"""Build a relocatable offline results page from a finished single-method run."""
import argparse
import csv
from html import escape
import json
import math
from pathlib import Path
from urllib.parse import quote

from .metrics import REPORT_METRICS, VERSION, report_values


def fmt(value):
    if value in (None, '', 'N/A'):
        return '—'
    if value in ('False', 'True'):
        value = int(value == 'True')
    number = float(value)
    return f'{number:.3f}' if math.isfinite(number) else '—'


def media(root, row, *, inline=False):
    # Never link to machine-local absolute paths or outside the run.
    folder = root/'episodes'/Path(row['episode_dir']).name/'visualization'
    if inline:
        video = folder/'dashboard.mp4'
        if video.is_file() and video.resolve().is_relative_to(root):
            src = quote(video.relative_to(root).as_posix())
            frame = folder/'dashboard_keyframe.png'
            poster = ''
            if frame.is_file() and frame.resolve().is_relative_to(root):
                poster = f' poster="{quote(frame.relative_to(root).as_posix())}"'
            return f'<video controls preload="metadata"{poster} src="{src}"></video>'
        return ''
    links = []
    for name, label in [('dashboard.mp4', 'Video'), ('dashboard_keyframe.png', 'Frame')]:
        file = folder/name
        if file.is_file() and file.resolve().is_relative_to(root):
            links.append(f'<a href="{quote(file.relative_to(root).as_posix())}">{label}</a>')
    return ' · '.join(links) or ('Render failed' if row.get('dashboard_error') else '—')


def episode_detail(root, row):
    if not row.get('steps'):
        return ''
    parts = [f"{row['steps']} control steps"]
    if row.get('final_dist_cm'):
        parts.append(f"Final distance {float(row['final_dist_cm']) / 100:.2f} m")
    if int(row.get('ped_count') or 0):
        details = json.loads(row.get('publication_metrics') or '{}')
        parts.append(f"{row['ped_count']} pedestrians")
        if details.get('contact_onsets_match'):
            passive = details['stationary_contacts'] + details['rear_contacts']
            parts.append(f"{details['active_contacts']} active / {passive} passive contacts")
    if row.get('task_type') == 'vln':
        try:
            verdict = json.loads(row.get('vln_completion') or 'null')
        except json.JSONDecodeError:
            # Older CSV exports used a Python representation. Read the JSON record instead.
            path = root/'episodes'/Path(row['episode_dir']).name/'metrics_release.json'
            verdict = (json.loads(path.read_text()).get('vln_completion')
                       if path.is_file() and path.resolve().is_relative_to(root) else None)
        if isinstance(verdict, dict) and 'explicit_stop' in verdict:
            parts.append('STOP issued' if verdict['explicit_stop'] else 'No STOP')
            if verdict.get('radius_m'):
                parts.append(f"STOP radius {float(verdict['radius_m']):g} m")
    return '<p>'+escape(' · '.join(parts))+'</p>'


def build(root):
    root = Path(root).resolve()
    summary = json.loads((root/'eval_summary.json').read_text())
    with (root/'results.csv').open(newline='', encoding='utf8') as f:
        rows = list(csv.DictReader(f))
    if summary['metric_contract_version'] != VERSION or not rows or not (
            len(rows) == summary['completed'] == summary['expected']):
        raise ValueError('Expected a completed RAC-NavBench run with matching CSV and JSON counts')
    title = escape(summary['method'])
    overall = summary['overall']
    scores = report_values(overall)
    fields = REPORT_METRICS
    labels = [k if k != 'Latency' else 'Latency (s)' for k in fields]
    cards = ''.join(f'<div>{k}<b>{fmt(scores[field])}</b></div>' for k,field in zip(labels,fields))
    headings = ''.join(f'<th>{x}</th>' for x in ['Scene','Route','Task','Crowd','Outcome',*labels,'Replay'])
    body = []
    for row in rows:
        text = [escape(row[k]) for k in ('map','episode_index','task_type','difficulty','status')]
        values = report_values(row)
        cells = text + [fmt(values[k]) for k in fields] + [media(root, row)]
        body.append('<tr title="'+escape(row['episode_id'])+'">'+''.join(f'<td>{x}</td>' for x in cells)+'</tr>')
    preview = (episode_detail(root, rows[0]) + media(root, rows[0], inline=True)) if len(rows) == 1 else ''
    kind = str(summary.get('run_kind','Evaluation'))
    if kind == 'formal':
        kind = 'Selected episodes'
    if kind == 'smoke':
        kind = 'Step-limited check'
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · RAC-NavBench</title>
<style>
body{{background:#f5f7f8;color:#142b34;font:15px/1.55 system-ui;margin:4vw;font-variant-numeric:tabular-nums}}
h1{{font-size:2rem;margin:.2em 0}}strong,a{{color:#006e67}}a{{text-underline-offset:3px}}
section{{display:grid;grid-template-columns:repeat(auto-fit,minmax(122px,1fr));gap:.6rem;margin:2em 0}}
section div{{background:white;padding:14px 10px;border-top:3px solid #00847a;flex:1}}
b{{display:block;font-size:1.6rem}}main{{overflow:auto;max-height:65vh}}
table{{border-collapse:collapse;width:100%;white-space:nowrap;background:white}}
td,th{{padding:10px 8px;text-align:left;border-bottom:1px solid #dde5ea}}
video{{display:block;width:min(100%,1200px);margin:2em auto}}
th{{background:#173842;color:white;position:sticky;top:0}}tr:hover{{background:#e4f4f2}}
</style>
<strong>RAC-NavBench / {escape(kind)}</strong>
<h1>{title}</h1>{overall['valid_n']} valid out of {len(rows)} episodes ·
<a href="results.csv">Episode CSV</a> · <a href="eval_summary.json">Summary JSON</a>
<section>{cards}</section>
<main><table><thead><tr>{headings}</tr></thead><tbody>{''.join(body)}</tbody></table></main>{preview}
<p>SR measures task completion. SafeSR excludes active contacts. Strict-SafeSR excludes all pedestrian contacts.
RAC-SR@80 requires SafeSR and DCR ≥ 0.80. Ped. counts contact events per crowd episode.</p>
<p>Use <code>publication_metrics</code> in the CSV and JSON. The v1.0 top-level SR field means Strict-SafeSR.</p>
<p>Route is the zero-based index within each scene and crowd setting. A dash means unavailable.</p></html>"""
    output = root/'report.html'
    output.write_text(html, encoding='utf8')
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    print(build(parser.parse_args().run))


if __name__ == '__main__':
    main()
