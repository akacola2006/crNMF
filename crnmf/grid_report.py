"""Japanese page for the 3 x 3 table. No scripts, no external files."""
from .dual import NAMES, STATES
from .grid import LABELS
from .report import _CSS, _e, _h, _notice, _p, _table

ROW = {'kept': '保たれる', 'returned': '離れて戻る', 'left': '失われる'}
COL = {**ROW, 'left': '変化したまま'}
EXTRA = """
.nine{width:100%;border-collapse:separate;border-spacing:6px;table-layout:fixed}.nine td,.nine th{white-space:normal;text-align:center;border-radius:10px;padding:12px 8px}
.nine td{background:#eef3f1;color:#526771;min-width:0}.nine td b{display:block;font-size:25px;line-height:1.4}.nine td.on{background:#126c64;color:white}.nine td.maybe{background:#cfe4e0;color:#142e38}
.nine th{background:none;color:#344f56;font-size:14px;min-width:0}svg text{font:12px system-ui,"Yu Gothic",sans-serif;fill:#526771}svg{width:100%;height:auto;display:block}
.pair{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,320px),1fr));gap:14px}
"""


def _path(steps, entries, limit, colour, title):
    if not entries:
        return ''
    w, h, x0, y0 = 460, 190, 40, 12
    low = -1.2 if any((e['similarity'] or 0) < -.2 for e in entries) else -.2
    x = lambda i: x0 + (w - x0 - 16) * (i + 1) / len(steps)
    y = lambda v: y0 + (h - 44) * (1.2 - max(low, min(1.2, v))) / (1.2 - low)
    s = [f'<line x1="{x0}" x2="{w - 8}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="#dce5e3"/><text x="4" y="{y(v) + 4:.1f}">{v:g}</text>' for v in ((-1, 0, 1) if low < -1 else (0, .5, 1))]
    s.append(f'<line x1="{x0}" x2="{w - 8}" y1="{y(limit):.1f}" y2="{y(limit):.1f}" stroke="#526771" stroke-dasharray="4 4"/>')
    pts = [(x0, y(1))]
    s.append(f'<text x="{x0}" y="{h - 14}" text-anchor="middle">始点</text>')
    for i, (t, e) in enumerate(zip(steps, entries)):
        if e['similarity'] is None:
            continue
        a, b = x(i), y(e['similarity'])
        pts.append((a, b))
        if e['se'] is not None:
            s.append(f'<line x1="{a:.1f}" x2="{a:.1f}" y1="{y(e["similarity"] + 1.645 * e["se"]):.1f}" y2="{y(e["similarity"] - 1.645 * e["se"]):.1f}" stroke="{colour}" stroke-width="2"/>')
        s.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="4" fill="{colour}"><title>{_e(t)}: {e["similarity"]:.2f}</title></circle><text x="{a:.1f}" y="{h - 14}" text-anchor="middle">{_e(f"{t:g}")}</text>')
    s.append('<polyline fill="none" stroke="%s" stroke-width="2" points="%s"/>' % (colour, ' '.join(f'{a:.1f},{b:.1f}' for a, b in pts)))
    return f'<figure><figcaption>{_e(title)}</figcaption><svg viewBox="0 0 {w} {h}" role="img" aria-label="{_e(title)}">{"".join(s)}</svg></figure>'


def render(r):
    one = r['units'] == 1
    top = max(r['counts'], key=r['counts'].get)
    body = [f'<header><small>crNMF {_e(r["version"])}</small><h1>{_e("この系列は「" + LABELS[top] + "」" if one else "行と列の配置の9通り")}</h1></header>']
    state = (r['detail'][0]['relation_state'], r['detail'][0]['carrier_state']) if one else (None, None)
    maybe = lambda a, b: one and state != (a, b) and ((state[0] == a and state[1] not in STATES) or (state[1] == b and state[0] not in STATES))
    cells = ''.join('<tr><th>関係が<br>' + ROW[a] + '</th>' + ''.join(
        f'<td class="{"on" if r["table"][i][j] else "maybe" if maybe(a, b) else ""}"><b>{"?" if maybe(a, b) else r["table"][i][j]}</b>{_e(LABELS[NAMES[a, b]])}</td>' for j, b in enumerate(STATES)) + '</tr>'
        for i, a in enumerate(STATES))
    body.append('<table class="nine"><tr><th></th>' + ''.join(f'<th>列の配置が<br>{COL[b]}</th>' for b in STATES) + '</tr>' + cells + '</table>')
    rest = {k: v for k, v in r['counts'].items() if k not in NAMES.values()}
    if rest:
        body.append(_p('まだ一つに決まらない：「?」のどれか。' if one and any(maybe(a, b) for a in STATES for b in STATES) else '9通りの外：' + '、'.join(f'{LABELS[k]} {v}' for k, v in rest.items())))
    body.append(_p('「担い手が替わっても保たれる」という仮説を確かめるには、列の配置の変化に加えて、どの実体が役割を引き継いだかを確認する必要があります。'))
    body.append(_p('破線は各基準、縦線は標準誤差の1.645倍です。判定には時点数や検査数も反映します。対称成分の割合が低いときは、符号だけでは見落とす回転などが疑われます。比の推定値は雑音や同一列の積を除く補正で範囲を外れることがあります。'))
    for d in r['detail'][:12]:
        body.append(_h(('' if one else f'単位 {d["unit"]}：') + d['label']))
        body.append('<div class="pair">' + _path(r['steps'], d['relation'], r['options']['limit'], '#126c64', '関係（行どうしの配置）')
                    + _path(r['steps'], d['carriers'], r['options']['limit'], '#4977a4', '列どうしの配置')
                    + _path(r['steps'], d['correspondence'], r['options']['limit'], '#9a5b1f', '対称成分だけの符号付き対応')
                    + _path(r['steps'], d.get('symmetry'), d.get('symmetry_limit', r['options']['limit']**2), '#8e4a72', '対称成分の割合（回転の点検）') + '</div>')
        if d['carrier_note']:
            body.append(_p('列の配置は読めません。' + d['carrier_note']))
        s = d['suspects'] or {}
        aside = [(t, v) for t, v in zip(r['steps'], d['rows_set_aside'] or []) if v]
        if aside:
            body.append(_notice('品質が普段の水準から外れた行', '　／　'.join(f'{t:g} の時点：' + '、'.join(v) for t, v in aside) + '。列の配置の計算では外した。関係の計算では、品質の向きを全時点で見えなくしている。', True))
        if s.get('raises_similarity_when_left_out'):
            body.append(_table(['外すと関係の一致が上がる行', '上がり幅'], [(g['row'], f"{g['gain']:+.3f}") for g in s['raises_similarity_when_left_out']]))
    if r['units'] > 12:
        body.append(_p(f'図は最初の12単位。残り {r["units"] - 12} 単位の値は result.json にある。'))
    if not r['quality_declared']:
        body.append(_notice('品質の値が渡されていない', '一部の行だけ測定の質が落ちると、関係が離れたように見えることがある。検出数や総数を qc として渡すと、その向きを見えなくして読む。', True))
    body.append('<footer>測定値の配置についての判定であり、機能の回復や原因は示さない。</footer>')
    return ('<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>crNMF 関係と担い手</title><style>{_CSS}{EXTRA}</style><main>{"".join(body)}</main></html>')
