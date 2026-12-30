"""Pages for `find` and `confirm`. Names of the parts stand at the very end."""
from html import escape as e
from .find import LABELS

STYLE = ('<style>body{font:16px/1.7 system-ui,sans-serif;color:#15364b;max-width:960px;margin:5% auto;padding:0 20px}table{border-collapse:collapse;margin:10px 0 22px}'
         'th,td{padding:.35em .8em;text-align:right;border-bottom:1px solid #ccd6dd}th:first-child,td:first-child{text-align:left}.on{font-weight:600;color:#0b6b5a}'
         '.off{color:#667}section{border-top:2px solid #15364b;margin-top:36px}small{color:#567}summary{cursor:pointer}</style>')


def _n(x, d=2):
    return '—' if x is None else f'{x:.{d}f}'


def _p(x):
    return '—' if x is None else ('&lt; 0.001' if x < .001 else f'{x:.3f}')


def _table(head, rows):
    return '<table><tr>' + ''.join(f'<th>{h}</th>' for h in head) + '</tr>' + ''.join('<tr>' + ''.join(f'<td>{c}</td>' for c in r) + '</tr>' for r in rows) + '</table>'


def render(r):
    return _find(r) if r['analysis'] == 'find' else _confirm(r)


def _find(r):
    out = ['<!doctype html><html lang="ja"><meta charset="utf-8"><title>crNMF 見つかった関係</title>', STYLE, '<h1>見つかった関係</h1>',
           f'<p>{len(r["groups"])} 群、{r["samples"]} 標本。機能注釈を使わずに {len(r["relations"])} 個の候補を探し、{r["found"]} 個が、分割を用いた内部探索で2群以上に共通しました。'
           f'そのうち {r["different_parts"]} 個は、少なくとも 1 組の群で符号付き寄与パターンが異なります。</p>',
           '<p><small>r は、ある群の読みが、ほかの群の読みにどれだけ付いて動くか（軸の対応と重みを全標本で設定した探索値。独立評価は transfer または holdout を使用）。読みに使う部品は群のあいだで重なりません。p は全候補・全群で補正した値。</small></p>']
    for q in r['relations']:
        out.append(f'<section><h2>候補 {q["id"]}　{"共通" if q["found"] else "共通とは言えない"}</h2>')
        out.append(_table(['群', 'r', '補正後の p', '標本'], [[f'<span class="{"on" if g["shares"] else "off"}">{e(g["name"])}</span>', _n(g['r']), _p(g['p_holm']), g['n']] for g in q['groups']]))
        if q['found']:
            out.append('<h3>部品は同じか</h3>' + _table(['群の組', '担い手の似かた', '幅', '読み'], [[e(p['a']) + ' と ' + e(p['b']), _n(p['similarity']),
                       f'{_n(p["lo"])} 〜 {_n(p["hi"])}', e(LABELS[p['kind']])] for p in q['parts']]))
            out.append('<h3>部品を減らしても残るか</h3>' + _table(['各側から除いた、強い担い手の数'] + [str(v['level']) for v in q['without_strongest']], [['r の平均'] + [_n(v['r']) for v in q['without_strongest']]]))
            out.append(_table(['群ごとに別々に、でたらめに混ぜた箱の数'] + [str(v['level']) for v in q['poured']], [['r の平均'] + [_n(v['r']) for v in q['poured']]]))
            out.append('<details><summary>担い手の名前（照合は最後に）</summary>')
            for g in q['groups']:
                if g['shares']:
                    w = q['programme'][g['name']]
                    out.append(f'<p><b>{e(g["name"])}</b><br>増える側：{e(", ".join(v[0] for v in w["up"][:40]))}<br>減る側：{e(", ".join(v[0] for v in w["down"][:40]))}</p>')
            out.append('</details>')
        out.append('</section>')
    return ''.join(out) + '<p><small>群のあいだで同じ標本から採った細胞は、測定の条件も共有します。共通していることは、群どうしが作用し合うことの証明ではありません。別の資料での確認には confirm を使います。</small></p></html>'


def _confirm(r):
    out = ['<!doctype html><html lang="ja"><meta charset="utf-8"><title>crNMF 別の資料での確認</title>', STYLE, '<h1>別の資料での確認</h1>',
           f'<p>{r["samples"]} 標本。遺伝子を固定し、対象資料で尺度を再計算しました。{len(r["relations"])} 個のうち {r["confirmed"]} 個が確認できました。</p>',
           '<p><small>確認の条件は二つ。2 群以上で補正後の p が基準を下回ること。発現量の似た別の部品で作った「そっくりさん」より強いこと。</small></p>']
    for q in r['relations']:
        out.append(f'<section><h2>関係 {q["id"]}　{"確認" if q["confirmed"] else "確認できない"}</h2>')
        out.append(_table(['群', 'r', '補正後の p', '標本'], [[e(g['name']), _n(g['r']), _p(g['p_holm']), g['n']] for g in q['groups']]))
        if q.get('lookalike_r'):
            a, m, b = q['lookalike_r']
            out.append(f'<p>r の平均 {_n(q["mean_r"])}。そっくりさんは中央 {_n(m)}、90% が {_n(a)} 〜 {_n(b)}（p {_p(q["p_lookalike"])}）。見つかった部品の割合 {q["coverage"]:.0%}。</p>')
        if q.get('class'):
            c = q['class']
            out.append(f'<p>調整した水準差 {_n(c["difference"])}、補正後p {_p(c.get("p_holm"))}。未識別は —、標本 {c["n"][0]} 対 {c["n"][1]}。</p>')
            out.append(_table(['組ごとの r'] + [e(g) for g in c['groups']], [['対照'] + [_n(v) for v in c['r_control']], ['症例'] + [_n(v) for v in c['r_case']]]))
        out.append('</section>')
    return ''.join(out) + '</html>'
