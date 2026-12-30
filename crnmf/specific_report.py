"""Japanese page for specific.py. No scripts, no external files."""
from .report import _CSS, _e, _h, _notice, _p, _table

ROWS = {'target': '目的の遺伝子群', 'alike': '似た遺伝子（同じ発現量、同じなびき方）', 'specific': '固有の分（目的 − 似た遺伝子）', 'pattern': '全体のなびき方の強さ'}


def _part(r):
    f = lambda v: f'{v + 0.:+.3f}'.replace('-0.000', '+0.000')
    p = lambda v: '< 0.001' if v < .001 else f'{v:.3f}'
    rows = [(ROWS[k], f(c['control']), f(c['case']), f"{f(c['difference'])} [{f(c['interval'][0])}, {f(c['interval'][1])}]", p(c['p']),
             '—' if c['same_conditions'] is None else f"{f(c['same_conditions']['difference'])} (p {'' if c['same_conditions']['p'] < .001 else '= '}{p(c['same_conditions']['p'])})") for k, c in r['change'].items()]
    return _table(['', '対照', '症例', '差と95%の範囲', 'p', '測定条件をそろえた差'], rows)


def render(r):
    s = r['change']['specific']
    body = [f'<header><small>crNMF {_e(r["version"])}</small><h1>{_e(r["label"])}</h1></header>',
            _p(f"症例 {r['donors']['case']} 人、対照 {r['donors']['control']} 人。数値は、錨の RNA が1%動くとき、その遺伝子が何%動くか（核と核の間の比較）。"),
            _p('似た遺伝子は、比べていない人たちで選んだ。' + ('別のコホートの対照を使った。' if r['learned_in'] == 'other cohorts' else '対照を二つに分け、もう一方で選んだ。')), _part(r),
            _p(f"固有の分を、似た遺伝子から同じ数だけ選んだ組と比べた p は {s['p_genes']:.3f}。人の間の p と、この p の両方が基準を下回ったときだけ「固有」とする。")]
    for k, v in (r['by_cohort'] or {}).items():
        body += [_h(f'{k}：{v["label"]}'), _part(v)]
    body.append(_notice('読み方', '核の深さ、核の数、錨の量をそろえると差が消えるなら、病気ではなく測定条件の違いかもしれない。', True))
    body.append('<footer>核の間の連動についての判定であり、速度、機能、原因は示さない。</footer>')
    return ('<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>crNMF 固有か共通か</title><style>{_CSS}</style><main>{"".join(body)}</main></html>')
