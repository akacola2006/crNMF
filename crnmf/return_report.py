"""Portable reports. The primary result is the guarded decision, never a raw event count."""
from html import escape
import json
from . import __version__
from .report import _CSS
LABEL=dict(relation='関係',carrier='担い手の配置',coupling='符号付き対応',amplitude='振幅',output='外部出力')
D=dict(retained_on_tested_loads='検証した負荷で再復帰',failed_on_tested_load='検証した負荷で未復帰',
       unbounded_measurement_error='誤差上限なし・保留',undetermined='保留',not_identifiable='設計上判定不能',
       returned='再接近',persistent='終点で乖離',no_departure='離脱なし',off_schedule='時点不一致',unreadable='読取不能',
       uncertain='保留',baseline_shift='基準ずれ',below_limit='残差の上限が基準未満',above_limit='残差の下限が基準超過',
       incompatible='仮定と矛盾',indeterminate='保留',no_target='対象方向なし')
def fmt(x):return '—' if x is None else f'{x:.3f}'
def render(r):
    if r['analysis']=='probes':
        title='未試験方向に残りうる変化'
        body=f"<aside><b>{D[r['decision']]}</b><p>最悪方向の残差倍率　{fmt(r['lower'])} 〜 {fmt(r['upper'])}　／　基準 {fmt(r['limit'])}</p></aside>"
        body+=f"<p>負荷数 {r['n_probes']}　対象次元 {r['target_dim']}　作用素ノルム上限 {fmt(r['norm_bound'])}　測定誤差上限 {fmt(r['error_bound'])}</p>"
        body+='<p>同じ時点・尺度・線形応答を仮定した範囲です。仮定がデータと整合するか、下の compatibility もご確認ください。</p>'
    else:
        title='初回の再接近と再負荷後の復帰'
        cert=r['certificate']
        headline='　'.join(D[k]+' '+str(v) for k,v in cert['counts'].items())
        body=f'<aside><b>{LABEL[r["primary"]]}の判定　{headline}</b><p>同一の測定系と誤差の上限を仮定。未知の負荷や生物学的機能まで一般化できません。</p></aside>'
        s=r['settings']
        body+=f"<p>指定指標　{LABEL[r['primary']]}　／　独立単位の申告 {r['independent_units']}　／　時点 {len(r['times'])}　／　負荷記録 {r['shape'][1]}</p>"
        body+=f"<p>離脱距離 ≥ {s['away']}、再接近距離 ≤ {s['near']}、初期変位に対する残差 ≤ {s['fraction']}。終盤 {s['sustain']} 点を使用。</p>"
        body+='<h2>初回の観測</h2><div class="table"><table><tr><th>指標</th><th>再接近</th><th>終点で乖離</th><th>読取不能</th><th>その他</th></tr>'
        for k,a in r['summary'].items():
            n=[a['index'].get(y,0) for y in ('returned','persistent','unreadable')]
            body+=f'<tr><td>{LABEL[k]}</td>'+''.join(f'<td>{v}</td>' for v in n+[a['n']-sum(n)])+'</tr>'
        body+='</table></div><h2>各測定単位の記録</h2><p>距離は初回の開始点に対する値です。許容幅は、同じ判定が成り立つ指定指標の一律誤差半径です。</p>'
        for x in r['detail'][:100]:
            b=x['primary_certificate']
            body+=f"<details><summary>単位 {x['unit']}　{D[b['decision']]}　許容幅 {fmt(b['tolerance'])}</summary><div class='table'><table><tr><th>指標と負荷番号</th>"
            body+=''.join(f'<th>{v:g}</th>' for v in r['times'])+'<th>観測</th><th>残差比</th><th>面積</th></tr>'
            for k,a in x['tracks'].items():
                for j,v in enumerate(a['episodes']):
                    body+=f"<tr><td>{LABEL[k]} {j+1}</td>"+''.join(f'<td>{fmt(t)}</td>' for t in v['distance'])
                    body+=f"<td>{D[v['state']]}</td><td>{fmt(v['residual'])}</td><td>{fmt(v['area'])}</td></tr>"
            body+='</table></div></details>'
        body+='<p>上表は最大100単位です。JSON の repeat は誤差判定前の観測、certificate が誤差を考慮した指定指標の最終判定です。初回が同じでも次の負荷への反応は異なり得ます。</p>'
    raw=escape(json.dumps(r,indent=2,ensure_ascii=False,allow_nan=False))
    return f"""<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>{_CSS}</style><main><header><small>crNMF　/　{__version__}　　研究用</small><h1>{title}</h1></header>{body}<details><summary>全項目を確認する</summary><pre>{raw}</pre></details></main></html>"""
