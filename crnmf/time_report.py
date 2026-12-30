"""Portable report for relational trajectories."""
from html import escape as e
import json

def line(values,base=0,limit=None):
    a=min(0,min(values));b=max(max(values),.01) if limit is None else limit
    pt=' '.join(f'{20+420*i/(len(values)-1):.3f},{85-70*(v-a)/(b-a):.3f}' for i,v in enumerate(values))
    dots=''.join(f'<circle cx="{20+420*i/(len(values)-1):.3f}" cy="{85-70*(v-a)/(b-a):.3f}" r="3" fill="#ad4b27"><title>{v:.4f}</title></circle>' for i,v in enumerate(values))
    return f'<svg viewBox="0 0 460 100" aria-label="系列の変化"><path d="M20 85H440" stroke="#ccd7db"/><polyline points="{pt}" stroke="#146858" stroke-width="2.6" fill="none"/>{dots}</svg>'

def render(r):
    a,b,c=r['indices'];q=r['evaluation'] or r['discovery']
    flag={'replicated_shape_pattern':'保留単位で基準を満たした','not_confirmed':'保留単位で未確認','descriptive':'単一系列の記述','sensitive':'測定の条件で判定が変わる'}[r['status']]
    unit='順序を付けた状態。時間的回復とは解釈できない。' if r['clock']=='ordered_state' else '実時間として指定された軸。因果や機能回復は別の検証が必要。'
    lim=r['limits']
    t=r['times'];slots=' → '.join(f'{x:g}' for x in r['selected_times'])
    data=r['median_distance'][a]
    def part(label,x):
        return f'<h3>{e(label)}</h3>'+line(x)+'<div class="series">'+'　'.join(f'{v:.3f}' for v in x)+'</div>'
    extras=part('同じ時点を基準にした形状距離',data)+part('元の広がりに対する対数倍率',r['median_log_scale'])
    if r['pair_specific']:
        extras+=part('各点に固有の距離成分を除いた関係の類似度',r['pair_specific']['similarity'])
    key=r['ending_metrics']
    if 'stress_checks' in r:
        extras+='<h3>時点を固定した感度点検</h3>'
        if not r['stress_checks']:extras+='<p>追加の測定条件なし。頑健性は未評価。</p>'
        for label,test in r['stress_checks'].items():
            extras+=part(str(label)+('　基準内' if test['passes'] else '　基準外'),test['from_start'])
        if r.get('stress_status')=='sensitive':extras+='<b>測定条件で結果が変わる。戻りの解釈は保留。</b>'
    if r.get('feature_shares'):
        m=r['feature_shares']
        extras+=f'<h3>各列が担うばらつきの割合</h3>開始時との全変動距離　途中 {m["displaced_mass_at_excursion"]:.3f}　終点 {m["displaced_mass_at_end"]:.3f}'
        for k,n in [('gained','増えた列'),('lost','減った列'),('reapproached','開始時の割合に近づいた列')]:
            if k in m:extras+='<p>'+n+'　'+'、'.join(e(v['name']) for v in m[k])+'</p>'
    number=lambda x: '未評価' if x is None else f'{x:.3f}'
    after=('選ばれた時間と関係を固定し、残りの単位で評価した。戻りの割合の片側下限は '+number(r['one_sided_lower'])+'。') if r['evaluation'] else '同じ系列で候補を選んだ。しきい値を超えても独立の確認にはならない。'
    cards=[]
    for l in r['local_motifs']:
        state='記述' if l['confirmed'] is None else ('確認' if l['confirmed'] else '未確認')
        way='離れる' if l['direction']=='apart' else '近づく'
        label=e(str(l['left']))+' × '+e(str(l['right']))
        marks=' → '.join(f'{x:g}' for x in l['times'])
        cards.append(f'<aside><b>{label}</b><p>{way}　{marks}</p>'+line(l['median_path'])+
                     f'<div>{state}　{l["hits"]}/{l["units"]}　下限 {number(l["simultaneous_lower"])}</div></aside>')
    return f"""<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>関係の時間変化 | crNMF</title><style>body{{margin:auto;max-width:920px;padding:3vw;background:#f5f5ef;color:#1b3142;font:16px/1.8 'Yu Gothic UI',sans-serif}}
h1,h2,h3{{line-height:1.45}}small,b{{color:#106754}}section,aside{{background:white;padding:16px 22px;margin:15px 0}}svg{{width:100%;max-height:175px}}
.series,pre{{font-size:14px;overflow:auto}}article{{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(255px,1fr))}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}aside{{margin:0}}h2{{margin-top:32px}}</style>
<small>crNMF　1.1　 /　関係の時間変化</small><h1>{flag}</h1>
<p>{unit} {after}</p>
<section><b>候補　{slots}</b><h2>距離 {q['median_departure']:.3f} → {q['median_end_distance']:.3f}</h2>
<p>一度離れた単位は {q['excursions']}/{q['units']}。そのうち形が戻った単位は {q['returns']}。初めから差の小さい単位は戻りに含めない。離脱基準 ≥{lim['departure']:g}、再接近基準 ≤{lim['return_limit']:g}。候補 {r['triplets_examined']} 組を評価。</p>
<p>最終比較で列の名前を固定した距離 {number(key.get('labeled'))}。列の並べ替えを許した距離 {number(key.get('permuted'))}。形が戻り、かつ列を固定すると距離が残る単位 {r['shape_back_but_labeled_far'] if r['aligned_features'] else '未評価'}。</p></section>
<h2>全体の軌跡</h2><p>順序 {'　'.join(f'{x:g}' for x in t)}。横の間隔は等間隔。各図は別の縦軸で、数値は各時点の中央値。</p>
<section>{extras}</section><h2>個別の関係が変わる時点</h2>
<p>各ペアの距離の二乗を、その時点の全ペア平均で割った。候補ごとに時点と向きを選ぶ。図は全体の戻りと別に選んだ候補。下限は保留単位があるときだけ計算し、表示候補数で補正。</p>
<article>{''.join(cards) if cards else '個別表示なし'}</article>
<p>形状距離は位置と全体の尺度を除き、列方向の直交変換を許す。比較対象の行とその順序を揃えること。関係が同じでも、生物学的な担い手の交代とは限らない。</p>
<details><summary>全体の距離行列と解析設定</summary><pre>{e(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False))}</pre></details></html>"""
