"""Portable aggregate-only HTML."""
from html import escape
from .find_report import _n,_table,STYLE

def render(r):
    def n(x):return _n(x,3)
    def h(s):return escape(str(s))
    if r['analysis']=='readback':
        return ('<!doctype html><html lang="ja"><meta charset="utf-8"><title>crNMF 2.1　時点間の読み替え</title>'+STYLE+
                '<h1>時点間の読み替え</h1><p>同じ特徴を取り除いて残りから予測した。誤差増は同じ予測対象に対して、後の時点の情報で予測すると悪化する量。生物学的な代替余力は未測定。</p>'+
                _table(['時点','符号一致','関係の形','前の対象で誤差増','後の対象で誤差増','尺度調整後の増加','判定'],
                [[str(a['t0'])+' → '+str(a['t1'])]+[n(a['values'][k]) for k in ('signed','geometry','getting_worse_pre','getting_worse_post')]+
                [' / '.join(map(n,a['normalized_delta'])),'候補' if a['candidate'] else '保留'] for a in r['transitions']])+'</html>')
    out=['<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
         '<title>crNMF 2.1　固定した関係の検証</title>',STYLE,'<style>body{line-height:1.85}section{overflow:auto}td,th{white-space:nowrap}summary{color:#16716b}h1{line-height:1.5}table{min-width:65%}</style>',
         '<h1>crNMF 2.1　固定した関係の検証</h1>',
         f'<p>学習 {r["source_n"]} 人、評価 {r["subjects"]} 人。遺伝子・係数・読み取り尺度を学習側で固定した。r は各群と自群を除いた合成値の相関の平均。未推定は —。</p>']
    if r['iid_screen_only']:out.append('<p>個体重複または測定ブロックあり。個体独立を仮定した下限は参考値に限定。診断差の推定には別途、設計の点検を行う。</p>')
    out.append(f'<p>独立個体を仮定できる場合、{r["family"]} 比較の片側同時下限が {r["threshold"]} を超える第1パネルが2群以上で、関係を支持とする。支持なしと保留はどちらも不在を意味しない。</p>')
    label=dict(supported='支持',descriptive='記述',unresolved='保留')
    out.append(_table(['軸','利用群','平均 r','全群測定人数','判定'],[[q['id'],q['readable'],n(q['mean_r']),q['complete_n'],label[q['relation_status']]] for q in r['axes']]))
    for q in r['axes']:
        out.append(f'<section><h2>軸 {q["id"]}</h2>')
        out.append(_table(['群','人数','r','各順位の r','独立仮定の下限'],[[h(g['name']),g['n'],n(g['r']),' / '.join(n(a) for a in g['series']),' / '.join(n(p['lower']) for p in g['panels'])] for g in q['groups']]))
        if 'parallel' in q:
            p=q['parallel']
            out.append('<h3>全群同時に別の遺伝子へ替える</h3><p>同順位だけでの連動　'+' / '.join(n(x) for x in p['means'])+'</p>')
            if p.get('cross_panel'):
                out.append(_table(['他群＼自群']+[str(i+1) for i in range(len(p['means']))],[[i+1]+[n(x) for x in line] for i,line in enumerate(p['cross_panel'])]))
        if 'exchange' in q:
            x=q['exchange']
            out.append(f'<h3>2群の読み方を交換</h3><p>比較可能 {x["eligible"]} 組。本来 {n(x.get("own"))}、交換後 {n(x.get("swapped"))}、差 {n(x.get("gap"))}。</p>')
            if x.get('interval'):out.append('<p>差の条件付き95%区間　'+' 〜 '.join(n(v[2]) for v in x['interval'])+'</p>')
            out.append(_table(['群の組','人数','差','寄与の集中','向き','強さ'],[[' × '.join(h(t) for t in v['pair']),v.get('n','—'),n(v.get('gap'))]+[h(v.get('support',{}).get(k,'—')) for k in ('support','orientation','strength')] for v in x['pairs']]))
        if 'level' in q:
            v=q['level']
            out.append('<h3>診断による平均水準の差</h3>')
            if v['status']=='hold':out.append('<p>保留　'+h(' / '.join(v['reasons']))+'</p>')
            else:out.append('<p>差 '+n(v['estimate'])+'　95%区間 '+' 〜 '.join(map(n,v['ci']))+'　Holm p '+n(v['p_holm'])+'</p>')
        out.append('</section>')
    return ''.join(out)+'<p>読み替えは測定情報の冗長性に関する評価。生体内の代替や時間順序には別の観測を要する。全設定は result.json 参照。</p></html>'
