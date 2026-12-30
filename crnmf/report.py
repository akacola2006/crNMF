"""Self-contained, script-free Japanese views over aggregate results."""
import html
import json
import math


_CSS = """
:root{color-scheme:light;--paper:#f4f6f5;--ink:#142e38;--muted:#526771;--line:#dce5e3;--sea:#126c64}
*{box-sizing:border-box}
body{background:var(--paper);color:var(--ink);margin:0;font:16px/1.75 system-ui,"Yu Gothic",Meiryo,sans-serif;
  font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
main{max-width:1032px;padding:36px 24px 64px;margin:auto}
header{border-top:4px solid var(--sea);padding:20px 0 4px}
header small{font-size:13px;letter-spacing:.13em;font-weight:700;color:var(--sea)}
h1{font-size:clamp(25px,4vw,36px);line-height:1.4;margin:.6em 0}
h2{margin:32px 0 10px;font-size:20px;line-height:1.5}
p{margin:.6em 0}aside{padding:18px 22px;border-left:4px solid var(--sea);
  background:#e2f0ed;border-radius:0 10px 10px 0}
aside b{font-size:19px;line-height:1.55}aside p{margin:.25em 0 0;font-size:15px}
.watch{background:#fff1d8;border-color:#aa6315;color:#613c13}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,202px),1fr));gap:12px;margin:20px 0}
.card,.table,figure,details{background:white;border:1px solid var(--line);border-radius:12px}
.card{padding:15px 18px}.card b{display:block;font-size:24px;line-height:1.5}
.card span,.note,figcaption,footer{color:var(--muted);font-size:14px}
.table{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px}
td,th{padding:11px 14px;text-align:right;white-space:nowrap}
td:first-child,th:first-child{text-align:left;white-space:normal;min-width:130px}
thead th{background:#e8eeed;color:#344f56}
tbody tr+tr{border-top:1px solid var(--line)}
figure{margin:12px 0;padding:14px 19px}figcaption{margin-bottom:8px}
.bar{display:grid;grid-template-columns:minmax(90px,1fr) 3.5fr 75px;align-items:center;gap:12px;margin:6px 0}
.bar span{font-size:14px}.bar b{text-align:right;font-size:15px}
.track{background:#e9eeed;height:13px;border-radius:3px;overflow:hidden}
.track i{background:var(--sea);height:100%;display:block}.bar:nth-child(odd) i{background:#4977a4}
details{margin-top:28px;padding:12px 18px}summary{cursor:pointer;font-weight:bold}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px;line-height:1.6}
footer{margin-top:25px;border-top:1px solid var(--line);padding-top:10px}
@media(max-width:600px){main{padding:16px 14px 40px}.bar{gap:6px}td,th{padding:9px}.card{padding:10px 14px}}
@media print{body{background:white}main{padding:0}.table{overflow:visible}td,th{white-space:normal;padding:6px}
figure,aside,.card,tr{break-inside:avoid}h2{break-after:avoid}details{display:none}
*{print-color-adjust:exact}}
"""


def _e(x):
    return html.escape(str(x) if x is not None else "—", quote=True)


def _num(x):
    if x is None:
        return "—"
    return format(x, ".5g")


def _pct(x):
    return "—" if x is None else f"{x:.1%}"


def _frac(x, n):
    return f"{x} / {n}" if n and x is not None else "—"


def _p(text, style="note"):
    return '<p class="' + _e(style) + '">' + _e(text) + '</p>'


def _h(text):
    return "<h2>" + _e(text) + "</h2>"


def _notice(title, detail, caution=False):
    cls = ' class="watch"' if caution else ""
    return f"<aside{cls}><b>{_e(title)}</b><p>{_e(detail)}</p></aside>"


def _cards(*items):
    return '<div class="cards">' + "".join(
        f'<div class="card"><span>{_e(k)}</span><b>{_e(v)}</b></div>' for k, v in items
    ) + "</div>"


def _table(headers, data):
    head = "".join(f'<th scope="col">{_e(x)}</th>' for x in headers)
    rows = "".join("<tr>" + "".join(f"<td>{_e(x)}</td>" for x in row) + "</tr>" for row in data)
    return ('<div class="table"><table><thead><tr>' + head + '</tr></thead><tbody>'
            + rows + '</tbody></table></div>')


def _bars(label, items):
    out = []
    for key, x in items:
        if x is None:
            continue
        width = f"{min(1., max(0., float(x))) * 100:.5f}"
        out.append(f'<div class="bar"><span>{_e(key)}</span>'
                   f'<div class="track"><i style="width:{_e(width)}%"></i></div>'
                   f'<b>{_e(_pct(x))}</b></div>')
    if not out:
        return ""
    return "<figure><figcaption>" + _e(label) + "</figcaption>" + "".join(out) + "</figure>"


def _summary(g, key, fmt=_num):
    d = g.get(key, {})
    if not d.get("n"):
        return "—"
    a, b = d["quartiles"]
    return f"{fmt(d['median'])}  [{fmt(a)}, {fmt(b)}]"


def _relation(r):
    d = r["decision"]
    groups = r["groups"]
    names = {"control": "保留対照", "case": "症例"}
    status = d["status"]
    caution = status == "not_confirmed" or bool(d.get("reasons"))
    headline = {
        "not_confirmed": "判定保留　比較の前提を確認できません",
        "both": "関係のずれと混合への弱さの両方で群差を検出",
        "relation_difference": "関係のずれで群差を検出",
        "mixing_difference": "混合への弱さで群差を検出",
        "no_detection": "今回の条件で群差を検出できませんでした",
    }.get(status, "判定を確認してください")
    reasons = {
        "unstable_dictionary": "辞書の再現性が基準未満",
        "insufficient_evaluation": "評価できる個体が不足",
        "control_preservation_unconfirmed": "保留対照での関係の保存率が所定の水準に達することを確認できない",
    }
    why = "。".join(reasons.get(x, x) for x in d.get("reasons", []))
    if caution:
        detail = (why + "。" if why else "") + "群間比較の数値が出ていても、関係の喪失は主張できません。"
    elif status == "no_detection":
        detail = "同等性や、変化が存在しないことの証明にはなりません。"
    else:
        detail = "固定した読み出しと分割に条件づけた個体間の差です。機能の低下や因果関係の判定は含みません。"
    out = [_notice(headline, detail, caution),
           _cards(("発見に使用した対照", _frac(r["discovery_complete"], r["discovery_total"])),
                  ("評価できた対照 / 症例", f"{d['n_control']} / {d['n_case']}"),
                  ("全区分で許容内の対照", _frac(d["controls_preserved"], d["n_control"])),
                  ("対照保存率の片側下限", _pct(d["one_sided_lower"])))]
    labels = ("control", "case")
    gs = [groups[x] for x in labels]
    base = "区分ごとに等重み" if r["base"] == "equal" else "各区分の標本数に比例"
    a, b, c, e = r["quad"]
    out += [_h("固定した関係と比較条件"),
            _p(f"R = (M[{a},{c}] × M[{b},{e}]) / (M[{a},{e}] × M[{b},{c}])。"
               "M はプログラムのスコアの積を各区分で平均した値です。列番号は0始まりです。", ""),
            _table(("項目", "設定・集計"), [
                ("プログラム数 / 読み出し", f"{r['k']} / {r['readout']}"),
                ("使用可能な候補 / 探索候補", _frac(r["usable_count"], r["search_count"])),
                ("基準 log R / 発見時の最大偏差", _num(r["reference_log"]) + " / " + _num(r["training_radius_log"])),
                ("許容倍率 / 対数での許容幅", _num(r["factor"]) + " / ±" + _num(math.log(r["factor"]))),
                ("基準組成", base), ("辞書の最低一致度", _num(r.get("min_stability"))),
            ]),
            _p("比較した区分　" + "、".join(map(str, r["kinds"]))),
            _h("保留個体での関係のずれ"),
            _table(("群", "対象", "標本不足", "非正の積平均", "評価可", "基準組成で許容内", "全混合で許容内"),
                   [(names[x], g["total"], g["incomplete"], g["nonpositive"], g["usable"],
                     g.get("baseline_within"), g.get("all_mixtures_within")) for x,g in zip(labels, gs)]),
            _p("基準組成は各個体の出発点です。「全区分」は各区分を単独で調べた場合、「全混合」はそれらのあらゆる混合を含めた場合です。"),
            _bars("各個体の出発点の比を保てる置換割合の中央値　0〜100%",
                  [(names[x], g.get("local_radius", {}).get("median")) for x,g in zip(labels, gs)]),
            _table(("個体別の中央値［第1、第3四分位］", "保留対照", "症例"),
                   [(title, *[_summary(g, key, fmt) for g in gs]) for key, title, fmt in [
                       ("baseline_log", "出発点の log R", _num),
                       ("maximum_deviation", "区分単独での最大偏差", _num),
                       ("global_drift", "全混合での最大偏差", _num),
                       ("local_radius", "個体自身が基準の置換割合", _pct),
                       ("local_radius_uncorrected", "同（細胞数による誤差を除く前）", _pct),
                       ("reference_radius", "共通基準での置換割合", _pct)]]),
            _p("偏差は共通の基準 log R に対する絶対値です。置換割合は、任意の混合に入れ替えても指定の倍率内に留まる割合です。"
               "共通基準での置換割合は出発点が許容内の個体に限ります。生物学的な代替能力の判定には別の測定が必要です。")]
    comp = d.get("comparison")
    if comp:
        same = d.get("cells_per_kind_compared")
        out += [_h(("参考値　" if caution else "") + "症例平均から保留対照平均を引いた差"),
                _p("細胞数の違いを差と取り違えないよう、比較のときだけ全個体の細胞数を区分ごとにそろえました（"
                   + "、".join(f"{k} {n}" for k, n in zip(r["kinds"], same)) + f"）。間引きは {comp.get('thinnings', 1)} 通り行い、差と区間は平均、p は中央値の2倍です。" if same else "細胞数は全個体で同じか、そろえずに比較しています。"),
                _table(("指標", "平均差", "個別95%区間", "片側 maxT 補正 p"), [
                    (name, _num(comp["difference"][i]), " 〜 ".join(map(_num, comp["pointwise_ci95"][i])),
                     _num(comp["p_maxT"][i])) for i, name in enumerate(("区分単独での最大偏差", "1 − 個体自身が基準の置換割合"))]),
                _p("正の差が症例側でのずれの増大・置換割合の低下に対応します。置換割合の差は0〜1の尺度です。"
                   f"個体ラベルを{'全列挙' if comp['exact'] else '無作為置換'}（{comp['permutations']}通り）。"
                   f"2指標で最大統計量を使用。区間は個体単位の再標本化{comp['bootstrap']}回で、同時区間ではありません。"
                   "検定には帰無仮説の下での個体ラベルの交換可能性が必要です。")]
    return "個体間の関係と混合への耐性", "".join(out)


def _capacity(r):
    names = {"point": "数値上の一点", "unbounded": "上限なし", "interval": "区間"}
    targets = r["targets"]
    single = sum(x["status"] == "point" for x in targets)
    unknown = any(x["status"] == "unbounded" for x in targets)
    if unknown:
        headline = "上限を決められない対象があります"
    elif single < len(targets):
        headline = "測定と両立する値に幅があります"
    else:
        headline = "指定条件のもとで対象の支持値が一点に定まりました"
    out = [_notice(headline, "支持値は方向を指定したときの内積の最大値です。実現した応答だけでは、その値が上限かどうか分かりません。",
                   single < len(targets)),
           _cards(("状態 / 役割", f"{r['states']} / {r['roles']}"), ("通常の応答", r["observed_count"]),
                  ("校正した最大値", r["calibrated_count"]), ("校正行列の階数", r["calibrated_rank"])),
           _h("観測と両立する支持値の範囲"),
           _table(("対象", "下限", "上限", "識別", "追加測定の候補"),
                  [(x["name"], _num(x["lower"]), "∞" if x["upper"] is None else _num(x["upper"]),
                    names.get(x["status"], x["status"]), x.get("next_measurement")) for x in targets]),
           _p("区間は固定した関与量と容量モデルに条件づけた可能範囲です。信頼区間ではありません。"
              "支持値が一点に決まっても、役割ごとの容量すべてが分かるとは限りません。")]
    if any("fixed by input" in note for note in r.get("notes", [])):
        out.append(_p("役割の容量を入力で固定した計算です。これらの容量をデータから推定した結果ではありません。"))
    if any("upper limits" in note for note in r.get("notes", [])):
        out.append(_p("外部から指定した容量上限を仮定しています。"))
    rows = [(x["name"], c["name"], "∞" if c["worst_width"] is None else _num(c["worst_width"]))
            for x in targets for c in x.get("candidates", [])]
    if rows:
        out += [_h("次の測定でどこまで絞り込めるか"),
                _table(("対象", "追加候補", "測定後に残り得る最大幅"), rows),
                _p("役割を外す前に上限の校正測定を1件追加すると仮定します。測定値が未知でも保証できる幅を比較し、"
                   "小さいほど識別に有効とします。改善を保証できる候補がなければ提案欄は空欄です。")]
    if r.get("demands"):
        out += [_h("既知の容量で引き受けられる要求"),
                _table(("要求", "最大倍率"), [(x["name"], _num(x["max_multiplier"])) for x in r["demands"]]),
                _p("倍率は指定した要求の形を保ったまま達成できる大きさです。1が要求を満たす境目です。境目付近は丸めと計算誤差に注意してください。")]
    return "未測定の代替能力", "".join(out)


def _pooling(r):
    bracket = r["replacement_fraction"]
    valid = r["status"] == "estimated" and bracket is not None
    fixed = r["center"] == "fixed"
    anchor = math.log(r["target_ratio"]) if fixed else r["current_log_ratio"]
    t = math.log(r["factor"])
    lo, hi = r["range_log"]
    if valid:
        intro = _notice("出発点は許容範囲内です", "置換割合は、混合先をどのように選んでも許容範囲を保てる上限を示します。")
    else:
        intro = _notice("出発点ですでに基準の範囲外です", "置換割合は定義できません。置換可能な割合が0%と決まったわけではありません。", True)
    out = [intro,
           _cards(("出発点の log R", _num(r["current_log_ratio"])), ("基準", "固定値" if fixed else "出発点"),
                  ("許容倍率", _num(r["factor"])))]
    if valid:
        out += [_bars("許容範囲内に収まる置換割合の数値下限　0〜100%", [("置換可能", bracket[0])]),
                _p(f"置換割合の数値的な下限・上限　{bracket[0]:.9g} 〜 {bracket[1]:.9g}。"
                   "数値探索の幅であり、信頼区間でも生物学的な予備力でもありません。")]
    out += [_h("混合で変わる比の範囲"),
            _table(("log R", "最小", "最大"), [("基準の許容範囲", _num(anchor-t), _num(anchor+t)),
                                                ("指定した混合全体", _num(lo), _num(hi))]),
            _p("R = AB / (CD)。4つの積平均を先に混ぜてから比を計算します。範囲は指定した混合条件に限られます。")]
    return "混合後にも保たれる比", "".join(out)


def _legacy(r):
    status = r["status"]
    ok = status == "ok" and r.get("p") is not None
    title = {"no_relation": "発見対照で基準を通過した関係がありません",
             "unavailable": "指定の旧版パッケージを利用できません",
             "insufficient": "評価の条件が揃いません"}.get(status, "現段階では判定できません")
    if ok:
        title = "保留個体でずれと散らばりを合わせて検定しました"
    note = ("個体単位の置換検定です。個々の関係の喪失や原因を特定する検定ではありません。"
            if ok else "群間検定の結論は得られていません。関係が存在しないと結論づけることもできません。")
    out = [_notice(title, note, not ok),
           _cards(("プログラム数", r["k"]), ("発見した関係", r["n_relations"] if status in ("no_relation", "ok") or r["n_relations"] else None),
                  ("群間検定の p", _num(r.get("p")) if ok else "未判定"))]
    if not ok:
        out.append(_p(r.get("reason")))
    if r["mode"] == "original":
        out.append(_notice("旧版の学習条件", "辞書と読み出しの学習に評価個体も含まれます。独立した外部評価ではありません。", True))
    else:
        out.append(_p("発見対照だけで辞書と読み出し、分散の除外基準を固定しました。"))
    if r.get("usage"):
        out += [_h("解析対象と利用数"),
                _table(("群", "個体", "個体 × 区分", "観測行"),
                       [(name, *[_frac(u["used_"+key], u[key]) for key in ("donors", "groups", "cells")])
                        for role, name in [("reference", "発見対照"), ("control", "保留対照"), ("case", "症例")]
                        for u in [r["usage"][role]]]),
                _p("各欄は利用数 / 入力数です。解析が途中で止まった場合、処理前の利用数は0のままです。")]
    if r.get("relations"):
        out += [_h("発見した関係"),
                _table(("番号", "κ", "漏れの推定", "発見時の p", "保留対照の比", "症例の比"),
                       [(j, *[_num(x.get(key)) for key in ("kappa", "leak", "discovery_p", "share_control", "share_case")])
                        for j,x in enumerate(r["relations"], 1)]),
                _p("κ は各項の変動に対し相殺されずに残る変動の尺度です。誤差を差し引くので負になる場合があります。"
                   "発見時の p は群間検定の p と区別してください。")]
    return "旧版 1.0 の収支検定", "".join(out)


def render(result: dict) -> str:
    """Render a JSON-compatible aggregate dictionary, without external assets."""
    if not isinstance(result, dict):
        raise TypeError("Expected an aggregate result dictionary")
    if result.get("analysis") == "relation_and_pooling":
        title, body = _relation(result)
    elif {"targets", "calibrated_rank", "observed_count"} <= result.keys():
        title, body = _capacity(result)
    elif {"range_log", "replacement_fraction"} <= result.keys():
        title, body = _pooling(result)
    elif {"n_relations", "mode", "usage"} <= result.keys():
        title, body = _legacy(result)
    else:
        title = "解析結果"
        body = _notice("この形式は自動解釈の対象外です", "下の JSON で結果を確認してください。", True)
    raw = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    return (
        '<!doctype html><html lang="ja"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'; base-uri \'none\'">'
        f'<title>{_e(title)} | crNMF</title><style>{_CSS}</style></head><body><main>'
        f'<header><small>crNMF　/　1.3　　研究用</small><h1>{_e(title)}</h1></header>'
        + body + '<details><summary>解析結果の全項目を表示（JSON）</summary><pre>'
        + _e(raw) + '</pre></details><footer>crNMF 1.3　　数値は表示上丸めています。'
        '「—」は未算出または該当なし。対数の底は e です。</footer></main></body></html>'
    )
