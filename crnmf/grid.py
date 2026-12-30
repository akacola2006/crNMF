"""The 3 x 3 table: what happened to the relation, and what happened to its carriers. Unit by unit, never averaged first."""
import numpy as np
from . import __version__
from .dual import NAMES, STATES, outlying, read_unit, _noise_scale, canonical_features
from .pairs import compare
from .inference import lower_rate

LABELS = {'stable': '安定', 'absorbed': '揺れの吸収', 'carried_over': '行の関係を維持、列の配置は変化',
          'lapse': '関係だけの一時的な離れ', 'restored': '復元', 'reorganized': '関係が戻り、列の配置は変化',
          'hidden_loss': '隠れた喪失', 'apparent_recovery': '見かけの復元', 'persistent_change': '持続的な変化',
          'link_lapse': 'つなぎ方だけの一時的な離れ', 'reversed': '反転に近い対応（両配置は許容内）',
          'rewired': '対応の変化（両配置は許容内）',
          'relation_kept': '関係は保たれる（担い手は未定）', 'relation_returned': '関係は戻る（担い手は未定）',
          'relation_left': '関係は失われたまま（担い手は未定）', 'undecided': '判定できない（精度不足）',
          'unreadable': '関係が読み取れない'}
DEFAULT = dict(base=0, end=None, limit=.8, alpha=.05, folds=12, resample='columns', aligned=True, seed=0)


def _array(x, name):
    a = np.asarray(x, float)
    if not np.isfinite(a).all():
        raise ValueError(f'{name} holds missing or infinite values')
    return a


def suspects(frames, strata, quality, base, step, seed, names=None):
    """Which rows make the relation look different at `step`: rise in similarity when a row is left out,
    and rows whose declared quality stands apart from their stratum."""
    A, B = frames[base], frames[step]
    s = _noise_scale(A, B)
    N = None if strata is None else (np.asarray(strata)[:, None] == np.unique(strata)[None, 1:]).astype(float)
    n = len(A)

    def sim(k):
        return compare(A[k], B[k], None if N is None else N[k], s[k], blocks=3, seed=seed)['relation']['similarity']
    full = sim(np.arange(n))
    gain = np.array([sim(np.delete(np.arange(n), i)) - full for i in range(n)]) if n > 6 else np.zeros(n)
    bad = np.zeros(n, bool)
    if quality is not None:
        far = outlying(quality, strata)
        bad = far[base] | far[step]
    order = np.argsort(-np.where(np.isfinite(gain), gain, -np.inf))[:3]
    name = (lambda i: str(names[i])) if names is not None else (lambda i: f'R{i + 1}')
    return dict(outlying_quality=[name(i) for i in np.flatnonzero(bad)],
                raises_similarity_when_left_out=[dict(row=name(i), gain=float(gain[i])) for i in order if gain[i] > .02])


def analyze(data, options=None):
    """data: frames [time, row, column] or [unit, time, row, column] (or lists), times; optional unit_ids, anchors,
    strata [row] or [unit, row], qc [(unit,) time, row (, covariate)], feature_names.
    Options: base, end, limit, alpha, folds, resample ('columns' or 'rows'), aligned, seed."""
    s = {**DEFAULT, **(options or {})}
    if s.keys() != DEFAULT.keys():
        raise ValueError('unknown options: ' + ', '.join(sorted(s.keys() - DEFAULT.keys())))
    if not 0 < s['limit'] < 1 or not 0 < s['alpha'] < .5 or s['resample'] not in ('columns', 'rows'):
        raise ValueError('limit in (0,1), alpha in (0,0.5), resample columns or rows')
    X = data['frames']
    single = np.ndim(X[0]) == 2 if not isinstance(X, np.ndarray) else X.ndim == 3
    units = [X] if single else list(X)
    times = _array(data['times'], 'times')
    if times.ndim != 1 or (np.diff(times) <= 0).any() or any(len(u) != len(times) for u in units) or len(times) < 3:
        raise ValueError('need at least three increasing times, one per frame')
    ids = [str(v) for v in data.get('unit_ids', range(1, len(units) + 1))]
    if not units or len(ids)!=len(units) or len(set(ids)) != len(units):
        raise ValueError('unit_ids must be unique, one per unit')

    def per_unit(key, i, extra):
        if key not in data or data[key] is None:
            return None
        v = np.asarray(data[key])
        return v if single or v.ndim == extra else v[i]
    names = data.get('anchors')
    rows, detail = [], []
    for i, u in enumerate(units):
        q = per_unit('qc', i, -1)
        st = per_unit('strata', i, 1)
        frames = [_array(x, 'frames') for x in u]
        q = None if q is None else _array(q, 'qc')
        feats=data.get('feature_names')
        if s['aligned']:
            if feats is not None and np.asarray(feats).ndim==3:
                if len(feats)!=len(units):
                    raise ValueError('feature_names per unit need one entry per unit')
                feats=feats[i]
            frames=canonical_features(frames,feats)
            feats=None
        r = read_unit(frames, base=s['base'], end=s['end'], strata=st, quality=q, names=feats,
                      aligned=s['aligned'], folds=s['folds'], limit=s['limit'], alpha=s['alpha'], resample=s['resample'], seed=s['seed'])
        away = int(np.nanargmin([e['similarity'] if np.isfinite(e['similarity']) else 2 for e in r['relation']]))
        look = suspects(frames, st, q, s['base'], r['steps'][away], s['seed'], names) if s['aligned'] else None
        rows.append(r['verdict'])
        clean = lambda es: [dict(similarity=e['similarity'] if np.isfinite(e['similarity']) else None,
                                 se=e['se'] if np.isfinite(e['se']) else None, strength=float(e['strength']) if np.isfinite(e['strength']) else None) for e in es]
        detail.append(dict(unit=ids[i], verdict=r['verdict'], label=LABELS[r['verdict']], relation_state=r['relation_state'],
                           carrier_state=r['carrier_state'], correspondence_state=r['correspondence_state'], correspondence_end=r['correspondence_end'],
                           relation=clean(r['relation']), correspondence=clean(r['correspondence']) if r['correspondence'] else None,
                           symmetry=clean(r['symmetry']) if r['symmetry'] else None, symmetry_limit=r['symmetry_limit'],
                           symmetry_state=r['symmetry_state'],symmetry_end=r['symmetry_end'],
                           symmetric_link_state=r['symmetric_link_state'],symmetric_link_end=r['symmetric_link_end'],
                           carrier_identity=r['carrier_identity'],
                           carriers=clean(r['carriers']) if 'carriers' in r else None, carrier_note=r.get('carrier_note'),
                           rows_set_aside=None if 'rows_set_aside' not in r else [[str(names[k]) if names is not None else f'R{k + 1}' for k in v] for v in r['rows_set_aside']], farthest_time=float(times[r['steps'][away]]), suspects=look))
    n = len(units)
    counts = {k: rows.count(k) for k in LABELS if k in rows}
    table = [[rows.count(NAMES[a, b]) for b in STATES] for a in STATES]
    share = {k: dict(units=v, of=n, one_sided_lower=lower_rate(v, n, s['alpha'])) for k, v in counts.items()} if n > 1 else None
    return dict(grouping='fixed_seed0_canonical_by_feature_names_if_supplied',analysis='grid', version=__version__, times=times.tolist(), steps=[float(times[t]) for t in r['steps']], options=s, units=n,
                rows_per_frame=len(units[0][0]), quality_declared='qc' in data and data['qc'] is not None, table=table, counts=counts, share=share,
                detail=detail, interpretation='Relation: geometry of rows, products of different columns. Carriers: geometry of columns, '
                'pairs of rows without a common row. Signed link and symmetric energy fraction are checked jointly. '
                'Column geometry alone cannot identify a carrier replacement, function or cause.')
