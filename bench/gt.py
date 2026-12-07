"""verdad de referencia desde MIDI (Slakh: mezcla alineada con MIDI; MDB: anotaciones de golpes)"""
import numpy as np, pretty_midi, warnings
warnings.filterwarnings('ignore')
CLS = {35: 'BD', 36: 'BD', 37: 'SD', 38: 'SD', 39: 'SD', 40: 'SD', 42: 'HH', 44: 'HH', 46: 'HH', 54: 'HH',
       41: 'TT', 43: 'TT', 45: 'TT', 47: 'TT', 48: 'TT', 50: 'TT', 49: 'CY', 51: 'CY', 52: 'CY', 53: 'CY', 55: 'CY', 57: 'CY', 59: 'CY'}
CLASSES = ['BD', 'SD', 'HH', 'TT', 'CY']


def load(path, drums_only_file=False):
    m = pretty_midi.PrettyMIDI(path)
    ins = m.instruments if drums_only_file else [i for i in m.instruments if i.is_drum]
    ev = {c: [] for c in CLASSES}
    for i in ins:
        for n in i.notes:
            c = CLS.get(n.pitch)
            if c: ev[c].append(n.start)
    ev = {c: np.unique(np.round(np.array(sorted(v)), 3)) for c, v in ev.items()}
    allt = np.concatenate([v for v in ev.values() if len(v)])
    out = dict(events=ev, first=float(allt.min()), last=float(allt.max()))
    if not drums_only_file:
        db = m.get_downbeats(); bt = m.get_beats()
        out.update(beats=bt, downbeats=db, ts=[(t.numerator, t.denominator, t.time) for t in m.time_signature_changes],
                   tempo=float(np.median(m.get_tempo_changes()[1])))
        out['bars'] = bar_span(db, out['first'], out['last'])
        alln = [n for i in m.instruments for n in i.notes]
        out['song_first'] = float(min(n.start for n in alln)); out['song_last'] = float(max(n.start for n in alln))
        out['bars_song'] = bar_span(db, out['song_first'], out['song_last'])
        # compases por compás: pulsos entre downbeats
        bpb = [int(np.sum((bt >= db[k] - 1e-3) & (bt < db[k + 1] - 1e-3))) for k in range(len(db) - 1)]
        out['beats_per_bar'] = int(np.median(bpb)) if bpb else 4
        out['meter_changes'] = len(set(bpb)) > 1
    return out


def bar_span(downbeats, first, last):
    """número de compases desde el que contiene el primer golpe hasta el que contiene el último"""
    db = np.asarray(downbeats)
    # un ataque que cae hasta 60 ms antes de un "uno" pertenece a ese compás (adelanto del músico o del detector)
    i0 = max(np.searchsorted(db, first + 0.06, 'right') - 1, 0)
    i1 = max(np.searchsorted(db, last + 0.06, 'right') - 1, 0)
    return int(i1 - i0 + 1)
