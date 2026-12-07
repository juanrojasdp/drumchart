"""escaneo de los MIDI de Slakh para elegir un subconjunto variado (tempo, compás, swing, toms, densidad)"""
import sys, glob, json, numpy as np, pretty_midi, collections
TOMS = {41, 43, 45, 47, 48, 50}; CYM = {49, 51, 52, 53, 55, 57, 59}; HH = {42, 44, 46}
def scan(path):
    m = pretty_midi.PrettyMIDI(path)
    dr = [i for i in m.instruments if i.is_drum]
    if not dr: return None
    notes = sorted([n for i in dr for n in i.notes], key=lambda n: n.start)
    if len(notes) < 200: return None
    tc, tempi = m.get_tempo_changes(); beats = m.get_beats(); db = m.get_downbeats()
    ts = [(t.numerator, t.denominator) for t in m.time_signature_changes]
    # posición de cada golpe dentro del pulso
    on = np.array([n.start for n in notes]); bi = np.searchsorted(beats, on, 'right') - 1
    ok = (bi >= 0) & (bi < len(beats) - 1)
    ph = (on[ok] - beats[bi[ok]]) / (beats[bi[ok] + 1] - beats[bi[ok]])
    trip = np.mean((np.abs(ph - 1 / 3) < 0.06) | (np.abs(ph - 2 / 3) < 0.06))
    six = np.mean((np.abs(ph - 0.25) < 0.05) | (np.abs(ph - 0.75) < 0.05))
    c = collections.Counter(n.pitch for n in notes)
    tot = len(notes)
    return dict(dur=round(m.get_end_time(), 1), tempo=round(float(np.median(tempi)), 1), ntempo=len(set(np.round(tempi))), ts=ts,
                bars=len(db), notes=tot, dens=round(tot / max(m.get_end_time(), 1), 2), trip=round(float(trip), 3), six=round(float(six), 3),
                toms=round(sum(c[p] for p in TOMS) / tot, 3), cym=round(sum(c[p] for p in CYM) / tot, 3), ride=round((c[51] + c[59] + c[53]) / tot, 3),
                hh=round(sum(c[p] for p in HH) / tot, 3), npitch=len(c))
if __name__ == '__main__':
    out = {}
    for line in open(sys.argv[1]):
        sp, tr = line.strip().split('/')
        p = f'Slakh2100_MIDIs/slakh2100_flac_redux/{sp}/{tr}/all_src.mid'
        try:
            r = scan(p)
        except Exception as e:
            r = None
        if r: out[line.strip()] = r
    json.dump(out, open(sys.argv[2], 'w'))
    print(len(out))
