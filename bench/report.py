"""resumen del banco de pruebas: conteo de compases (lo más importante), métrica, pulsos, golpes por clase"""
import json, sys, numpy as np, collections
B = '/home/claude/bench/'


def bar_class(gt, pr):
    if gt == pr: return 'exacto'
    for k, name in ((2, 'nivel x2'), (0.5, 'nivel /2'), (4 / 3, 'nivel 4:3'), (3 / 4, 'nivel 3:4'), (1.5, 'nivel 3:2'), (2 / 3, 'nivel 2:3')):
        if abs(pr - gt * k) <= max(1, 0.02 * gt * k): return name
    d = pr - gt
    if abs(d) <= 2: return f'±1-2'
    if abs(d) <= 8: return '±3-8'
    return 'grave'


def main(mode):
    R = json.load(open(B + f'results_slakh_{mode}.json'))
    ok = {k: r for k, r in R.items() if 'bars_gt' in r}
    print(f'canciones evaluadas: {len(ok)} (errores de ejecución: {len(R) - len(ok)})')
    cls = collections.Counter(bar_class(r['bars_gt'], r['bars_pr']) for r in ok.values())
    print('conteo (tramo con batería):', dict(cls))
    if all('bars_core_gt' in r for r in ok.values()):
        cls3 = collections.Counter(bar_class(r['bars_core_gt'], r['bars_core_pr']) for r in ok.values())
        print('conteo (del primer al último bombo/redoblante):', dict(cls3))
    if all('bars_song_gt' in r for r in ok.values()):
        cls2 = collections.Counter(bar_class(r['bars_song_gt'], r['bars_song_pr']) for r in ok.values())
        print('conteo (canción completa):', dict(cls2))
    print('métrica correcta: %.0f%%' % (100 * np.mean([r['meter_gt'] == r['meter_pr'] for r in ok.values()])))
    print('pulsos F: %.2f   unos F: %.2f' % (np.mean([r['beat_f'] for r in ok.values()]), np.mean([r['down_f'] for r in ok.values()])))
    for c in ['BD', 'SD', 'HH', 'TT', 'CY']:
        v = [r['onsets'][c][0] for r in ok.values() if r['onsets'].get(c)]
        print(f'  {c}: F={np.mean(v):.2f} (n={len(v)})')
    if all('notation' in r for r in ok.values()):
        print('partitura (rejilla de referencia, semicorcheas):', ' '.join(f"{c} {np.mean([r['notation'][c] for r in ok.values() if r['notation'][c] is not None]):.2f}" for c in ['BD', 'SD', 'HH', 'TT', 'CY']),
              '| compases idénticos (todo) %.0f%%  (bombo+redoblante) %.0f%%' % (100 * np.mean([r['notation']['bar_exact'] for r in ok.values()]), 100 * np.mean([r['notation']['bar_core_exact'] for r in ok.values()])))
    print('\npor tipo:')
    tags = collections.defaultdict(list)
    for r in ok.values(): tags[r['tag']].append(r)
    for t, L in sorted(tags.items()):
        ex = np.mean([r['bars_gt'] == r['bars_pr'] for r in L]); lvl = np.mean([bar_class(r['bars_gt'], r['bars_pr']).startswith('nivel') for r in L])
        print(f'  {t:18s} n={len(L):3d}  exacto {100*ex:3.0f}%  nivel métrico {100*lvl:3.0f}%  unos F {np.mean([r["down_f"] for r in L]):.2f}')
    print('\nconteo con cambios de compás en el MIDI: exacto %.0f%% (n=%d)' % (
        100 * np.mean([r['bars_gt'] == r['bars_pr'] for r in ok.values() if r['meter_changes']] or [0]), sum(r['meter_changes'] for r in ok.values())))
    return ok


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'v4')
