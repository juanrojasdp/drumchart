import numpy as np, mir_eval, sys
sys.path.insert(0, '/home/claude/drumchart')
from bench.gt import bar_span, CLASSES


def onset_f(ref, est, w=0.05):
    if len(ref) == 0 and len(est) == 0: return None
    if len(ref) == 0 or len(est) == 0: return (0.0, 0.0, 0.0)
    f, p, r = mir_eval.onset.f_measure(np.asarray(ref), np.asarray(est), window=w)
    return (f, p, r)


def compare(gt, pr, has_grid=True):
    res = {'onsets': {}}
    for c in CLASSES:
        res['onsets'][c] = onset_f(gt['events'][c], pr['events'][c])
    if has_grid:
        res['beat_f'] = float(mir_eval.beat.f_measure(mir_eval.beat.trim_beats(gt['beats']), mir_eval.beat.trim_beats(pr['beats'])))
        res['down_f'] = float(mir_eval.onset.f_measure(gt['downbeats'], pr['downbeats'], window=0.07)[0])
        res['tempo_gt'], res['tempo_pr'] = gt['tempo'], pr['tempo']
        r = pr['tempo'] / gt['tempo']
        res['tempo_ok'] = abs(r - 1) < 0.04
        res['tempo_octave'] = abs(r - 2) < 0.08 or abs(r - 0.5) < 0.04
        res['meter_gt'], res['meter_pr'] = gt['beats_per_bar'], pr['meter']
        res['bars_gt'] = gt['bars']
        res['bars_pr'] = bar_span(pr['downbeats'], pr['first'], pr['last'])
        res['bars_ok'] = res['bars_gt'] == res['bars_pr']
        if 'song_first' in pr:
            res['bars_song_gt'] = gt['bars_song']
            res['bars_song_pr'] = bar_span(pr['downbeats'], pr['song_first'], pr['song_last'])
        core = lambda ev: np.sort(np.concatenate([np.asarray(ev['BD']), np.asarray(ev['SD'])]))
        cg, cp = core(gt['events']), core(pr['events'])
        if len(cg) and len(cp):
            res['bars_core_gt'] = bar_span(gt['downbeats'], cg[0], cg[-1])
            res['bars_core_pr'] = bar_span(pr['downbeats'], cp[0], cp[-1])
        from bench.notation_eval import bar_patterns
        res['notation'] = bar_patterns(gt, pr)
        res['pred_down'] = [round(float(x), 3) for x in pr['downbeats']]
        res['meter_changes'] = gt['meter_changes']
    return res
