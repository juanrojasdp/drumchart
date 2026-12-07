"""referencia real: las partituras finales corregidas por Juan (S.X = un BarSpec por compás) + su rejilla verificada"""
import sys, io, contextlib, importlib, numpy as np
sys.path.insert(0, '/home/claude/drumchart')
SONGS = {
    'afuera': dict(mod='afuera_score', audio='/home/claude/work/afuera.wav', down='/home/claude/work/bars.npy'),
    'migeneracion': dict(mod='migeneracion_score', audio='/home/claude/mg/mg.wav', down='/home/claude/mg/down.npy'),
    'rumine': dict(mod='rumine_score', audio='/home/claude/am/am.wav', down='/home/claude/am/down.npy'),
    'profugos': dict(mod='profugos_score', audio='/home/claude/pf/pf.wav', down='/home/claude/pf/down.npy'),
    'crush': dict(mod='crush_score2', audio='/home/claude/cc/cc.wav', down='/home/claude/cc/down_v2.npy'),
}


def load(name):
    s = SONGS[name]
    with contextlib.redirect_stdout(io.StringIO()):
        m = importlib.import_module(s['mod'])
    return m.S.X, np.load(s['down']), s['audio']


if __name__ == '__main__':
    for n in SONGS:
        try:
            X, D, a = load(n)
            subs = sorted({getattr(x, 'sub', None) for x in X}, key=str)
            print(n, 'compases partitura', len(X), 'rejilla', len(D) - 1, 'sub', subs)
        except Exception as e:
            print(n, 'ERROR', repr(e)[:200])
