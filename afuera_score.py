"""Partitura de batería de Afuera (Caifanes, cover) — 6/8, ♩.=126.
Grooves: promediados por sección. Fills: fills_afuera.json (detector + revisión + correcciones del baterista).
Genera MEI -> SVG/PDF con Verovio y la lista expandida de los 289 compases (para verificar contra el audio)."""
import json, sys, verovio
sys.path.insert(0, '/home/claude/drumchart')
from notation import BarSpec, bar_layers

FILLS = {int(k): v for k, v in json.load(open('/home/claude/drumchart/fills_afuera.json')).items() if not k.startswith('_')}
E8 = BarSpec.from_eighths

# ---------- grooves ----------
RIFF1C = E8('CR,HH,-,SD,-,HH', 'BD,-,-,-,-,BD')
RIFF1 = E8('-,HH,-,SD,-,HH', 'BD,-,-,-,-,BD')
RIFF2 = E8('-,HH,-,SD,-,HH')
CORO = E8('R,-,R,R+SD,-,R+g', 'BD,-,BD,-,-,-')
COROC = E8('CR,-,R,R+SD,-,R+g', 'BD,-,BD,-,-,-')
GA = E8('R,-,R,R+SD,R,-', 'BD,-,BD,-,BD,-')
GAC = E8('CR,-,R,R+SD,R,-', 'BD,-,BD,-,BD,-')
PUENTE = E8('CS,-,-,CS,-,-', 'BD,-,-,BD,-,-')
HIT = E8('CR>,-,-,-,-,-', 'BD,-,-,-,-,-')
EMPTY = E8('-,-,-,-,-,-')


def fill(n):
    d = FILLS[n]
    return BarSpec(d['hands'], d.get('feet'), d.get('ghost', []), d.get('grace'), d.get('acc', []))


# ---------- control events ----------
def reh(t): return f'<reh tstamp="1" place="above"><rend rend="box">{t}</rend></reh>'
def above(t, ts=1, big=False):
    fs = ' fontsize="large" fontweight="bold"' if big else ' fontstyle="italic"'
    return f'<dir tstamp="{ts}" place="above"><rend{fs}>{t}</rend></dir>'
def below(t, ts=1): return f'<dir tstamp="{ts}" place="below"><rend fontsize="small" fontstyle="italic">{t}</rend></dir>'
def harm(t, ts=1): return f'<harm tstamp="{ts}" place="above">{t}</harm>'
def dyn(t, ts=1): return f'<dynam tstamp="{ts}" place="below">{t}</dynam>'
CRESC = '<hairpin form="cres" tstamp="1" tstamp2="0m+6.9" place="below"/>'
CRESC2 = '<hairpin form="cres" tstamp="1" tstamp2="1m+6.9" place="below"/>'


class Score:
    def __init__(self):
        self.body, self.X = [], []   # X = compases expandidos (BarSpec)

    def m(self, layers, ctrl='', left=None, right=None, sb=False):
        a = (f' left="{left}"' if left else '') + (f' right="{right}"' if right else '')
        self.body.append(('<sb/>' if sb else '') + f'<measure{a}><staff n="1">{layers}</staff>{ctrl}</measure>')

    def bar(self, spec, ctrl='', times=1, **kw):
        self.m(bar_layers(spec), ctrl, **kw); self.X += [spec] * times

    def rpt(self, n, spec, ctrl='', **kw):
        self.m(f'<layer n="1"><multiRpt num="{n}"/></layer>' if n > 1 else '<layer n="1"><mRpt/></layer>', ctrl, **kw)
        self.X += [spec] * n

    def rest(self, n, ctrl='', **kw):
        self.m(f'<layer n="1"><multiRest num="{n}"/></layer>' if n > 1 else '<layer n="1"><mRest/></layer>', ctrl, **kw)
        self.X += [EMPTY] * n

    def pair_repeat(self, a, b, times, ctrl1='', first_crash=None, sb=False):
        """dos compases entre signos de repetición, tocados `times` veces"""
        self.m(bar_layers(first_crash or a), ctrl1 + (above('Cr. solo 1ª vez') if first_crash else ''), left='rptstart', sb=sb)
        self.m(bar_layers(b), above(f'{times}×', 4, big=True), right='rptend')
        for k in range(times):
            self.X += [first_crash if (k == 0 and first_crash) else a, b]


S = Score()
# INTRO
S.rest(7, reh('INTRO') + above('gtr sola') + below('0:02'))
S.bar(fill(8), above('♩. = 126', 1, big=True) + above('ruff', 1) + above('l.v.', 3))
# RIFF
S.pair_repeat(RIFF1, RIFF2, 8, reh('RIFF') + below('0:10'), first_crash=RIFF1C)


def estrofa(name, t, f1, r1, r2, first_sb=True):
    S.pair_repeat(RIFF1, RIFF2, 4, reh(name) + below(t) + harm('B'), first_crash=RIFF1C, sb=first_sb)
    S.bar(COROC, harm('E'))
    S.rpt(5, CORO)
    S.bar(CORO)
    S.bar(fill(f1), above('fill', 2) + CRESC, right='dbl')
    S.pair_repeat(RIFF1, RIFF2, 4, harm('B'), sb=True)
    S.bar(COROC, harm('E'))
    S.rpt(5, CORO)
    S.bar(fill(r1), above('redoble') + CRESC2)
    S.bar(fill(r2), '', right='dbl')


def frase(fill_bars, ctrl='', sb=False, label=''):
    """frase de coro de 8 compases: crash + groove + fill(s) del final"""
    n_groove = 7 - len(fill_bars)
    S.bar(COROC, ctrl + (above(label, 2) if label else ''), sb=sb)
    S.rpt(n_groove, CORO)
    for k, fb in enumerate(fill_bars):
        last = k == len(fill_bars) - 1
        S.bar(fill(fb), (above('fill', 2) if k == 0 else ''), right='dbl' if last else None)


def frase_groove_only(ctrl='', sb=False, label=''):
    S.bar(COROC, ctrl + (above(label, 2) if label else ''), sb=sb)
    S.rpt(7, CORO, right='dbl')


estrofa('ESTROFA 1', '0:25', 40, 55, 56)
# CORO 1: cuatro frases de 8 con fills distintos
frase([64], reh('CORO 1') + below('0:55'), sb=True, label='1')
frase([71, 72], label='2')
frase([80], sb=True, label='3')
frase([88], label='4')
# G–A 1
S.bar(GAC, reh('G – A') + harm('G') + below('1:26'), sb=True)
S.rpt(1, GA)
S.bar(GA, harm('A'))
S.bar(fill(92), '', right='dbl')
S.pair_repeat(RIFF1, RIFF2, 4, reh('INTERLUDIO') + below('1:30'))
S.body.append('<pb/>')
estrofa('ESTROFA 2', '1:37', 116, 131, 132, first_sb=False)
frase_groove_only(reh('CORO 2') + below('2:08'), sb=True, label='1')
frase([147, 148], label='2')
frase([156], sb=True, label='3')
frase([164], label='4')
S.bar(GAC, reh('G – A') + harm('G') + below('2:38'), sb=True)
S.rpt(1, GA)
S.bar(GA, harm('A'))
S.bar(fill(168), '', right='dbl')
# CIERRE + HITS
S.pair_repeat(RIFF1, RIFF2, 3, reh('CIERRE') + below('2:42'))
S.bar(fill(175)); S.bar(fill(176), '', right='dbl')
S.m(bar_layers(HIT), reh('HITS') + below('con la banda · l.v.  2:50'), left='rptstart', sb=True)
S.m('<layer n="1"><mRest/></layer>', above('4×', 4, big=True), right='rptend')
S.X += [HIT, EMPTY] * 4
S.rest(16, reh('GTR SOLA') + above('TACET') + below('2:57'))
S.bar(PUENTE, reh('PUENTE') + above('c.s. = aro', 2) + dyn('p') + below('3:13', 2))
S.rpt(31, PUENTE, right='dbl')
S.rest(14, reh('ESPERA') + above('TACET · contar') + below('3:43'))
S.bar(fill(247), above('redoble · entra todo', 2) + CRESC2)
S.bar(fill(248), '', right='dbl')
frase([256], reh('CORO 3') + below('3:58'), sb=True, label='1')
frase([264], label='2')
frase([272], sb=True, label='3')
frase([280], label='4')
S.bar(GAC, reh('G – A') + harm('G') + below('4:29'), sb=True)
S.rpt(1, GA)
S.bar(fill(283), harm('A'))
S.bar(fill(284), '', right='dbl')
# FINAL
S.bar(HIT, reh('FINAL') + below('4:33'))
S.bar(HIT)
S.bar(E8('CR>,-,-,CR>,-,-', 'BD,-,-,BD,-,-'), '', times=2)
S.X.pop()  # se escribe dos veces
S.bar(E8('CR>,-,-,CR>,-,-', 'BD,-,-,BD,-,-'))
fin = ('<layer n="1"><note xml:id="fin" dur="8" pname="a" oct="5" head.shape="x" stem.dir="up"><artic artic="acc"/></note>'
       '<rest dur="8"/><rest dur="8"/><rest dur="4" dots="1"/></layer><layer n="2"><note dur="8" pname="f" oct="4" stem.dir="down"/>'
       '<space dur="8"/><space dur="8"/><space dur="4" dots="1"/></layer>')
S.m(fin, above('CORTE', 1, big=True) + '<fermata startid="#fin" place="above"/>', right='end')
S.X.append(E8('CR,-,-,-,-,-', 'BD,-,-,-,-,-'))

if __name__ == '__main__':
    print('compases expandidos:', len(S.X))
    mei = f'''<?xml version="1.0" encoding="UTF-8"?>
<mei xmlns="http://www.music-encoding.org/ns/mei" meiversion="5.0">
<meiHead><fileDesc><titleStmt><title>AFUERA</title><title type="subordinate">Caifanes (cover) · batería · ♩. = 126 · 6/8</title><title type="subordinate">Clave: x sobre el pentagrama = hi-hat semiabierto · x en la 5ª línea = ride · x con línea adicional = crash · (nota) = ghost · c.s. = cross-stick</title></titleStmt><pubStmt/></fileDesc></meiHead>
<music><body><mdiv><score>
<scoreDef meter.count="6" meter.unit="8"><staffGrp><staffDef n="1" lines="5" clef.shape="perc"/></staffGrp></scoreDef>
<section>{''.join(S.body)}</section>
</score></mdiv></body></music></mei>'''
    open('/home/claude/work/afuera_v3.mei', 'w').write(mei)
    tk = verovio.toolkit()
    tk.setOptions({'pageWidth': 2100, 'pageHeight': 2800, 'scale': float(sys.argv[1]) if len(sys.argv) > 1 else 46,
                   'breaks': 'encoded', 'header': 'auto', 'footer': 'none', 'mnumInterval': 0,
                   'pageMarginTop': 50, 'pageMarginBottom': 50, 'pageMarginLeft': 60, 'pageMarginRight': 60,
                   'spacingSystem': 1, 'multiRestStyle': 'block', 'textEnclosureThickness': 0.25})
    tk.loadData(mei)
    log = tk.getLog()
    if log.strip(): print(log[:800])
    print('páginas', tk.getPageCount())
    for p in range(1, tk.getPageCount() + 1):
        open(f'/home/claude/work/v3_p{p}.svg', 'w').write(tk.renderToSVG(p))
