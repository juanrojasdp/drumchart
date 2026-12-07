"""score.py — arma una partitura de batería (MEI) y su versión expandida compás a compás para verificar."""
import verovio
from notation import BarSpec, bar_layers

EMPTY16 = BarSpec({}, {}, sub=16, group=4)

def reh(t): return f'<reh tstamp="1" place="above"><rend rend="box">{t}</rend></reh>'
def above(t, ts=1, big=False):
    fs = ' fontsize="large" fontweight="bold"' if big else ' fontstyle="italic"'
    return f'<dir tstamp="{ts}" place="above"><rend{fs}>{t}</rend></dir>'
def below(t, ts=1): return f'<dir tstamp="{ts}" place="below"><rend fontsize="small" fontstyle="italic">{t}</rend></dir>'
def harm(t, ts=1): return f'<harm tstamp="{ts}" place="above">{t}</harm>'
def dyn(t, ts=1): return f'<dynam tstamp="{ts}" place="below">{t}</dynam>'
def cresc(beats): return f'<hairpin form="cres" tstamp="1" tstamp2="0m+{beats}" place="below"/>'


class Score:
    def __init__(self, empty=EMPTY16, per_system=None, systems_per_page=None):
        self.body, self.X, self.empty = [], [], empty
        self.per_system, self.count = per_system, 0
        self.spp, self.sys_count = systems_per_page, 0

    def m(self, layers, ctrl='', left=None, right=None, sb=False, pre=''):
        a = (f' left="{left}"' if left else '') + (f' right="{right}"' if right else '')
        if self.per_system and not sb and self.count >= self.per_system: sb = True
        brk = ''
        if sb:
            self.count = 0; self.sys_count += 1
            if self.spp and self.sys_count >= self.spp:
                brk = '<pb/>'; self.sys_count = 0
            else:
                brk = '<sb/>'
        self.count += 1
        self.body.append(brk + pre + f'<measure{a}><staff n="1">{layers}</staff>{ctrl}</measure>')   # pre: p. ej. <scoreDef meter.count="6" .../> (cambio de compás)

    def bar(self, spec, ctrl='', times=1, **kw):
        self.m(bar_layers(spec), ctrl, **kw); self.X += [spec] * times

    def rpt(self, n, spec, ctrl='', **kw):
        if n <= 0: return
        self.m(f'<layer n="1"><multiRpt num="{n}"/></layer>' if n > 1 else '<layer n="1"><mRpt/></layer>', ctrl, **kw)
        self.X += [spec] * n

    def rest(self, n, ctrl='', **kw):
        self.m(f'<layer n="1"><multiRest num="{n}"/></layer>' if n > 1 else '<layer n="1"><mRest/></layer>', ctrl, **kw)
        self.X += [self.empty] * n

    def pb(self): self.body.append('<pb/>'); self.count = 0; self.sys_count = 0

    def mei(self, title, subtitles, meter=(4, 4)):
        subs = ''.join(f'<title type="subordinate">{s}</title>' for s in subtitles)
        return f'''<?xml version="1.0" encoding="UTF-8"?>
<mei xmlns="http://www.music-encoding.org/ns/mei" meiversion="5.0">
<meiHead><fileDesc><titleStmt><title>{title}</title>{subs}</titleStmt><pubStmt/></fileDesc></meiHead>
<music><body><mdiv><score>
<scoreDef meter.count="{meter[0]}" meter.unit="{meter[1]}"><staffGrp><staffDef n="1" lines="5" clef.shape="perc"/></staffGrp></scoreDef>
<section>{''.join(self.body)}</section>
</score></mdiv></body></music></mei>'''

    def render(self, mei, prefix, scale=44, spacing=2, page_factor=1.0):
        """page_factor > 1 mete más música por página (la página es más grande y luego se ve más pequeña)"""
        tk = verovio.toolkit()
        tk.setOptions({'pageWidth': int(2100 * page_factor), 'pageHeight': int(2800 * page_factor), 'scale': scale, 'breaks': 'encoded', 'header': 'auto',
                       'footer': 'none', 'mnumInterval': 0, 'pageMarginTop': 50, 'pageMarginBottom': 50,
                       'pageMarginLeft': 120, 'pageMarginRight': 60, 'spacingSystem': spacing,
                       'multiRestStyle': 'block', 'textEnclosureThickness': 0.25})
        tk.loadData(mei)
        log = tk.getLog()
        files = []
        for p in range(1, tk.getPageCount() + 1):
            fn = f'{prefix}_p{p}.svg'; open(fn, 'w').write(tk.renderToSVG(p)); files.append(fn)
        return files, log


def page_overflows(svg_path, margin_frac=0.012):
    """¿algún sistema quedó cortado? (tinta en la franja inferior de la página renderizada)"""
    import subprocess, numpy as np
    from PIL import Image
    png = svg_path[:-4] + '_chk.png'
    subprocess.run(['rsvg-convert', '-w', '600', '-b', 'white', svg_path, '-o', png], check=True)
    a = np.asarray(Image.open(png).convert('L')); h = a.shape[0]
    band = a[int(h * (1 - margin_frac)):, :]
    return bool((band < 128).sum() > 20)


def render_fit(build, prefix, scale=44, page_factor=1.2, spp=12, min_spp=6):
    """lección crushcrushcrush: el último renglón de la página 2 quedó cortado. build(spp) -> (S, mei). Se renderiza,
    se revisa cada página y, si algo toca el borde inferior, se repagina con un sistema menos por página."""
    import glob, os
    while True:
        S, mei = build(spp)
        for f in glob.glob(prefix + '_p*.svg'): os.remove(f)
        files, log = S.render(mei, prefix, scale=scale, page_factor=page_factor)
        bad = [f for f in files if page_overflows(f)]
        if not bad or spp <= min_spp: return files, spp, S, mei
        print('página desbordada', bad, '-> sistemas por página', spp - 1); spp -= 1
