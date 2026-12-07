"""
drumtx.py — transcriptor de fills de batería a partir de una pista de batería separada (demucs).

Idea: los grooves se sacan promediando compases; los FILLS no se repiten, así que se transcriben
onset por onset con:
  1. Envolventes por banda a ~1 ms (bombo, cuerpo del redoblante, toms, bordonero, platillos).
  2. Detección de onsets por picos de la derivada de las envolventes (separación mínima ~20 ms,
     suficiente para semicorcheas rápidas y apoyaturas).
  3. Rejilla LOCAL: la rejilla global (tempo fijo) se corrige compás a compás con la desviación
     mediana de los golpes fuertes, porque el baterista adelanta/atrasa los fills.
  4. Cuantización a semicorcheas (o a la subdivisión pedida). Lo que cae lejos de la rejilla y
     justo antes de un golpe más fuerte se marca como APOYATURA (flam = 1, ruff = 2+).
  5. Clasificación de instrumento por bandas + tono dominante (el redoblante tiene un pico fijo,
     los toms tienen tonos distintos y poca energía de bordonero).

Uso típico:
    tx = DrumTx(stem_path, bar_times, bar_len, sub=12)   # 6/8 en semicorcheas -> 12 por compás
    tx.calibrate_snare(ref_bars, slot)                     # aprende el tono del redoblante
    print(tx.describe(bar))                                # texto legible
    tx.bar_slots(bar)                                       # estructura para el generador
"""
import numpy as np, librosa, scipy.signal as ss

BANDS = {'BD': (35, 100), 'SDb': (170, 300), 'TOM': (70, 170), 'WIRE': (2000, 7000), 'CYM': (8000, 14000)}


class DrumTx:
    def __init__(self, path, bar_times, bar_len, sub=12, sr=44100):
        self.sr = sr
        self.y, _ = librosa.load(path, sr=sr)
        self.bar_times = np.asarray(bar_times)      # inicio de cada compás (índice 0 = compás 1); con bar_len=None, incluir el final
        self.fixed_len = bar_len
        self.bar_len = bar_len if bar_len else float(np.median(np.diff(self.bar_times)))
        self.sub = sub                                # subdivisiones por compás (12 = semicorcheas en 6/8, 16 en 4/4)
        self.step = self.bar_len / sub
        self.hop = int(0.001 * sr)                    # 1 ms
        self.env = {}
        for k, (lo, hi) in BANDS.items():
            sos = ss.butter(4, [lo / (sr / 2), min(hi, sr / 2 - 100) / (sr / 2)], 'band', output='sos')
            e = np.abs(ss.hilbert(ss.sosfiltfilt(sos, self.y)))
            e = e[::self.hop]
            e = ss.savgol_filter(e, 5, 2)
            self.env[k] = 20 * np.log10(np.maximum(e, 1e-7))
        self.t = np.arange(len(self.env['BD'])) * self.hop / sr
        # función de onset: suma de subidas por banda (en dB) en ventana de 6 ms
        rise = 0
        for k in self.env:
            e = self.env[k]
            d = e - np.concatenate([np.full(6, e[0]), e[:-6]])
            rise = rise + np.maximum(d, 0)
        self.odf = rise
        self.snare_pitch = None
        self._sp = None

    # ---------- rejilla por compás (fija o variable) ----------
    def blen(self, b):
        if self.fixed_len: return self.fixed_len
        return float(self.bar_times[b] - self.bar_times[b - 1])

    def bstep(self, b):
        return self.blen(b) / self.sub

    # ---------- utilidades ----------
    def _idx(self, t):
        return int(np.clip(round(t * self.sr / self.hop), 0, len(self.t) - 1))

    def _lvl(self, k, t):
        return self.env[k][self._idx(t)]

    def _rise(self, k, t, pre=0.012, post=0.010):
        return self._lvl(k, t + post) - self._lvl(k, t - pre)

    def _pitch(self, t):
        a = int((t + 0.025) * self.sr); b = int((t + 0.085) * self.sr)
        seg = self.y[a:b] * np.hanning(b - a)
        sp = np.abs(np.fft.rfft(seg, 8192)); f = np.fft.rfftfreq(8192, 1 / self.sr)
        m = (f >= 70) & (f < 400)
        return f[m][np.argmax(sp[m])]

    def onsets(self, t0, t1, rel_db=24, min_rise=6):
        a, b = self._idx(max(t0, 0)), self._idx(t1)
        o = self.odf[a:b]
        if len(o) < 5: return []
        pk, pr = ss.find_peaks(o, distance=int(0.022 * self.sr / self.hop), prominence=max(6, o.max() * 0.12))
        cand = []
        for p in pk:
            t = self.t[a + p] - 0.003   # el ataque empieza unos ms antes del pico de la derivada
            # filtro anti-ondulación: debe haber una subida real en alguna banda
            if max(self._rise(k, t) for k in ('BD', 'SDb', 'TOM', 'WIRE')) < min_rise: continue
            cand.append((t, o[p]))
        # fusionar detecciones dobles del mismo golpe (< 18 ms; más separación puede ser un flam): queda la de pico más fuerte
        merged = []
        for t, v in cand:
            if merged and t - merged[-1][0] < 0.018:
                if v > merged[-1][1]: merged[-1] = (t, v)
                continue
            merged.append((t, v))
        out = [t for t, v in merged]
        # descartar golpes muy débiles respecto al más fuerte del tramo
        if not out: return []
        amp = np.array([max(self._lvl(k, x + 0.01) for k in ('SDb', 'WIRE', 'BD', 'TOM')) for x in out])
        keep = amp >= amp.max() - rel_db
        return [x for x, k in zip(out, keep) if k]

    def calibrate_snare(self, bars, slot):
        """aprende el tono del redoblante con golpes conocidos (p. ej. backbeat)"""
        ps = []
        for b in bars:
            c = self.bar_times[b - 1] + slot * self.bstep(b)
            on = self.onsets(c - 0.05, c + 0.05)
            if on: ps.append(self._pitch(min(on, key=lambda x: abs(x - c))))
        self.snare_pitch = float(np.median(ps)) if ps else 226.0
        return self.snare_pitch

    def classify(self, t, nxt=None, in_fill=False, slot=None):
        r = {k: self._rise(k, t) for k in BANDS}
        lv = {k: self._lvl(k, t + 0.012) for k in BANDS}
        pitch = self._pitch(t)
        inst = []
        if r['BD'] > 12 and lv['BD'] > lv['SDb'] - 6:
            # tom de piso grave vs bombo (solo en fills): sin clic de parche y la banda grave decae lento
            slow_low = (self._lvl('BD', t + 0.02) - self._lvl('BD', t + 0.20)) < 12
            if in_fill and r['WIRE'] < 0 and slow_low and r['TOM'] > 12:
                inst.append('FT')
            else:
                inst.append('BD')
        sp = self.snare_pitch or 226.0
        drumhead = (r['SDb'] > 7 or r['TOM'] > 7) and 'FT' not in inst
        if drumhead:
            wire = r['WIRE'] > 9
            near_sd = abs(pitch - sp) < 0.12 * sp
            # tom (conservador): tono lejos del redoblante, más energía de tom que de cuerpo de redoblante,
            # poco bordonero y parche que resuena (la banda de tom no se apaga en 150 ms)
            ring = (self._lvl('TOM', t + 0.02) - self._lvl('TOM', t + 0.15)) < 14
            far = pitch < 0.75 * sp or pitch > 1.35 * sp
            tomlike = far and r['TOM'] >= r['SDb'] + 3 and r['WIRE'] < 8 and ring
            kick_body = 'BD' in inst and not wire and not near_sd   # el cuerpo del bombo no es redoblante
            if not tomlike and not kick_body:
                inst.append('SD')
            elif 'BD' in inst and pitch < 100:
                pass                      # el cuerpo grave del bombo no es un tom
            elif pitch < 0.62 * sp:
                inst.append('FT')
            else:
                inst.append('HT')
        # crash: el agudo decae lento. Pendiente medida hasta el siguiente golpe (máx 400 ms):
        # crash ~ 25-40 dB/s, redoblante/hi-hat > 70 dB/s
        dt = min(0.40, (nxt - t - 0.01)) if nxt else 0.40
        slope = (self._lvl('CYM', t + 0.03) - self._lvl('CYM', t + dt)) / max(dt - 0.03, 1e-3) if dt > 0.12 else None
        slow = slope is not None and slope < 55
        crash_ok = r['CYM'] >= 12 and slow
        if in_fill and slot not in (0, None):
            crash_ok = crash_ok and 'BD' in inst and r['CYM'] >= 25
        if crash_ok:
            inst.append('CR')
        elif r['CYM'] >= 6 and getattr(self, 'detect_hats', False) and 'SD' not in inst:
            # platillo de ritmo (hi-hat / ride): abierto si decae lento
            dec = self._lvl('CYM', t + 0.012) - self._lvl('CYM', t + 0.09)
            inst.append('HH' if dec > 10 else 'HO')
        return inst, dict(r=r, pitch=pitch)

    def local_offset(self, bar, span=1):
        """desplazamiento (s) que mejor alinea los golpes fuertes de bar±span con la rejilla de corcheas
        (búsqueda en ±0.45 corchea; el baterista puede adelantarse/atrasarse 50-70 ms en fills)"""
        ons = []
        for b in range(bar - span, bar + span + 1):
            if 1 <= b <= len(self.bar_times):
                c0 = self.bar_times[b - 1]
                ons += [(x, c0) for x in self.onsets(c0 - 0.06, c0 + self.blen(b) - 0.06, rel_db=10, min_rise=8)]
        if len(ons) < 3: return 0.0
        e8 = 2 * self.bstep(bar)
        best, bo = -1, 0.0
        for off in np.arange(-0.45 * e8, 0.45 * e8, 0.003):
            sc = 0
            for x, c0 in ons:
                q = (x - c0 - off) / e8; d = abs(q - round(q)) * e8
                sc += np.exp(-(d / 0.015) ** 2)
            if sc > best: best, bo = sc, off
        return float(bo)

    def _old_local_offset(self, bar, span=1):
        """desviación mediana (s) de golpes fuertes respecto a la rejilla de corcheas, compases bar±span"""
        dev = []
        for b in range(bar - span, bar + span + 1):
            if b < 1 or b > len(self.bar_times): continue
            c0 = self.bar_times[b - 1]
            for x in self.onsets(c0 - 0.03, c0 + self.bar_len - 0.03, rel_db=8):
                q = (x - c0) / (2 * self.step)
                d = (q - round(q)) * 2 * self.step
                if abs(d) < 0.045: dev.append(d)
        return float(np.median(dev)) if len(dev) >= 3 else 0.0

    def bar_events(self, bar):
        c0 = self.bar_times[bar - 1] + self.local_offset(bar)
        step = self.bstep(bar)
        ons = self.onsets(c0 - 0.2, c0 + self.blen(bar) - 0.035)
        ev = []
        in_fill = bar in getattr(self, 'fill_bars', set())
        for i, x in enumerate(ons):
            q = (x - c0) / step
            slot = int(round(q)); res = q - slot
            nxt = ons[i + 1] if i + 1 < len(ons) else None
            inst, info = self.classify(x, nxt=nxt, in_fill=in_fill, slot=slot)
            amp = max(self._lvl(k, x + 0.01) for k in ('SDb', 'WIRE', 'BD', 'TOM'))
            if not inst: continue          # sin instrumento reconocible = ondulación / fuga de otro instrumento
            ev.append(dict(t=x, slot=slot, res=res, inst=inst, amp=amp, **info))
        # resonancia: un tom que se repite con el mismo tono y menos fuerza poco después = el mismo tom sonando
        keep = []
        for e in ev:
            res_of = False
            for p in keep:
                if 0 < e['t'] - p['t'] < 0.40 and set(e['inst']) & {'HT', 'FT'} and set(p['inst']) & {'HT', 'FT', 'BD'} \
                        and abs(e['pitch'] - p['pitch']) < 0.12 * p['pitch'] and e['amp'] < p['amp'] + 1:
                    res_of = True
            if not res_of: keep.append(e)
        ev = keep
        amax = max([e['amp'] for e in ev if 0 <= e['slot'] < self.sub] + [-99])
        # apoyaturas: golpe(s) muy cerca y antes de un golpe más fuerte en la rejilla
        for i, e in enumerate(ev):
            nxt = ev[i + 1] if i + 1 < len(ev) else None
            if nxt is None: continue
            gap = nxt['t'] - e['t']
            louder = nxt['amp'] >= e['amp'] + 2
            close = gap < 0.6 * step or (gap < 0.75 * step and abs(nxt['res']) < 0.15)
            # flam: dos golpes de parche a 20-50 ms -> apoyatura sobre el segundo, aunque el primero suene igual o más
            heads = {'SD', 'HT', 'FT'}
            flam = 0.018 <= gap <= 0.052 and (set(e['inst']) & heads) and (set(nxt['inst']) & heads)
            if flam or (close and louder and abs(nxt['res']) <= 0.35 and e['amp'] >= nxt['amp'] - 18):
                e['grace_of'] = nxt['slot']
                if flam: nxt['inst'] = sorted(set(nxt['inst']) | (set(e['inst']) & heads)); e['flam'] = True
        # dinámica: muy débil = descartar; débil = ghost
        out = []
        for e in ev:
            if 'grace_of' not in e:
                if e['amp'] < amax - 26: continue
                e['ghost'] = e['amp'] < amax - 18
            out.append(e)
        ev = out
        # propagar: cadena de apoyaturas hacia el mismo golpe principal
        for i in range(len(ev) - 2, -1, -1):
            if 'grace_of' in ev[i] and 'grace_of' in ev[i + 1]:
                ev[i]['grace_of'] = ev[i + 1]['grace_of']
        return c0, ev

    def bar_slots(self, bar):
        """dict slot -> {'inst': set, 'grace': n_apoyaturas}; slots fuera del compás se ignoran
        (un slot -k significa apoyaturas que pertenecen al compás siguiente)."""
        c0, ev = self.bar_events(bar)
        slots = {}
        for e in ev:
            if 'grace_of' in e:
                s = e['grace_of']
                slots.setdefault(s, {'inst': set(), 'grace': 0, 'ghost': False})['grace'] += 1
            else:
                if e['slot'] < 0 or e['slot'] >= self.sub: continue
                d = slots.setdefault(e['slot'], {'inst': set(), 'grace': 0, 'ghost': False})
                d['inst'].update(e['inst']); d['ghost'] = d['ghost'] or e.get('ghost', False)
        return slots

    def pattern(self, bar):
        """aplica reglas de notación y devuelve {slot: {'inst': [...], 'ghost': bool, 'grace': n}}
        - corcheas (slot par): normal si amp >= max-18 dB; ghost si max-26..max-18
        - semicorchea de contratiempo (slot impar): normal si amp >= max-14 dB; ghost solo si hay golpe en las
          corcheas vecinas (forma parte de una carrera); si no, se descarta
        - apoyaturas: se cuentan sobre el golpe principal (flam = 1, ruff de 3 = 2)"""
        c0, ev = self.bar_events(bar)
        main = [e for e in ev if 'grace_of' not in e and 0 <= e['slot'] < self.sub]
        if not main: return {}
        amax = max(e['amp'] for e in main)
        occupied = {e['slot'] for e in main}
        pat = {}
        for e in main:
            s, a = e['slot'], e['amp']
            if s % 2 == 0:
                ghost = a < amax - 18
            else:
                if a >= amax - 14: ghost = False
                elif (s - 1 in occupied) and (s + 1 in occupied or s + 1 >= self.sub): ghost = True
                else: continue
            d = pat.setdefault(s, {'inst': [], 'ghost': ghost, 'grace': 0})
            for i in e['inst']:
                if i not in d['inst']: d['inst'].append(i)
        for e in ev:
            if 'grace_of' in e and 0 <= e['grace_of'] < self.sub and e['grace_of'] in pat:
                pat[e['grace_of']]['grace'] += 1
        return pat

    GRIDS = [('8', 4), ('4t', 3), ('16', 8), ('8t', 6)]   # (nombre, divisiones por medio compás), de simple a compleja

    def triplet_test(self, bar, strong_db=9, tie=0.04):
        """por cada mitad del compás elige la rejilla que mejor explica los golpes FUERTES:
        corcheas, tresillos de negra, semicorcheas o tresillos de corchea.
        Error normalizado por el paso (golpes al azar ~0.25); se prefiere la más simple si la diferencia es < tie."""
        c0, ev = self.bar_events(bar)
        main = [e for e in ev if 'grace_of' not in e]
        if not main: return [dict(half=h, grid='16', n=0) for h in range(2)]
        amax = max(e['amp'] for e in main)
        L = self.blen(bar); half = L / 2; out = []
        for h in range(2):
            a = c0 + h * half
            xs = [e['t'] for e in main if a - 0.04 <= e['t'] < a + half - 0.04 and e['amp'] >= amax - strong_db]
            if len(xs) < 2:
                out.append(dict(half=h, grid='16', n=len(xs))); continue
            errs = {}
            for name, div in self.GRIDS:
                st = half / div
                errs[name] = float(np.mean([abs((x - a) / st - round((x - a) / st)) for x in xs]))
            best = min(errs.values())
            grid = next(n for n, _ in self.GRIDS if errs[n] <= best + tie)
            # una rejilla de tresillos solo si de verdad hay golpes en posiciones de tresillo
            if grid in ('4t', '8t'):
                div = dict(self.GRIDS)[grid]; st = half / div
                tri_only = sum(1 for x in xs if (round((x - a) / st) % div) * (8 / div) % 1 > 0.01)
                if tri_only < 2: grid = '16' if errs['16'] < errs['8'] - tie else '8'
            out.append(dict(half=h, grid=grid, n=len(xs), errs={k: round(v, 2) for k, v in errs.items()}))
        return out

    def triplet_events(self, bar, h):
        """golpes de una mitad del compás cuantizados a tresillos de corchea (6 por mitad)"""
        c0, ev = self.bar_events(bar)
        half = self.blen(bar) / 2; a = c0 + h * half; st = half / 6
        res = {}
        for e in ev:
            if 'grace_of' in e or not (a - 0.03 <= e['t'] < a + half - 0.03): continue
            s = int(round((e['t'] - a) / st)) % 6
            res.setdefault(s, set()).update(e['inst'])
        return {k: sorted(v) for k, v in res.items()}

    @staticmethod
    def pattern_str(pat, sub=12):
        out = []
        for s in sorted(pat):
            d = pat[s]
            if sub == 16:
                lab = f"{s // 4 + 1}" + ['', 'e', '&', 'a'][s % 4]
            else:
                lab = f"{s // 2 + 1}" + ('+' if s % 2 else '')
            g = ('g' * d['grace']) if d['grace'] else ''
            out.append(f"{g}{lab}:{'+'.join(d['inst'])}" + ('()' if d['ghost'] else ''))
        return '  '.join(out)

    def describe(self, bar, labels=None):
        c0, ev = self.bar_events(bar)
        lines = [f"compás {bar}  (inicio local {c0:.3f}s)"]
        for e in ev:
            pos = e['slot'] / 2 + 1
            g = f"  APOYATURA → slot {e['grace_of']}" if 'grace_of' in e else ''
            lines.append(f"   {e['t']:.3f}s  amp {e['amp']:5.0f}  corchea {pos:4.1f} (res {e['res']:+.2f})  {'+'.join(e['inst']) or '?':8s} pitch {e['pitch']:.0f}Hz"
                         f"  rises BD{e['r']['BD']:.0f} SD{e['r']['SDb']:.0f} TOM{e['r']['TOM']:.0f} W{e['r']['WIRE']:.0f} C{e['r']['CYM']:.0f}{g}")
        return '\n'.join(lines)


def plot_bars(tx, bars, out, title=''):
    """revisión visual: espectrograma de la pista de batería + golpes detectados (color = instrumento,
    tamaño = intensidad, 'g' = apoyatura) sobre la rejilla local de semicorcheas"""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, librosa.display
    col = {'BD': 'red', 'SD': 'blue', 'HT': 'green', 'FT': 'darkgreen', 'CR': 'orange'}
    fig, axs = plt.subplots(len(bars), 1, figsize=(15, 2.6 * len(bars)))
    axs = np.atleast_1d(axs)
    for ax, b in zip(axs, bars):
        c0, ev = tx.bar_events(b)
        t0, t1 = c0 - 0.12, c0 + tx.blen(b) + 0.05
        seg = tx.y[int(t0 * tx.sr):int(t1 * tx.sr)]
        S = librosa.amplitude_to_db(np.abs(librosa.stft(seg, n_fft=1024, hop_length=64)), ref=np.max)
        librosa.display.specshow(S, sr=tx.sr, hop_length=64, y_axis='log', x_axis='time', ax=ax, cmap='gray_r', vmin=-60, vmax=0)
        for j in range(tx.sub + 1):
            x = c0 + j * tx.bstep(b) - t0
            ax.axvline(x, color='purple', lw=1.6 if j % (tx.sub // 2) == 0 else (0.8 if j % 2 == 0 else 0.3))
            lab = str(j // (tx.sub // 4) + 1) if tx.sub == 16 and j % 4 == 0 else ('&' if tx.sub == 16 and j % 4 == 2 else (str(j // 2 + 1) if tx.sub != 16 and j % 2 == 0 else ''))
            if lab and j < tx.sub: ax.text(x + 0.004, 9000, lab, color='purple', fontsize=9)
        amax = max([e['amp'] for e in ev] + [-20])
        for e in ev:
            for k, inst in enumerate(e['inst']):
                ax.scatter(e['t'] - t0, 60 + 40 * k, s=max(10, 160 + 8 * (e['amp'] - amax)), color=col.get(inst, 'gray'),
                           marker='v' if 'grace_of' in e else 'o', zorder=5)
        ax.set_title(f"{title} compás {b}: " + '  '.join(
            ('g' if 'grace_of' in e else '') + f"{e['slot']}:{'+'.join(e['inst'])}" + ('()' if e.get('ghost') else '') for e in ev if -1 <= e['slot'] < tx.sub), fontsize=9)
        ax.set_xlabel('')
    plt.tight_layout(); plt.savefig(out, dpi=58); plt.close()
