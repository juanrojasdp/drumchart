# Transcripción de batería a partitura — aprendizajes (base para la skill)

Caso de prueba: *Afuera* (Caifanes, cover), 6/8, ♩. = 126. Revisado por un baterista que conoce el tema.

## Objetivo del entregable
Partitura de batería **en sentido estricto**: que alguien que nunca escuchó el tema la lea a primera vista
"como si lo conociera". No un chart de secciones con slashes: grooves, fills, apoyaturas y cortes escritos nota por nota.
Formato: PDF vertical 3:4 (iPad), máx. 2 páginas, marcas de ensayo, tiempos del audio pequeños para cotejar.

## Pipeline (en orden)
1. **Separar batería**: demucs `htdemucs_ft`, modelo de batería `f7e0c4bc` (pesos desde Hugging Face
   `dokodesuka/htdemucs_ft`; `dl.fbaipublicfiles.com` está bloqueado). `pip install torch torchaudio demucs` con `--no-cache-dir` (si no, se cae por memoria).
2. **Pulso**: librosa beat_track + regresión lineal → tempo. Ajustar la fase con los backbeats del redoblante (onsets 1.5–5 kHz).
3. **SUBDIVISIÓN ANTES QUE COMPÁS** (error grave de la primera versión: asumí 4/4 y era 6/8):
   histograma de la fase de todos los onsets de batería respecto al pulso. Picos en 0, ⅓, ⅔ → ternario (6/8, 12/8);
   picos en 0, ½ → binario. Comparar el error medio a rejilla de 2/4 vs. 3/6 subdivisiones (aquí 39 ms vs 14 ms).
4. **Estructura**: niveles por stem (batería, voz, bajo, otros) y croma por compás. Los cambios de acorde confirman el "1".
   Detector de crash por compás (energía >5 kHz sostenida 120–450 ms tras el 1).
5. **Grooves = promedio sincronizado**: alinear y promediar todos los compases (o pares de compases) de una sección;
   medir el *ataque* (flux) por banda en cada semicorchea. Lo constante aparece nítido, lo variable se diluye.
   Revisar si las semicorcheas están vacías (aquí sí → grooves en corcheas). Patrones de 2 compases: promediar pares.
6. **Identificar instrumentos por espectro promediado del ataque**:
   hi-hat = solo 4–10 kHz; semiabierto si decae lento (<8 dB a 90 ms); ride = colchón continuo con ataques suaves;
   ghost = mismo pico tonal que el redoblante (~220 Hz aquí) pero más débil; cross-stick = tono corto ~500 Hz.
   Cruce entre bandas esperado: el redoblante aparece en la banda del bombo y viceversa → no es nota faltante.
7. **FILLS = transcripción golpe a golpe** (`drumtx.py`), NO promedio:
   - envolventes por banda a ~1 ms; onsets por derivada; fusionar dobles < 30 ms quedándose con el pico más fuerte;
   - descartar eventos sin instrumento reconocible (ondulaciones, fugas del bajo);
   - **rejilla local por compás** (búsqueda de desplazamiento ±0.45 corchea): el baterista se adelanta 30–70 ms en fills;
   - cuantizar a semicorcheas; **apoyatura** = golpe a < 0.6 semicorchea (o < 0.75 si el siguiente está justo en rejilla)
     antes de uno más fuerte (≤ 18 dB más débil) → flam (1) / ruff (2+);
   - resonancia: un tom que se repite con el mismo tono y menos fuerza en < 400 ms = el mismo tom sonando;
   - dinámica: < máx−26 dB descartar; corchea < máx−18 dB → ghost; semicorchea de contratiempo < máx−14 dB solo si forma carrera.
   - redoblante vs tom: calibrar el tono del redoblante con los backbeats; tom = tono lejos del redoblante y más subida en 70–170 Hz que en 170–300 Hz.
8. **Revisión visual obligatoria de cada fill** (`plot_bars`): espectrograma + golpes detectados sobre la rejilla local.
   Las decisiones finales van a un JSON de fills (`fills_<tema>.json`) con `conf` (alta/media/baja) y `src` (auto/user).
9. **Notación** (`notation.py` + Verovio/MEI): manos plica arriba, pies plica abajo; grupos por pulso; corcheas agrupadas
   (negra+corchea) cuando no hay semicorcheas; si hay, pares de semicorcheas con barra por grupo; apoyaturas antes del golpe;
   ghosts con paréntesis (`head.mod="paren"`). Repeticiones con signos + "N×", `multiRpt` para compases iguales,
   `multiRest` para tacet. Cada sección empieza al inicio de sistema; el cambio de página en un groove repetido, nunca en un fill.
10. **Verificar**: expandir la partitura a todos los compases (`Score.X`) y comparar contra el audio
    (`verify.py`: global por semicorchea y `verify_fills` con rejilla local). Aquí: 91 % de bombos y 97 % de golpes de fill escritos con ataque real.

## Correcciones del baterista (verdad de referencia)
- La "corchea" antes del compás 8 era un **ruff de 3 golpes** (2 apoyaturas) hacia una **negra de redoblante**; la corchea siguiente es **tom**.
- En muchos fills **la 2ª corchea son dos semicorcheas** (patrón recurrente del baterista): redobles antes de cada coro (c. 55, 131, 247) y fills de estrofa/coro (c. 40, 64, 116).
- Lección: un detector que solo mira corcheas pierde semicorcheas y apoyaturas; hay que transcribir los fills a 16avos con rejilla local
  y buscar explícitamente apoyaturas antes de los golpes fuertes. Los patrones recurrentes de un baterista son un buen *prior* para revisar.

## Errores técnicos que no hay que repetir
- Índice de envolvente: si el hop es 44 muestras a 44.1 kHz, cada muestra es 0.9977 ms, no 1 ms → a los 53 s son 120 ms de error. Usar siempre `t = i*hop/sr`.
- Rejilla fija en fills: los golpes caen "entre" corcheas y parecen semicorcheas falsas. Siempre rejilla local.
- Índice automático de "fill" con umbral fijo: los fills suelen ir más suaves que el backbeat → se escapan.

## Límites honestos
Aperturas exactas del hi-hat, acentos dentro del ride, mano de cada golpe y golpes muy suaves junto a fugas del bajo
no se leen con confianza en la pista separada. Marcarlos como dudosos y dar segundos para revisar.

---
# Caso 2: *Mi Generación* (Poligamia, cover) — 4/4, ~135 BPM, SIN click

## Qué cambió en el pipeline
- **Rejilla variable** (`grid.py`): beat_track sobre la pista de batería con `tightness` baja, cada pulso ajustado al golpe
  fuerte más cercano (±45 ms) y suavizado. `tempo_report` decide si hubo click: desviación de una recta > 20 ms → sin click
  (aquí 21.6 ms, tempo local 132–138, máx 205 ms). Cada compás tiene su propio largo; todo lo demás trabaja por compás.
- **Intro sin batería**: la rejilla de la batería empieza cuando entra la batería; antes se usa la rejilla de la mezcla y se unen.
- **El "1" con armonía**: en 4/4 rock el bombo pesa parecido en 1 y 3 → la batería solo da la paridad (backbeat).
  El cambio de acorde (novedad de croma de bajo+otros por pulso) fija el 1. Aquí también hubo cambios en el pulso anterior (anticipaciones).
- **Subdivisión**: test por fase dentro del pulso LOCAL (no del tempo medio). Binario claro: masa en 0 y ½, nada en ⅓.
- **Grooves con rejilla variable** (`grooves.py`, `avgimg.py`): estirar cada compás al mismo largo antes de promediar.
- **Conteo por compás** (cadena K/s por semicorchea) para ver si el groove es fijo, de 2 compases o improvisado.
  Aquí el bombo base de estrofa/pre-coro es 1, 1&, 2&, 3, 3&, 4& (más común); la estrofa 1 tiene variaciones → se escribe el patrón base.
- **Hi-hat abierto vs cerrado**: decaimiento de >6 kHz a 90 ms (cerrado decae >15 dB). Pre-coro: abierto en negras, cerrado en "&".
- **Crash al "1" de cada compás**: energía >5 kHz sostenida 0.1–0.4 s tras el 1, comparada con antes.
- **Breaks con hits de banda**: la envolvente de la mezcla NO sirve (guitarras sostienen); se transcriben desde la batería y se
  comparan los dos breaks entre sí (aquí coinciden: misma figura de hits).
- **Ritardando final**: si los golpes del último fill se atrasan progresivamente respecto a la rejilla (+0.1, +0.3, +0.8, +1.3
  semicorcheas), no son otras figuras: es rit. → escribir el ritmo musical y marcar "rit." + calderón en el golpe final.

## Errores encontrados y corregidos
- El verificador de fills usaba tolerancia fija (35 ms) y el desplazamiento del detector → falla en paradas y sin click.
  Ahora alinea contra el patrón ESCRITO (±0.5 semicorchea) con tolerancia relativa (0.35 semicorchea): 83 % → 98 %.
- Clasificador de platillos: el ataque del redoblante dispara "crash" en los backbeats a este tempo → para platillos confiar en
  promedios/decaimientos por sección, no en la clasificación golpe a golpe.
- Verovio: `scale` encoge toda la página (no mete más música). Para meter más, agrandar pageWidth/pageHeight (page_factor).

## Resultado de verificación
Fills: 124/127 golpes escritos con ataque real (98 %). Bombo: 95 % de lo detectado está escrito. Afuera (regresión): 96 %.

## Correcciones del baterista en *Mi Generación* → reglas nuevas (implementadas)
1. **Flam en la entrada** (c. 10): el detector fusionaba golpes a < 30 ms y perdía el flam.
   → fusión solo < 18 ms; dos golpes de parche a 18–52 ms = flam (apoyatura sobre el segundo, aunque el primero suene igual).
2. **Platillos inventados en fills**: el ataque del redoblante disparaba "crash".
   → crash solo si el agudo decae LENTO (pendiente < 55 dB/s medida hasta el siguiente golpe); dentro de fills, solo con bombo y ataque muy fuerte.
     Por defecto un fill NO lleva platillos.
3. **Toms inventados** (último golpe del fill = redoblante, no tom): → tom solo si el tono está lejos del redoblante (< 0.75× o > 1.35×),
   domina la banda de tom, casi sin bordonero y el parche resuena. El cuerpo grave del bombo no es redoblante. Tom de piso vs bombo en fills:
   sin clic de parche y la banda grave decae lento.
4. **Bombo en el 1 cada dos compases** (coro), inaudible en esta mezcla: el bajo tapa la banda grave en los tiempos fuertes.
   → `parity_kick_report`: comparar siempre compases 1º/2º de cada par y medir si el bombo es detectable (bombo conocido vs semicorcheas vacías).
     Si no es concluyente, escribir el patrón musicalmente más probable (en rock: bombo en el 1 del 1º compás de cada par) y MARCARLO para revisión.
     Regla general: con mezclas pobres, la ausencia de detección no prueba ausencia de golpe.
5. **"Parada" que no era parada** (c. 50): si en un compás desaparece casi todo pero la sección sigue, asumir que el groove continúa
   (el platillo de ritmo suele quedar enmascarado) y escribir encima solo el fill detectado.
6. **Ride campana/cuerpo** (coro): `ride_bell_test` compara la "tonalidad" del ataque (picos fijos 1–8 kHz) a tiempo vs a contratiempo.
   Aquí 15 vs 4–6 (ratio ~3; con hi-hat el ratio es ~1). Notación: campana = cabeza de diamante en la línea del ride.
7. **Hi-hat en los breaks**: crash solo en el 1; el HH cerrado sigue en corcheas. El HH cerrado casi no deja ataque detectable bajo
   los hits → el platillo de ritmo de una sección se decide por sección (promedios), no golpe a golpe; ante la duda, mantener el de la sección anterior.
8. **Ride en negras en solo y outro**: idem: si hay energía aguda sostenida y periódica, hay platillo de ritmo aunque no se detecten ataques.
9. **Tresillos dentro de un tema binario** (fills del solo): `triplet_test` compara, por medio compás y solo con golpes fuertes,
   rejillas de corcheas, tresillos de negra, semicorcheas y tresillos de corchea (error normalizado por el paso, preferencia por la más simple).
   Detecta bien c. 118 (tresillos de corchea) y c. 126 (tresillos de negra). Falla en c. 110: tresillo de negra tocado tarde/irregular
   → si los golpes no encajan bien en ninguna rejilla (error > 0.15 en todas), marcar "figura dudosa" y considerar tresillo.
   Notación: `tup` en BarSpec (`<tuplet>` de Verovio), 8t = 6 por medio compás, 4t = 3.

## Verificación tras correcciones
Fills (sin platillos de ritmo): 101/104. Tresillos: 27/27 golpes escritos con ataque cerca. Afuera (regresión): 97 %.
El HH/ride de los breaks no deja ataques detectables (por eso la verificación con platillos baja a 113/148): esperado.

---
# Caso 3: *R U Mine?* (Arctic Monkeys) — 4/4, ~97 BPM, batería muy variada y sincopada, buena grabación

## Qué falló del pipeline anterior y qué se agregó
- **Rejilla**: `beat_grid` sobre la batería se rompe con silencios de batería (paradas, breaks) → residuos de 500 ms.
  Solución: beat_track con `tightness` alta (800) sobre una envolvente combinada (batería donde suena, mezcla donde no),
  luego ajustar cada pulso al golpe fuerte más cercano (±40 ms) y suavizar con ajuste lineal local. Resultado: ±27 ms, tempo 96.5–97.9.
- **El "1"**: con groove sincopado el bombo/redoblante no da la fase; la novedad armónica por fase de pulso sí (consistente en todo el tema).
- **Clasificador por bandas fijas → inservible en este kit** (marcaba "redoblante" en casi todo). Nuevo `clusters.py`:
  1. detector sensible (1041 ataques), 2. huella espectral de cada ataque (forma log-mel 5–60 ms, subidas por banda,
  bordonero 2–5 kHz, decaimiento de graves/toms/agudos, tono 70–400 Hz), 3. k-means para ver qué familias de golpes hay,
  4. `rule_label` con umbrales calibrados por canción:
     redoblante = parche CON bordonero; tom = parche SIN bordonero que resuena (tono por encima/debajo → HT/MT/FT);
     bombo = subida grave con tono < 100 Hz (bombo largo: no exigir decaimiento); crash = agudos que se sostienen;
     descartar re-disparos sin subida real y "toms" cuya energía grave CRECE después (fuga del bajo).
  En este kit el tom medio está afinado igual que el redoblante (~180 Hz): solo el bordonero los separa.
- **Crash + bombo en unísono disparan "redoblante" falso** (el crash sube la banda del bordonero). Regla: redoblante
  coincidente con bombo+crash se descarta salvo en el backbeat.
- **Sin platillo de ritmo**: autocorrelación de la envolvente >6 kHz por sección; si no hay periodicidad de corchea/negra,
  no se inventa hi-hat/ride (aquí los agudos solo acompañan a los redoblantes y a los crash).
- **De la detección a la partitura** (`events_to_barspec`, `spec_diff`): cada compás se escribe desde los golpes detectados;
  si difiere del groove de su sección en ≤ 1–2 golpes se escribe el groove (el ruido del detector no ensucia la lectura);
  compases idénticos consecutivos → símbolo de repetición; compases vacíos → silencio de compás.
- **Paginación**: Verovio con saltos manuales no pagina solo → `Score(per_system=4, systems_per_page=N)`.

## Verificación
516/517 golpes escritos tienen ataque real (99.8 %); fills 146/146. Los ataques "no escritos" que reporta el verificador
son casi todos fraccionarios (x.4–x.6: colas del bombo, fuga del riff); el recurrente en el "a" del 3 de la estrofa
puede ser un bombo suave → marcado para revisión.

## Correcciones del baterista en *R U Mine?* → reglas nuevas
1. **Hi-hat abierto omitido en las estrofas**: el HH abierto suena como colchón continuo y casi no deja ataques; la
   autocorrelación lo descartó. → Medir SIEMPRE el nivel y la subida >7 kHz por semicorchea promediados por sección:
   colchón casi plano (±5 dB) en toda la sección = HH abierto (o ride lavado) aunque no haya ataques; el ritmo exacto no es
   visible → escribir corcheas y marcarlo para revisión.
2. **Hi-hat cerrado en el coro**: subidas >7 kHz en TODAS las corcheas (aunque los crash dominen) y nivel que cae entre
   golpes = HH cerrado en corcheas. La autocorrelación falla cuando hay acentos de crash: usar promedios por posición.
3. **Tiempos de fill sin HH**: si en un tiempo hay toms o ≥3 golpes de mano, las manos están ocupadas → no poner HH ahí.
4. **Cortes repetidos marcados distinto**: el crash de un corte enmascara golpes del siguiente; compases paralelos deben
   salir iguales → `parallel_consensus` (mayoría por posición + marcar diferencias). Si el usuario corrige uno, aplicar la
   corrección a los compases con la MISMA huella detectada (aquí: cortes de la intro → golpes del break) y marcarlo.
5. **Golpes simultáneos de dos toms** y **HH abierto con bombo** en fills: el detector los leía como bombo + redoblante o crash.
   Los parches sin bordonero con dos tonos a la vez = dos toms; HH abierto + bombo = agudos con ataque corto + grave.
6. **Seisillos leídos como semicorcheas**: `beat_grid_test` por TIEMPO (semicorcheas / tresillo de corchea / seisillo),
   SOLO con golpes fuertes (±10 dB del máximo del compás; con todos los ataques, las resonancias dan falsos seisillos).
   Calibrado contra la verdad del usuario (c. 10 y c. 2 en semicorcheas). Notación: `tupb` (tresillo/seisillo por tiempo).
   La ocupación de cada posición del seisillo sale de los ataques fuertes; el instrumento, del golpe etiquetado más cercano.
7. **Galopas** (dos semicorcheas + corchea / corchea + dos semicorcheas): figura frecuente en fills de rock; revisar que no
   se escriban como corcheas sueltas.

## Segunda ronda de correcciones en *R U Mine?* → reglas nuevas
1. **Compás perdido al final**: el código transcribía `range(1, 80)` y escribía un "golpe final" inventado. → Transcribir SIEMPRE
   hasta que se acabe la energía de la batería (extender la rejilla más allá del último pulso detectado) y verificar que el
   número de compases escritos = compases con batería. Aquí el tema termina con el mismo corte de la intro.
2. **Cortes de banda ≠ fills**: un compás casi vacío con pocos golpes a contratiempo (aquí bombo + HH cerrado en 3& y 4&)
   es un corte; no rellenar con el groove ni con hi-hat. Las correcciones del usuario son COMPLETAS: no agregarles nada.
3. **Corte obligado sobre un fill** (negras de bombo + crash ahogado con la mano, c. 56): el crash ahogado se corta en seco
   (el agudo cae rápido aunque haya ataque fuerte) → no confundir con redoblante; escribir el fill y encima las negras.
4. **Secciones que se repiten (intro ↔ break ↔ final)**: si una figura corregida reaparece con la misma huella, aplicar la
   misma figura. Los cortes de la intro, del break y el final son idénticos.
5. **Crash en tiempos fijos** en un groove (final: 1, 2 y 3) aunque el detector marque solo algunos: decidir por sección.

## Puntaje de confianza (`confidence.py`)
Por compás: golpes fuertes en la rejilla no escritos (unexp), ambigüedad de instrumento (inst), ambigüedad de figura
(rhythm, margen entre rejilla de semicorcheas / tresillo / seisillo), cobertura (cov). Procedencia: corregido por el
músico = 1.0; inferido sin ataque visible × 0.75. Global = promedio ponderado (fills pesan 2) × calidad de mezcla.
Calibración con la v1 de R U Mine contra los compases que el músico corrigió: AUC 0.76 (cov y grid no separan: lo que se
escribe casi siempre tiene ataque; el error está en lo que FALTA y en el instrumento). v1 = 62 %, v3 = 72 %.
Pesos ajustados con la misma canción → optimista; recalibrar con cada canción nueva corregida.

---
# Caso 5: *Prófugos* (Soda Stereo, en vivo) — 4/4, ♩ 125→130 (acelera), hi-hat en semicorcheas, 177 compases

## Nuevo en la herramienta
- `grid.robust_grid` y `grid.downbeat_by_harmony` empaquetan lo aprendido (rejilla combinada + '1' por armonía); el
  acelerando en vivo (125→130) se sigue sin problema con la rejilla variable.
- **Hi-hat en semicorcheas**: sus golpes son tan suaves que la regla de "subida mínima" los descartaba como ruido; en el
  agrupamiento forman 8 grupos de golpes suaves repartidos por todas las semicorcheas. → `cluster_roles` marca esos grupos
  como 'HH' y el hi-hat se escribe por sección con `grooves.hihat_profile` (ataque y caída por semicorchea):
  cerrado = cae > 8 dB antes de la siguiente; corcheas = ataques solo en tiempos y "&"; colchón (caída < 4 dB y casi sin
  ataques) = semiabierto/crash-ride → supuesto, marcado.
- **Grupos espectrales limpios mandan sobre las reglas** para bombo/redoblante (`hybrid_label`): el acento del hi-hat sobre
  el bombo disparaba "redoblante" en 1 y 3. Golpes con subida fuerte de parche dentro de un grupo de hi-hat → reglas
  (los toms son pocos y no forman grupo propio).
- **Groove por mayoría de votos por sección** (`parallel_consensus`) + tabla de frecuencia por posición: muestra qué es
  groove (≥ 75 %), qué es variación y dónde el detector pierde golpes (bombo al 18–36 % en secciones con colchón agudo →
  escribirlo y marcarlo como supuesto).
- **`builder.py` (ensamblador genérico)**: un compás se escribe como el groove de su sección salvo que tenga ≥ 2 golpes DE
  MÁS; los que faltan no cuentan. Hi-hat por sección, tresillos por tiempo en fills, procedencia por compás para la confianza.
- **Prueba de tresillos más estricta para vivo**: el tempo flotante producía falsos tresillos/seisillos; ahora se exige que
  las semicorcheas encajen mal (error ≥ 0.14) y la rejilla ternaria ≤ 0.7 × ese error. R U Mine conserva sus seisillos (21, 47, 56).
- Márgenes: las marcas de ensayo largas se cortaban a la izquierda → margen izquierdo 120.

## Resultado
Fills: 224/225 golpes escritos con ataque real. Confianza global 68 %. Los compases más dudosos están en el coro (colchón
agudo, bombo tapado) y en el puente A.

## Prófugos — ronda 1 de correcciones (primera mitad)
Corrección del músico → regla general aplicada en el código:
1. **Anacrusa al inicio** (c. 1 = negra bombo+crash y 2 semicorcheas de redoblante): el primer compás no se rellena con el groove ni con hi-hat. → `grooves.hihat_presence()` mide por compás si hay ataques de hi-hat en las semicorcheas débiles; `Builder.hh_present` evita escribir hi-hat en compases de fill escasos (umbral 1.5 dB, solo en secciones con HH cerrado; en 'wash' la medida no sirve).
2. **Carreras incompletas** (c. 9 tiempo 4, c. 37, c. 77): en un fill, los golpes suaves dentro de una carrera de semicorcheas se pierden. → `builder.complete_runs()`: si un tiempo tiene ≥ 2 golpes de mano con huecos entre ellos, se completa con el instrumento dominante (el compás queda como 'inferido').
3. **Figuras incoherentes en tresillos** (c. 37, 65, 77): un tiempo de tresillo/seisillo con una o dos notas y muchos silencios no es una figura que un baterista lea así. → En `Builder.tuplets`, un tiempo solo pasa a tresillo/seisillo si las manos llenan al menos la mitad + 1 de las subdivisiones; si no, se queda en semicorcheas. Cada tiempo debe sumar figuras completas.
4. **Correcciones parciales** ("tiempos 1-2 perfectos, 3-4 así"): `Builder.patch(b, fn)` aplica la corrección sobre lo generado sin reescribir el compás entero.
5. **Límites de sección por la voz y la armonía**: el coro es donde se canta "no seas tan cruel" (D A E B D A E G C). **Las frases pueden tener 9 compases**; no forzar 8. Etiquetar con la letra cuando sea posible.
6. **Puente sin hi-hat** (bombo en negras + toms): ahí el bombo y los toms hacen vibrar el bordonero por simpatía, así que el rasgo 'wire' deja de separar el redoblante de los toms. → `clusters.hands_from_onsets()` clasifica por TONO (≥0.88×redoblante con bordonero = SD; 0.70-0.88 = tom agudo; 0.45-0.70 fuera de los golpes de bombo = tom de piso). El bombo en negras lo dio el músico.
7. **Compases sobrantes** al final de una frase (71, 109): se escriben aparte como CORTE y se señalan para revisar, en lugar de estirar la sección.
8. **Analogía**: lo corregido en la primera mitad (coro de 9, puente de 4, compás sobrante) se replica en la segunda mitad cuando la armonía se repite, como 'inferido'.

## Prófugos — ronda 2: EL CONTEO DE COMPASES ES LO PRIMERO
> "No importa si algún ritmo queda con un error o si un fill queda inexacto, pero el conteo de los compases sí debe ser muy fiel. Si no lo es, la partitura es literalmente inservible."

Errores de conteo cometidos: puentes de 5 (eran 4 contando el corte), coro 2 de 9 (eran 10), coro final +1, tramo bajo 6 (eran 8), subida 7 (eran 8), final +2 y el último compás (negra de bombo) fuera de la rejilla.
Causas: (1) se copió la longitud del primer coro al segundo; (2) se puso el "compás que sobra" como sección aparte en vez de mover el límite; (3) la rejilla terminaba antes del último golpe; (4) límites puestos a ojo.

Reglas nuevas (obligatorias, en código):
1. **Cada límite de sección se verifica con dos evidencias independientes**: la armonía por compás (el ciclo de acordes de la frase: aquí D A E B D A E G C C = 10) y un cambio de textura de la batería (entrada/salida del hi-hat con `hihat_presence`, energía, voz). En Prófugos el HH desaparece exactamente en los compases 68 y 106: ahí empiezan los puentes.
2. **Nunca asumir múltiplos de 4 ni copiar la longitud de una sección anterior**: cada repetición se cuenta otra vez.
3. **Un compás que "sobra" significa que un límite está mal**, no que hay una sección extra. Se corrige moviendo el límite.
4. **La rejilla llega hasta el último golpe**: `grid.extend_to_last_hit()` agrega compases mientras haya ataques de batería al final.
5. **`Builder.check_count()`**: las secciones deben ser contiguas y cubrir exactamente todos los compases de la rejilla, o el programa falla.
6. **`verify.count_from_mei()`**: verificación final que recuenta el MEI renderizado (expandiendo repeticiones) por sección. El reporte al músico incluye el conteo por sección.
7. Las secciones que son "el mismo ritmo de X" usan `groove_only=True`: no se inventan fills sobre ellas.
8. **Puentes con toms** (`tom_probe.bar_from_probe`): tono resonante de cada golpe (FFT 15-130 ms): redoblante ≈ 207 Hz con bordonero, tom agudo 150-195 Hz, tom de piso 115-150 Hz, < 115 Hz con grave fuerte = bombo. Se descartan golpes débiles (banda de tom < 8 dB).
9. Apoyaturas sobre la voz de pies (p. ej. negra de bombo con ruff en el tom de piso): `grace_inst` en el compás; la apoyatura se dibuja una sola vez.

## crushcrushcrush (Paramore) — primera pasada (sin correcciones aún)
Estudio con click (♩ 137 estable), golpes muy presentes, casi todo en negras.
1. **La rejilla debe empezar en el primer golpe**: el rastreador de pulsos arrancó en 5.3 s y la batería entra en 0.5 s.
   Se extendió hacia atrás con el periodo, ajustando a los ataques (±40 ms). La fase del "1" salió de redoblante en 2/4 + novedad armónica.
2. **El tono 70-400 Hz miente con el bajo filtrado en el stem** (C#2 ≈ 69 Hz dominaba todos los golpes): medir tono desde 85-100 Hz.
3. **Plantillas propias (`templates.py`)**: bombo y redoblante aprendidos de sus posiciones seguras en la estrofa; cada golpe
   se descompone por NNLS (bombo + redoblante + platillo) sobre mel comprimido (^0.33, si no el grave domina todo).
   Residuo grave alto + tono 85-140 Hz = tom de piso. Un golpe con peso de bombo menor que el de redoblante NO lleva bombo
   (el cuerpo del redoblante se parece al bombo).
4. **Platillos por sección por nivel y caída en 7-11 kHz en cada semicorchea**: negras con caída rápida = HH en negras;
   nivel casi constante = crash/ride abierto (colchón); nivel más alto en los "y" = HH abierto en los "y".
   Nuevos modos de `add_hh`: '4', 'CR4', 'R4', 'R8', 'HO&'.
5. `complete_runs` no rellena tiempos escritos en corcheas (solo completa carreras que ya tienen semicorcheas impares).
6. Tresillo en un tiempo solo con las 3 notas; seisillo con ≥ 5 (estudio con click: casi nunca hay tresillos sueltos).
7. Secciones sin marca de ensayo (`noreh=True`) para cambios de groove dentro de una misma sección.

## Cambio de enfoque (dic 2026): banco de pruebas contra transcripciones humanas
Datos (descargables desde aquí vía Hugging Face; Zenodo y GitHub bloqueados):
- **Slakh2100** (copia reducida DreamyWanderer/Slakh2100-FLAC-Redux-Reduced): mezcla + MIDI alineado de todos los instrumentos,
  1421 canciones; batería sintetizada. Subconjunto variado de 120 (`bench/subset.json`): 3/4, 6/8, 12/8, cambios de compás,
  swing, semicorcheas, toms, ride, lento, rápido, tempo variable. Ojo: los MIDI de Lakh son amateurs; a veces anotan a mitad o
  al doble de tempo y meten compases de 1/4 o 2/4 raros → errores de "nivel métrico" que no son errores de conteo.
- **MDB Drums++** (xavriley/MDBDrumsPlusPlus): 23 baterías reales solas con anotación MIDI de golpes (sin compases).
Métricas (`bench/evaluate.py`, `bench/report.py`): conteo de compases de la canción COMPLETA (no solo el tramo con batería;
los falsos platillos en intros sin batería inflaban el tramo), clase de error (exacto, ±1-2, ±3-8, nivel métrico, grave),
métrica, F de pulsos y de "unos", F de golpes por clase (±50 ms).

Resultados clave:
1. Mis reglas a mano NO generalizan (MDB, F por clase): BD 0.42, SD 0.61, HH 0.10, toms 0.01, platillos 0.14.
2. **ADTOF** (Frame_RNN, 359 h de música real; ONNX `thebluescreen/adtof-drums-onnx`, CC BY-NC-SA) sobre la mezcla, sin separar:
   BD 0.93, SD 0.86, HH 0.76, toms 0.28, platillos 0.73. → reemplaza mi detector. Se corre por trozos de 60 s (memoria).
   Sin demucs: de 3 min a <1 min por canción.
3. **Beat This!** (ONNX `thebluescreen/beat-this-onnx`, MIT) da pulsos y probabilidad de "uno" sin compás fijo.
   Con una **cadena de compases (Viterbi)** sobre esa probabilidad —longitud normal m pulsos, otra longitud cuesta P=6— el
   conteo queda estable aunque el detector pierda o invente "unos". Prófugos automático: **178 compases, igual al confirmado**,
   todos los "unos" sobre la rejilla corregida a mano.
4. **Conteo por DURACIÓN del compás** (`beatthis.bar_dp_duration`): el rastreador mete pulsos de más (tramos a doble tempo)
   o de menos (intros a mitad de tempo); contar pulsos por compás rompe el conteo. La DP sobre los pulsos cuesta
   w·|log(duración/L)| por compás (w=16) + la probabilidad de "uno". Más relleno de huecos de 2×/3× (`fill_beats`).
   Slakh 120, del primer al último bombo/redoblante: exacto 30% → 40%; P (castigo a compás de otra longitud) casi no influye.
5. Causas de lo que queda (120 canciones): exacto 48 · interior bien pero la batería detectada empieza/termina en otro lado 18 ·
   nivel métrico (6/8↔12/8, mitad/doble) 12 · referencia MIDI dudosa (anotada a mitad de tempo) 11 · interior ±1-2: 20 ·
   interior grave 11.
6. Golpes en Slakh (batería sintetizada) bajan respecto de MDB (real): HH 0.53, toms 0.36, platillos 0.35. Los umbrales de
   ADTOF no se deben ajustar con Slakh solo (sonidos sintéticos); calibrar con MDB + canciones reales corregidas.
7. La caché (`bench/cache/*.npz`: activaciones + pulsos + probabilidades) permite re-evaluar las 120 canciones en ~20 s:
   así se ajusta cualquier regla nueva sin volver a correr las redes. Mitad para ajustar, mitad para validar.

## Motor v2 integrado a la partitura (`engine.py`, primera prueba: crushcrushcrush)
- Rejilla: Beat This + DP por duración; los límites salen del primer/último instante con activación ADTOF ≥ 0.08
  (el detector de inicio de la música agarró un ruido en 0 s). El último golpe, aunque caiga justo en el "uno", abre su compás.
  Resultado: 107 compases, todos los "unos" sobre la rejilla verificada a mano.
- Golpes: ADTOF; en tramos suaves (batería < −15 dB del máximo) umbral × 0.35 (intros en crescendo). Toms partidos por tono
  (< 140 Hz piso), hi-hat abierto si el agudo cae < 6 dB en 170 ms, platillo = crash.
- Groove por sección = lo que aparece en ≥ 50 % de sus compases (`section_groove`); los platillos salen detectados,
  ya no de modos de oído. Sin notas de texto viejas (eran suposiciones mías).
- Diferencia clave con la v1: el hi-hat de las estrofas sale en CORCHEAS (yo había supuesto negras por la caída del agudo).
- Pendiente: primer compás de la intro casi inaudible (el detector no lo ve); ride vs crash; la confianza está calibrada para
  el motor viejo y no se muestra hasta recalibrarla.

## crushcrushcrush — correcciones sobre el motor v2 (5 dic 2026)
Juan: "casi todos los fills están correctos y los ritmos también". Errores y reglas nuevas:
1. **Fill inventado (c. 8) y redoblante fantasma (pre-coro)**: el umbral bajo para intros suaves se aplicaba en estrofas suaves.
   Regla: el umbral bajo solo vale donde no hay golpes normales a menos de 1 s (`engine.events`).
2. **Toms que son resonancia del bombo** (pre-coro, subidas, inicio del puente: "solo bombo"): ADTOF marca tom en bombos con
   mucho cuerpo. Regla `kick_bleed_filter`: en una sección, si los toms aparecen en ≥ 60 % de los compases, ≥ 75 % caen con el
   bombo y ≥ 80 % en negras → fuera. Con esa regla el programa encuentra SOLO las 4 secciones corregidas, sin tocar los fills
   con toms ni la intro (toms en corcheas).
3. **Puente c. 73-76**: el bombo sigue en negras aunque ADTOF lo pierda bajo los toms; dos toms a la vez (agudo + piso);
   corcheas del c. 76 con crescendo. Pendiente de regla: cuando hay toms sobre los tiempos, no dar por ausente el bombo
   (mismo principio que el bombo enmascarado de Mi Generación).
4. **Hi-hat abierto en el 4 dentro de un groove** no es un fill: `Builder.patch(..., fill=False)`.
5. **PDF**: `score.render_fit` revisa cada página renderizada y, si un sistema toca el borde inferior, repagina con uno menos.
6. `Builder.extra_ctrl[b]` para indicaciones por compás (reguladores de crescendo).
7. Confirmado: el 2º pre-coro SÍ lleva redoblante desde el primer compás (lo detectado era correcto). Refuerza la regla de
   Prófugos: una corrección hecha a una sección no se copia sola a su repetición; cada repetición se verifica con el audio.

## Slakh completo + confianza v2 (5 dic 2026)
- `bench/full.py`: procesa las 1412 canciones con batería por tandas (descarga → caché → borra audio), reanudable.
- **Confianza v2 (`conf2.py`)**: regresión logística por compás sobre rasgos del motor (margen mínimo y medio de las
  activaciones sobre el umbral, picos ambiguos entre 0.5× y 1× umbral, probabilidad de "uno", desviación de duración,
  presencia de toms/platillos, clases activas, densidad). Etiqueta: compás que existe en la referencia y coincide en todas
  las clases a semicorcheas. Con 180 canciones (validación por canciones separadas): AUC por compás 0.83 (la v1: 0.76),
  bien calibrada por deciles, error medio por canción 7.8 puntos. Lo que más baja la confianza: picos ambiguos, platillos, toms.
  Ojo: calibrada en batería sintética → recalibrar con las canciones reales corregidas por Juan.
- **Regla refutada por el banco**: "bombo tapado por tom" (agregar bombo en negras si los compases vecinos lo tienen y hay tom).
  Es cierto que ADTOF pierde bombos bajo toms (70 % vs 89 %), pero en Slakh los bateristas suelen soltar el bombo en los fills
  con toms: la regla empeora 22-29 canciones y mejora 8-10. Queda apagada (`engine.kick_under_toms`). En crushcrushcrush el
  puente se corrigió a mano. Lección: medir antes de generalizar una corrección de una sola canción.
- **Compases de 2/4 intercalados** (canciones con cambios de compás: 24 % exactas): la DP por duración los fundía con el
  compás vecino ("compases" de 6 pulsos). Ahora un compás de media duración se acepta con costo fijo 8 (`alt=[(0.5, 8)]`,
  probado contra 2.5/4/6/10/12 y con 3/4 de duración, que no aporta). En 410 canciones: exactos 199→203, graves 28→22,
  con cambios de compás 18→26 de 76. Prófugos (178) y crushcrushcrush (107) siguen exactos. Validar con las canciones nuevas.
- **Validación con canciones nuevas** (176 que no participaron en el ajuste): la regla de 2/4 queda casi neutra
  (interior bien 112→113, graves 13→12, con cambios de compás 8→8 de 34). La ganancia en las 410 de ajuste era en parte
  sobreajuste. Se mantiene (no daña), pero el problema de los cambios de compás sigue abierto.
- Estado (574 canciones evaluadas): conteo exacto 49.8 %, interior correcto 67.9 % (76.9 % sin refs dudosas ni nivel
  métrico). Métrica de 4 detectada bien 97 %; 6/8 y 2/4 casi nunca (6 %): el siguiente frente es la métrica compuesta.
- Confianza v2 reentrenada con 58 716 compases de 586 canciones (`conf2_model.json`): validación en 196 canciones
  separadas → AUC 0.84, error medio por canción 9.4 puntos.
- Procesamiento: 588 de 1412 en caché. Retomar con `python3 -m bench.full` (reanudable).

## Slakh completo, 2ª tanda (5 dic 2026, noche)
- **Métrica correcta = duración del compás**, no número de pulsos: en 6/8 el sistema detecta 6 corcheas por compás con la
  misma duración que la referencia (que dice "2 pulsos de negra con puntillo"). 6/8: 68 % misma duración, 26 % al doble
  (12/8) → elección de escritura, no error de conteo. "2/4" del MIDI: 78 % leído como 4/4 (también elección de escritura).
- **Errores interiores en 4/4 estable**: el patrón dominante es un compás falso de 2 pulsos seguido de un tramo largo
  corrido medio compás. Verificado con los crashes del PROPIO MIDI: en 21 de 40 casos caen en nuestros "unos" → el MIDI de
  referencia está corrido (compás de 2/4 sin escribir); solo 2 claramente errores nuestros. Nueva clase 'ref. corrida'.
  Con referencias válidas y mismo nivel métrico: **conteo interior correcto 80.7 % (497 canciones)**.
- Probado y descartado (no mejora en la mitad de ajuste): reforzar el "uno" con crash/bombo/redoblante de ADTOF (Beat This ya
  lo usa); recortar golpes sueltos en los extremos (los falsos golpes del inicio no están aislados).
- Bordes (18 %): la batería detectada empieza antes (golpe falso, 45 de 107) o termina antes (29). No afecta el conteo de la
  partitura (los compases sin batería se escriben igual como silencio), solo esta métrica.
- **1024 canciones evaluadas** (de 1412; faltan ~370): exacto 47.9 %, conteo interior correcto 68.5 %, y **80.7 % con
  referencias válidas y mismo nivel métrico (869 canciones)** — igual que con 592: el número es estable.
  4/4: compás de la duración correcta 88 %; 6/8: 67 % (+30 % leído como 12/8). Golpes F: BD .89 SD .80 HH .58 TT .32 CY .29.
- Confianza v2 reentrenada con 104 898 compases de 1042 canciones.

## Inventario completo de Slakh (5-6 dic 2026)
- **1412 canciones procesadas** (todas las de Slakh con batería), 0 errores; 1391 evaluables.
- Conteo: exacto 47.9 %, interior correcto 68.2 %, **80.3 % con referencias válidas y mismo nivel métrico (1182)**.
  Errores: interior ±1-2 12.1 %, interior grave 4.7 %, nivel métrico 7.8 %, refs dudosas 3.9 %, refs corridas 3.3 %,
  bordes 20.3 % (no afectan la partitura).
- Compás de la duración correcta: 4/4 87 %, 6/8-12/8 66 % (+31 % al doble), con cambios de compás exacto 28 % (frente abierto).
- Golpes F: BD .89, SD .79, HH .58, TT .31, CY .29 (sintéticos; calibrar con batería real).
- Confianza v2 final: 142 073 compases de 1411 canciones; validación en 471 canciones separadas → AUC 0.854,
  error medio por canción 9.1 puntos. Modelo en `conf2_model.json`.
- Siguiente: canciones reales corregidas por Juan para hi-hat abierto, ride/crash, toms y recalibrar la confianza.

## Banco REAL: motor v2 sin correcciones contra las partituras finales de Juan (6 dic 2026)
Referencias utilizables: R U Mine (81), Prófugos (178), crushcrushcrush (107). Afuera y Mi Generación quedaron fuera: su
partitura final y la rejilla guardada no tienen el mismo número de compases (289 vs 149; 153 vs 163) y no se pueden alinear
sin inventar. Ojo: crushcrushcrush se corrigió sobre la salida del motor v2 → su medición sale optimista.
- **Conteo: exacto en las 3** (81/81, 178/178, 107/107); "unos" F 0.97 / 0.99 / 1.00.
- Golpes (F por posición de semicorchea): BD .87/.85/.97, SD .79/.89/.98, toms .40/.35/.67, platillos .30/.17/.91.
- Errores sistemáticos encontrados:
  1. **Hi-hat abierto clasificado como platillo** (R U Mine: 150 golpes). Una serie regular de "platillos" puede ser hi-hat
     abierto (R U Mine) o crash cabalgado (coros de crushcrushcrush): ni la regularidad ni el centroide ni la caída los separan
     entre canciones (en R U Mine el HO cae más que el crash; en crush el crash cae más que ese HO). `cymbal_runs_to_hihat`
     queda disponible pero apagada; la partitura debe marcar esas series para que el músico confirme.
  2. **Semicorcheas suaves del hi-hat perdidas** (Prófugos, "e" y "a"): umbral HH 0.22 → 0.16 (mejora R U Mine .51→.56,
     Prófugos .93→.95, Slakh .55→.57; crush .93→.92).
  3. Bombos sobrantes en semicorcheas débiles (Prófugos, R U Mine): pendiente.
- **Confianza v2 en canciones reales**: R U Mine predice 4 % y acierta 4 %; Prófugos predice 13 % / real 27 %; crush 11 % /
  real 48 %. Es conservadora en batería real (mejor que prometer de más); falta más canciones reales para recalibrar.

## Rosanna (Toto) — primera pasada, motor v2 (6 dic 2026)
- **Shuffle a medio tiempo**: los golpes caen en 6 posiciones por pulso a ♩≈83 → tresillos de corchea a ♩≈166.
  Beat This marcó compases de 4 pulsos a 83 con compases "de 2 pulsos" intercalados: eran frases de número impar de compases
  en 4/4 a 166. Con compases de 2 pulsos (medio tiempo) la rejilla queda pareja: 227 compases, y el redoblante confirma la
  fase (en el 3 en estrofas, en 2 y 4 en coros). Lección: si aparecen muchos compases "cortos" de exactamente medio compás,
  probar el nivel métrico siguiente antes de aceptar cambios de compás.
- **Escritura ternaria (`builder_t.py`)**: 12/8 = BarSpec(sub=24, group=6) con golpes en casillas pares; la anacrusa de
  medio compás en 6/8 (`Score.m(..., pre='<scoreDef meter.count=.../>')` para cambios de compás).
- **Notas fantasma**: medir la activación DEL REDOBLANTE (no la del instante) contra el percentil 75 del redoblante;
  fantasma < 0.72×. En Rosanna: tiempo fuerte 0.88, posiciones del medio del tresillo 0.44-0.60.
- **Hi-hat semiabierto**: el detector de apertura marcaba 'abierto' en casi todo el shuffle → `unify_hihat`: si ≥ 40 % de
  la sección suena abierto, se escribe HH con texto "HH semiabierto" (misma lección de Prófugos).
- Variaciones de bombo se escriben pero no se rotulan "fill"; "fill" solo con ≥ 2 golpes de mano extra.
