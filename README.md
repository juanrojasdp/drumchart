# drumchart

Transcripción de batería a partitura desde audio. A partir de una grabación (mezcla completa), genera una partitura de
batería en notación estándar (MEI → Verovio → PDF vertical para iPad) que un baterista que nunca escuchó la canción pueda
leer a primera vista, con un porcentaje de confianza por compás y global.

Estado: toolkit de investigación (Python), en desarrollo. Ver `APRENDIZAJES.md` para el historial completo de decisiones,
correcciones de un baterista profesional y resultados del banco de pruebas.

## Cómo funciona (motor v2)
1. **Pulsos y "unos"**: [Beat This!](https://github.com/CPJKU/beat_this) (ONNX) + programación dinámica por duración del
   compás (`beatthis.py`, `bench/auto.py`). Maneja 3/4, 6/8 y compases de 2/4 intercalados.
2. **Golpes**: [ADTOF](https://github.com/MZehren/ADTOF) Frame_RNN (ONNX) sobre la mezcla: bombo, redoblante, toms,
   hi-hat, platillos (`adtof.py`, `engine.py`), más reglas finas (tono de toms, hi-hat abierto, resonancia del bombo).
3. **Estructura y escritura**: secciones, grooves por mayoría, fills, repeticiones, verificación del conteo de compases
   (`builder.py`, `notation.py`, `score.py`, `verify.py`).
4. **Confianza**: regresión logística por compás entrenada en el banco de pruebas (`conf2.py`, `conf2_model.json`).

## Banco de pruebas (`bench/`)
1412 canciones de Slakh2100 (mezcla + MIDI alineado) y MDB Drums. Métricas: conteo de compases, métrica, pulsos,
golpes por clase y figuras por compás. Resultado actual: conteo interior correcto en 80.3 % de las canciones con referencia
válida; bombo F=0.89, redoblante 0.79.

## Modelos (no incluidos en el repositorio)
- ADTOF ONNX: `thebluescreen/adtof-drums-onnx` (Hugging Face) — licencia **CC BY-NC-SA 4.0** (uso no comercial).
- Beat This! ONNX: `thebluescreen/beat-this-onnx` (Hugging Face) — MIT.
- Demucs htdemucs_ft (solo motor v1).
Se descargan a `/home/claude/models/` (rutas configurables en `adtof.py` y `beatthis.py`).

## Dependencias
`numpy scipy librosa onnxruntime pretty_midi mir_eval verovio scikit-learn` + `rsvg-convert` y `qpdf` para el PDF.

## Licencia
El código de este repositorio está bajo licencia [MIT](LICENSE). Los modelos que usa se distribuyen aparte con sus propias
licencias (ADTOF: CC BY-NC-SA 4.0, solo uso no comercial; Beat This!: MIT).
