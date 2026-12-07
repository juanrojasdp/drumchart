#!/bin/bash
# descarga + separación secuencial de la lista; salta lo ya hecho; registra en fetch.log
cd /home/claude/bench
B=https://huggingface.co/datasets/DreamyWanderer/Slakh2100-FLAC-Redux-Reduced/resolve/main/data
python3 -c "import json;[print(k) for k in json.load(open('subset.json'))]" | while read k; do
  tr=$(basename $k); d=slakh/$tr
  [ -f sep/f7e0c4bc/mix_$tr/drums.wav ] && continue
  mkdir -p $d
  [ -s $d/mix.flac ] || curl -sL -m 300 -o $d/mix.flac $B/$k/mix.flac
  [ -s $d/all_src.mid ] || curl -sL -m 60 -o $d/all_src.mid $B/$k/all_src.mid
  ln -sf ../$d/mix.flac /tmp/mix_$tr.flac 2>/dev/null; cp -f $d/mix.flac /tmp/mix_$tr.flac
  t0=$(date +%s); python3 -m demucs --repo /home/claude/models -n f7e0c4bc -o sep /tmp/mix_$tr.flac >/dev/null 2>&1
  rm -f /tmp/mix_$tr.flac
  echo "$(date +%H:%M) $tr $(( $(date +%s)-t0 ))s" >> fetch.log
done
echo DONE >> fetch.log
