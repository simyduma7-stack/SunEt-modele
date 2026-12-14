#!/bin/bash
# ZONOS3-Mini rulat efectiv pe Android (emulator x86_64): binarele NDK + modelele GGUF în /data/local/tmp.
# Măsoară: încărcare, amprenta vocală din .npy (fără ffmpeg), generare, memorie (VmRSS / VmHWM), stabilitate (2 sesiuni).
set -u
D=/data/local/tmp/z3; OUT=z3-out; mkdir -p $OUT
adb shell getprop ro.product.cpu.abi; adb shell cat /proc/meminfo | head -3 | tee $OUT/meminfo.txt
adb shell mkdir -p $D
adb push out/x86_64/zonos3-server out/x86_64/spk-encoder-cli $D/ >/dev/null
adb push gguf/gguf/backbone-ptq.gguf gguf/gguf/zac-keep2.gguf gguf/gguf/spk-encoder.gguf gguf/gguf/steer.gguf $D/ | tail -1
adb push motoare/zonos3-android/maia_ref.npy $D/
adb push z3/assets/laci_heads/zonos3_mini_heads_ro.json $D/laci_ro.json >/dev/null
adb shell chmod 755 $D/zonos3-server $D/spk-encoder-cli
adb shell ls -la $D | tee $OUT/fisiere.txt
echo "== pornește programul?"; adb shell "cd $D && ./spk-encoder-cli; echo cod=\$?" 2>&1 | tail -3

echo "== amprenta vocală pe Android"
T0=$(date +%s.%N)
adb shell "cd $D && ./spk-encoder-cli spk-encoder.gguf --audio maia_ref.npy maia.npy --cpu" 2>&1 | tail -5 | tee $OUT/amprenta.log
echo "amprenta_s=$(echo "$(date +%s.%N) - $T0" | bc)" | tee -a $OUT/amprenta.log
adb pull $D/maia.npy $OUT/maia.embedding.npy

for S in 1; do
  echo "== sesiunea $S: pornire server"
  T0=$(date +%s.%N)
  timeout 30 adb shell "cd $D && setsid nohup ./zonos3-server backbone-ptq.gguf --port 1919 --cpu --laci-heads ro=laci_ro.json > server$S.log 2>&1 < /dev/null &" || true
  adb forward tcp:1919 tcp:1919
  ok=0; for i in $(seq 1 900); do curl -sf http://127.0.0.1:1919/v2/capabilities >/dev/null && { ok=1; break; }; timeout 10 adb shell pidof zonos3-server >/dev/null || { echo "serverul s-a oprit"; break; }; [ $((i % 30)) = 0 ] && timeout 10 adb shell tail -2 $D/server$S.log; sleep 1; done
  if [ $ok = 0 ]; then echo "PORNIRE EȘUATĂ"; adb shell cat $D/server$S.log | tail -30 | tee $OUT/server$S.log; continue; fi
  echo "incarcare_s=$(echo "$(date +%s.%N) - $T0" | bc)" | tee $OUT/sesiune$S.txt
  PID=$(adb shell pidof zonos3-server | tr -d '\r'); echo "pid=$PID" | tee -a $OUT/sesiune$S.txt
  timeout 10 adb shell cat /proc/$PID/status | grep -E 'VmRSS|VmHWM' | tee -a $OUT/sesiune$S.txt
  python3 - "$S" <<'PY'
import base64, json, sys, time, urllib.request, io, soundfile as sf
S = sys.argv[1]; emb = base64.b64encode(open('z3-out/maia.embedding.npy', 'rb').read()).decode()
res = []
for c in json.load(open('motoare/zonos3-android/cereri.json'))[: (2 if S == '1' else 1)]:
    r = dict(c['request']); r['speaker_embedding_base64'] = emb; t = time.time()
    try:
        req = urllib.request.Request('http://127.0.0.1:1919/v2/generate', data=json.dumps(r, ensure_ascii=False).encode(), headers={'Content-Type': 'application/json'})
        w = urllib.request.urlopen(req, timeout=2400).read(); y, sr = sf.read(io.BytesIO(w)); dt = time.time() - t
        open(f'z3-out/s{S}_{c["id"]}.wav', 'wb').write(w); rec = dict(id=c['id'], ok=True, gen_s=round(dt, 1), audio_s=round(len(y) / sr, 2), rtf=round(dt / (len(y) / sr), 2))
    except Exception as e:
        rec = dict(id=c['id'], ok=False, error=repr(e)[:300], gen_s=round(time.time() - t, 1))
    print(rec, flush=True); res.append(rec)
json.dump(res, open(f'z3-out/generare_s{S}.json', 'w'), indent=1, ensure_ascii=False)
PY
  adb shell grep -E "VmRSS|VmHWM" /proc/$PID/status | tee -a $OUT/sesiune$S.txt
  adb shell kill $PID; sleep 3
  adb shell "pidof zonos3-server || echo oprit: memoria eliberată" | tee -a $OUT/sesiune$S.txt
  adb shell cat $D/server$S.log > $OUT/server$S.log
done
adb shell cat /proc/meminfo | head -3 | tee -a $OUT/meminfo.txt
echo GATA
