"""Experimentul 02 — rulează toate cererile pe ZONOS3-Mini (zonos3.cpp, CPU) și măsoară timpii și memoria.
Folosire: python run.py <dir_build> <dir_gguf> <jobs.json> <dir_refs> <dir_out>"""
import base64, io, json, os, subprocess, sys, time, urllib.request, urllib.error, wave
import numpy as np, soundfile as sf

BUILD, GGUF, JOBS, REFS, OUT = sys.argv[1:6]
PORT = 1919
os.makedirs(OUT, exist_ok=True)
jobs = json.load(open(JOBS))['jobs']
log = {'engine': 'zonos3-mini', 'cpu': open('/proc/cpuinfo').read().count('processor\t'), 'jobs': [], 'sessions': []}

def http(method, path, body=None, timeout=900):
    data = json.dumps(body, ensure_ascii=False).encode() if body is not None else None
    req = urllib.request.Request(f'http://127.0.0.1:{PORT}{path}', data=data, method=method, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read(), dict(r.headers)

def vm(pid, key):
    for l in open(f'/proc/{pid}/status'):
        if l.startswith(key): return int(l.split()[1]) // 1024
    return None

# 1) amprenta vocală a fiecărui personaj, din clipul de referință cu timbrul SunEt
emb = {}
for f in sorted(os.listdir(REFS)):
    n = f.rsplit('.', 1)[0]; dst = f'{OUT}/{n}.embedding.npy'; t = time.time()
    subprocess.run([f'{BUILD}/spk-encoder-cli', f'{GGUF}/spk-encoder.gguf', '--audio', f'{REFS}/{f}', dst, '--cpu'], check=True)
    emb[n] = base64.b64encode(open(dst, 'rb').read()).decode(); print('amprentă', n, round(time.time() - t, 1), 's', flush=True)

def serve():
    t = time.time()
    p = subprocess.Popen([f'{BUILD}/zonos3-server', f'{GGUF}/backbone-ptq.gguf', '--port', str(PORT), '--cpu'] + (['--laci-heads', os.environ['LACI']] if os.environ.get('LACI') else []),
                         stdout=open(f'{OUT}/server.log', 'a'), stderr=subprocess.STDOUT)
    for _ in range(600):
        try: http('GET', '/v2/capabilities'); break
        except Exception: time.sleep(1)
    return p, round(time.time() - t, 1)

for session in (1, 2):
    p, load = serve(); s = {'session': session, 'load_s': load, 'rss_after_load_mb': vm(p.pid, 'VmRSS')}
    if session == 1:
        open(f'{OUT}/capabilities.json', 'wb').write(http('GET', '/v2/capabilities')[0])
        ctl = json.loads(http('GET', '/v2/controls')[0]); json.dump(ctl, open(f'{OUT}/controls.json', 'w'), indent=1)
    for j in [j for j in jobs if j['session'] == session]:
        req = dict(j['request']); req['speaker_embedding_base64'] = emb[j['character']]
        dst = f"{OUT}/{j['lot']}/{j['id']}.wav"; os.makedirs(os.path.dirname(dst), exist_ok=True)
        t = time.time(); rec = {'lot': j['lot'], 'id': j['id'], 'session': session}
        try:
            parts = j.get('chunks') or [{'request': j['request'], 'gapMs': 0}]; out = []; hd = {}
            for c in parts:
                r = dict(c['request']); r['speaker_embedding_base64'] = emb[j['character']]
                wav, hd = http('POST', '/v2/generate', r); y, sr = sf.read(io.BytesIO(wav), dtype='float32')
                if len(parts) > 1:  # liniștea exactă cerută: tăiem liniștea proprie a bucății și inserăm pauza cerută
                    e = np.abs(y) > 10 ** (-45 / 20) * max(1e-4, np.abs(y).max()); idx = np.where(e)[0]
                    if len(idx): y = y[max(0, idx[0] - int(.02 * sr)): idx[-1] + int(.04 * sr)]
                out += [y, np.zeros(int(c.get('gapMs', 0) * sr / 1000), np.float32)]
            y = np.concatenate(out); sf.write(dst, y, sr, subtype='PCM_16'); dur = len(y) / sr
            rec.update(ok=True, gen_s=round(time.time() - t, 2), audio_s=round(dur, 2), rtf=round((time.time() - t) / dur, 2), seed=hd.get('X-Seed'),
                       span_follow=hd.get('X-Control-Span-Follow'), chunks=len(parts))
        except urllib.error.HTTPError as e:
            rec.update(ok=False, error=f'{e.code} {e.read().decode()[:400]}')
        except Exception as e:
            rec.update(ok=False, error=repr(e)[:400])
        print(rec, flush=True); log['jobs'].append(rec)
    s['peak_rss_mb'] = vm(p.pid, 'VmHWM'); log['sessions'].append(s); p.terminate(); p.wait(30)
json.dump(log, open(f'{OUT}/timpi.json', 'w'), indent=1, ensure_ascii=False)
print('gata', sum(j['ok'] for j in log['jobs']), '/', len(log['jobs']))
