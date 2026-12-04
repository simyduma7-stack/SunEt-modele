"""Compară Whisper Tiny (vechiul model din SunEt) cu whisper-ro, în Chrome, cu transformers.js 2.17 (WebAssembly)."""
import glob, json, os, re, subprocess, sys, time
import numpy as np
from playwright.sync_api import sync_playwright
from faster_whisper import WhisperModel
SITE, REF = sys.argv[1], sys.argv[2]
os.makedirs(f'{SITE}/audio', exist_ok=True)
files = sorted(glob.glob(f'{REF}/*_ground_truth.wav'))
for f in files: subprocess.run(['cp', f, f'{SITE}/audio/'], check=True)
srv = subprocess.Popen([sys.executable, '-m', 'http.server', '8790', '-d', SITE], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); time.sleep(1)
res = {}
with sync_playwright() as p:
    b = p.chromium.launch(); pg = b.new_page(); errs = []
    pg.on('pageerror', lambda e: errs.append(str(e)))
    pg.goto('http://localhost:8790/page.html'); pg.wait_for_function('window.ready', timeout=60000)
    for model in ('whisper-tiny', 'whisper-ro'):
        res[model] = {}
        for f in files:
            n = os.path.basename(f)
            r = pg.evaluate('([m,u]) => transcribe(m,u)', [model, f'audio/{n}'])
            res[model][n] = r; print(model, n, r, flush=True)
    print('erori browser:', errs); b.close()
srv.terminate()
ref = WhisperModel('large-v3', device='cpu', compute_type='int8')
def norm(t): return re.sub(r'[^\wăâîșț ]', '', t.lower().replace('ş', 'ș').replace('ţ', 'ț')).split()
def wer(r, h):
    r, h = norm(r), norm(h); d = np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        prev, d[0] = d.copy(), i
        for j in range(1, len(h) + 1): d[j] = min(prev[j] + 1, d[j-1] + 1, prev[j-1] + (r[i-1] != h[j-1]))
    return d[len(h)] / max(1, len(r))
rows, tot = [], {m: [] for m in res}
for f in files:
    n = os.path.basename(f); truth = ' '.join(s.text for s in ref.transcribe(f, language='ro', beam_size=5)[0]).strip()
    row = [n.split('_ground')[0], truth]
    for m in ('whisper-tiny', 'whisper-ro'):
        w = wer(truth, res[m][n]['text']); tot[m].append(w); row.append(f"{res[m][n]['text']} ({w:.0%})")
    rows.append('| ' + ' | '.join(row) + ' |')
ms = {m: np.mean([x['ms'] for x in res[m].values()]) for m in res}
rep = [f"# Transcriere în română: Whisper Tiny vs whisper-ro", '',
       f"WER mediu (referință Whisper large-v3): **Tiny {np.mean(tot['whisper-tiny']):.0%}** · **whisper-ro {np.mean(tot['whisper-ro']):.0%}**",
       f"Timp mediu pe frază în Chrome/WebAssembly pe serverul de test: Tiny {ms['whisper-tiny']:.0f} ms · whisper-ro {ms['whisper-ro']:.0f} ms", '',
       '| Frază | Referință | Tiny | whisper-ro |', '|---|---|---|---|'] + rows
open('report.md', 'w').write('\n'.join(rep)); print('\n'.join(rep))
