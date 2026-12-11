"""Timbre noi pentru SunEt din voci engleze libere (LibriTTS-R, CC BY 4.0, cititori voluntari LibriVox).
Pentru fiecare vorbitor: embedding OpenVoice din ~20 s de citit. Fiecare timbru e încercat pe vorbire românească
(o voce de bază românească de același gen, convertită cu OpenVoice) și notat: inteligibilitate (WER cu Whisper),
ton (F0) și asemănarea cu ținta. Se aleg ~20 de voci clare și diferite între ele; rezultă JSON + mostre MP3."""
import glob, json, os, re, sys, subprocess, csv, random
import numpy as np, soundfile as sf, librosa, onnxruntime as ort, parselmouth
from faster_whisper import WhisperModel
LIB = sys.argv[1]; BASEF, BASEM = sys.argv[2], sys.argv[3]; TEXT = sys.argv[4]
OUT = 'out'; os.makedirs(OUT + '/mostre', exist_ok=True)
enc = ort.InferenceSession('ov/tone_encoder.onnx'); conv = ort.InferenceSession('ov/tone_converter.onnx')
WIN = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(1024) / 1024)
def spec(y):
    y = np.pad(y.astype(np.float64), (384, 384), mode='reflect'); T = 1 + (len(y) - 1024) // 256
    F = np.fft.rfft(np.stack([y[t*256:t*256+1024] * WIN for t in range(T)]), axis=1)
    return np.sqrt(F.real**2 + F.imag**2 + 1e-6).astype(np.float32)
def norm(y): return (y * .85 / max(1e-6, np.abs(y).max())).astype(np.float32)
def load(p): y, _ = librosa.load(p, sr=22050); return norm(y)
def se(y): return enc.run(None, {'spec_t': spec(y)[None]})[0].reshape(1, 256, 1)
def convert(y, s, t):
    S = spec(y).T[None]
    return conv.run(None, {'spec': S, 'lengths': np.array([S.shape[2]], np.int64), 'source': s, 'target': t.astype(np.float32), 'tau': np.array([.22], np.float32)})[0].reshape(-1)
def f0of(y):
    v = parselmouth.Sound(y.astype(np.float64), 22050).to_pitch(pitch_floor=60, pitch_ceiling=500).selected_array['frequency']; v = v[v > 0]
    return float(np.median(v)) if len(v) else 0.0
def cos(a, b): a, b = a.reshape(-1), b.reshape(-1); return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
asr = WhisperModel('small', device='cpu', compute_type='int8')
def words(t): return re.sub(r'[^\wăâîșț ]', '', t.lower().replace('ş', 'ș').replace('ţ', 'ț')).split()
def wer(r, h):
    r, h = words(r), words(h); d = np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        prev, d[0] = d.copy(), i
        for j in range(1, len(h) + 1): d[j] = min(prev[j] + 1, d[j-1] + 1, prev[j-1] + (r[i-1] != h[j-1]))
    return d[len(h)] / max(1, len(r))
def transcribe(y):
    sf.write('/tmp/a.wav', y, 22050); return ' '.join(s.text for s in asr.transcribe('/tmp/a.wav', language='ro', beam_size=3)[0])
# vorbitori: ~20 s de citit curat fiecare
spk = {}
GEN = {}
if os.environ.get('FLEURS'):  # FLEURS: fără id de vorbitor; fiecare înregistrare (≥8 s) e un candidat, genul vine din tsv
    for tsv in glob.glob(LIB + '/*.tsv'):
        for line in open(tsv, encoding='utf-8'):
            c = line.rstrip('\n').split('\t')
            wav = next((x for x in c if x.endswith('.wav')), None); gen = next((x.upper() for x in c if x.upper() in ('MALE', 'FEMALE')), None)
            if wav and gen: GEN[wav[:-4]] = 'F' if gen == 'FEMALE' else 'M'
    files = sorted(glob.glob(LIB + '/**/*.wav', recursive=True)); random.Random(3).shuffle(files)
    per = {'F': 0, 'M': 0}
    for p in files:  # cel mult 45 de candidați pe gen, înregistrări de cel puțin 8 s
        # genul din tsv FLEURS ro_ro e „MALE” la toate rândurile (etichetă greșită): genul se ia din tonul vocii
        sid = os.path.basename(p)[:-4]
        if sf.info(p).duration < 8: continue
        f = f0of(load(p)[:22050 * 8]); g = 'F' if f > 165 else 'M' if f > 0 else None; GEN[sid] = g
        if g not in per or per[g] >= 45: continue
        per[g] += 1; spk[sid] = [p]
    import collections; print('candidați', per, 'gen în tsv:', collections.Counter(GEN.values()), flush=True)
    if not per['F']: print('exemplu rând tsv:', open(glob.glob(LIB + '/*.tsv')[0], encoding='utf-8').readline()[:600], flush=True)
else:
  for p in sorted(glob.glob(LIB + '/**/*.wav', recursive=True)):
    sid = os.path.basename(p).split('_')[0]; spk.setdefault(sid, []).append(p)
print('vorbitori', len(spk), flush=True)
bf, bm = load(BASEF), load(BASEM); sf_, sm_ = se(bf), se(bm)
werF0, werM0 = wer(TEXT, transcribe(bf)), wer(TEXT, transcribe(bm)); print('WER voci de bază', werF0, werM0, flush=True)
rows = []
for sid, files in spk.items():
    random.Random(hash(sid) % 1000).shuffle(files); parts, tot = [], 0
    for p in files:
        y = load(p); parts.append(y); tot += len(y)
        if tot > 22050 * 20: break
    if tot < 22050 * 8: continue
    y = np.concatenate(parts); t = se(y); f0 = f0of(y); g = 'F' if f0 > 165 else 'M'
    base, src = (bf, sf_) if g == 'F' else (bm, sm_)
    z = norm(convert(base, src, t)); w = wer(TEXT, transcribe(z)); zf = f0of(z); c = cos(se(z), t)
    rows.append(dict(id=sid, g=g, f0=round(f0), f0_ro=round(zf), wer=round(w, 3), sim=round(c, 3), emb=t.reshape(-1)))
    sf.write(f'{OUT}/{sid}.wav', z, 22050)
    print('VOICE', sid, g, round(f0), round(zf), round(w, 3), round(c, 3), flush=True)
# alegere: inteligibile, apoi cât mai diferite între ele (max-min pe distanța timbrului), câte 10 pe gen
pick = []
for g in 'FM':
    ok = sorted([r for r in rows if r['g'] == g and r['wer'] <= max(0.2, (werF0 if g == 'F' else werM0) + 0.1)], key=lambda r: (r['wer'], -r['sim']))
    sel = ok[:1]
    while len(sel) < 10 and len(sel) < len(ok):
        best = max((r for r in ok if r not in sel), key=lambda r: min(1 - cos(r['emb'], s['emb']) for s in sel))
        sel.append(best)
    pick += sel
NAMES = {'F': ['Ilinca', 'Corina', 'Daria', 'Sorina', 'Teodora', 'Livia', 'Oana', 'Raluca', 'Simina', 'Irina'], 'M': ['Matei', 'Tudor', 'Sorin', 'Vlad', 'Horia', 'Petru', 'Liviu', 'Costin', 'Dorin', 'Emil']}
if os.environ.get('FLEURS'): NAMES = {'F': ['Ana', 'Elena', 'Cristina', 'Gabriela', 'Mihaela', 'Alina', 'Bianca', 'Diana', 'Adina', 'Roxana'], 'M': ['Alexandru', 'Cosmin', 'Florin', 'Gabriel', 'Ionel', 'Mircea', 'Ovidiu', 'Paul', 'Remus', 'Ștefan']}
out = {}
for g in 'FM':
    for k, r in enumerate(sorted([r for r in pick if r['g'] == g], key=lambda r: -r['f0'])):
        key = ('fl:' if os.environ.get('FLEURS') else 'en:') + NAMES[g][k].lower().replace('ș','s'); out[key] = dict(name=NAMES[g][k], g=g, f0=r['f0_ro'], src=(f"FLEURS ro_ro {r['id']}" if os.environ.get('FLEURS') else f"LibriTTS-R speaker {r['id']}"), wer=r['wer'], sim=r['sim'], emb=[round(float(x), 5) for x in r['emb']])
        subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', f"{OUT}/{r['id']}.wav", '-b:a', '128k', f"{OUT}/mostre/{NAMES[g][k]}_{g}_{r['f0_ro']}Hz.mp3"], check=True)
json.dump(out, open(f'{OUT}/voci.json', 'w'), ensure_ascii=False)
with open(f'{OUT}/raport.md', 'w') as fh:
    fh.write(f'# Timbre din LibriTTS-R (CC BY 4.0) pe vorbire românească\n\nVorbitori analizați: {len(rows)}. WER voci de bază fără conversie: femeie {werF0:.2f}, bărbat {werM0:.2f}.\n\n| Nume | Gen | F0 în română | WER | Asemănare | Sursă |\n|---|---|---|---|---|---|\n')
    for k, v in out.items(): fh.write(f"| {v['name']} | {v['g']} | {v['f0']} Hz | {v['wer']:.2f} | {v['sim']:.2f} | {v['src']} |\n")
print('ALES', json.dumps({k: [v['g'], v['f0'], v['wer'], v['sim']] for k, v in out.items()}), flush=True)
