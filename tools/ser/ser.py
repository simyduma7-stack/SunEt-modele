"""Recunoaștere automată a emoției din voce (emotion2vec+ base, model folosit doar pentru evaluare, nu intră în aplicație).
Pentru fiecare .wav din ser-in/<lot>/ scrie probabilitățile celor 9 clase în ser-out/<lot>.json."""
import json, os, sys, glob
from funasr import AutoModel
m = AutoModel(model="emotion2vec/emotion2vec_plus_base", hub="hf", disable_update=True)
for lot in sorted(os.listdir('ser-in')):
    out = f'ser-out/{lot}.json'
    if os.path.exists(out): continue
    res = {}
    for f in sorted(glob.glob(f'ser-in/{lot}/*.wav')):
        r = m.generate(f, granularity="utterance", extract_embedding=False)[0]
        res[os.path.basename(f)[:-4]] = {l.split('/')[-1]: round(float(s), 4) for l, s in zip(r['labels'], r['scores'])}
    os.makedirs('ser-out', exist_ok=True); json.dump(res, open(out, 'w'), ensure_ascii=False, indent=1); print(lot, len(res))
