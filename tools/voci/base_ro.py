# Voci de bază românești pentru test, ca în aplicație: Supertonic F1 (femei) și Piper Mihai (bărbați).
import sys, numpy as np, soundfile as sf
from supertonic import TTS
T = sys.argv[1]
tts = TTS(auto_download=True); st = tts.get_voice_style(voice_name='F1')
wav, _ = tts.synthesize(T, voice_style=st, lang='ro'); sf.write('base_f.wav', np.asarray(wav).reshape(-1), tts.sample_rate)
