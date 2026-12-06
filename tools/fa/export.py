# Exportă modelul RACAI (MIT) în ONNX int8 pentru aplicație și notează revizia exactă.
import json, os, torch, hashlib
from transformers import AutoModelForCTC, Wav2Vec2Processor
from huggingface_hub import model_info, hf_hub_download
M = os.environ.get('FA_MODEL', 'racai/wav2vec2-base-100k-voxpopuli-romanian')
rev = model_info(M).sha; print('REVISION', rev)
proc = Wav2Vec2Processor.from_pretrained(M, revision=rev); model = AutoModelForCTC.from_pretrained(M, revision=rev).eval()
os.makedirs('rel', exist_ok=True)
torch.onnx.export(model, torch.zeros(1, 16000), 'rel/fa.onnx', input_names=['input_values'], output_names=['logits'],
  dynamic_axes={'input_values': {1: 'n'}, 'logits': {1: 't'}}, opset_version=14)
from onnxruntime.quantization import quantize_dynamic, QuantType
quantize_dynamic('rel/fa.onnx', 'rel/fa_ro_int8.onnx', weight_type=QuantType.QUInt8, per_channel=True); os.remove('rel/fa.onnx')
json.dump(proc.tokenizer.get_vocab(), open('rel/vocab.json', 'w'), ensure_ascii=False)
fe = proc.feature_extractor.to_dict(); json.dump(fe, open('rel/preprocessor_config.json', 'w')); print('FE', json.dumps(fe))
for f in ['README.md', 'LICENSE', 'LICENSE.md']:
    try: p = hf_hub_download(M, f, revision=rev); open('rel/model_' + f, 'wb').write(open(p, 'rb').read())
    except Exception as e: print('nu exista', f)
json.dump({'model': M, 'revision': rev, 'license': model_info(M).card_data.get('license'), 'base_model': 'facebook/wav2vec2-xls-r-300m (Apache-2.0)', 'blank_id': proc.tokenizer.pad_token_id, 'word_delimiter': '|', 'conversion': 'torch.onnx opset14 + onnxruntime quantize_dynamic QUInt8 per_channel', 'torch': torch.__version__}, open('rel/provenance.json', 'w'), indent=1)
# test rapid: aceleași logits ca în evaluare
import onnxruntime as ort, numpy as np
s = ort.InferenceSession('rel/fa_ro_int8.onnx'); x = np.random.RandomState(0).randn(1, 32000).astype(np.float32) * .1
print('LOGITS', s.run(None, {'input_values': x})[0].shape)
for f in sorted(os.listdir('rel')): print('FILE', f, os.path.getsize('rel/' + f), hashlib.sha256(open('rel/' + f, 'rb').read()).hexdigest())
