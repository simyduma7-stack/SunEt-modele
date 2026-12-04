"""Cuantizare int8 dinamică (ca transformers.js 2.x) și IR compatibil cu ONNX Runtime Web 1.14."""
import sys, onnx
from onnxruntime.quantization import quantize_dynamic, QuantType
src, dst = sys.argv[1], sys.argv[2]
quantize_dynamic(src, dst, per_channel=True, reduce_range=True, weight_type=QuantType.QUInt8, extra_options={'EnableSubgraph': True})
m = onnx.load(dst); m.ir_version = min(m.ir_version, 8); onnx.save(m, dst)
print(dst, 'ir', m.ir_version, 'opset', [(o.domain, o.version) for o in m.opset_import])
