# SunEt · modele

Modele descărcate de aplicația SunEt la prima folosire.

## whisper-ro (transcriere în română)

- Sursă: [readerbench/whisper-ro](https://huggingface.co/readerbench/whisper-ro), un Whisper Small antrenat pe română (setul Echo).
- Licență: **Apache-2.0** (a modelului original). Whisper © OpenAI, MIT.
- Ce s-a schimbat: doar conversia în ONNX și cuantizarea int8, pentru transformers.js 2.17 (WebAssembly). Ponderile nu au fost reantrenate.
- Fișierele din release au `/` înlocuit cu `_` (ex. `onnx_encoder_model_quantized.onnx`); aplicația le pune înapoi în structura `whisper-ro/onnx/…`.
- Raportul testului de transcriere e în release (`raport_test.md`).
