"""Fetch the pinned studio voice conversion graphs before building SunEt."""
from hashlib import sha256
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

root = Path('ov')
base = 'https://huggingface.co/Miyauel/openvoice-v2-onnx/resolve/c09fab220395c805cd5f4c785e2716a0d7243995/'
# Accept the downloaded originals and the compact copies produced by shrink_models.py.
checksums = {
    'tone_encoder.onnx': ('48792fdb95ee11599bdf4d3651373a049f2663ee53596027527ffcc6ba3e030f', '5e9a49be4d6caafa28fbed45ce3cfe1735cb352566ae462ae79ff0b68af2db35'),
    'tone_converter.onnx': ('8d03607f8657844f42fed754a2b1488313acf3a33af071ce2413c53f79bf5f6f', '2b61b6f1e80be7153b5df73b9d561225b9b97ae0472e54d82edee749dd0ddd5b'),
}
root.mkdir(parents=True,exist_ok=True)
for name, hashes in checksums.items():
    path = root/name
    if path.exists() and sha256(path.read_bytes()).hexdigest() in hashes:
        continue
    with NamedTemporaryFile(dir=root,delete=False) as temp:
        try:
            with urlopen(base+name,timeout=120) as stream:
                copyfileobj(stream,temp)
            temp.close()
            if sha256(Path(temp.name).read_bytes()).hexdigest() != hashes[0]:
                raise ValueError(f'Model vocal incomplet: {name}')
            Path(temp.name).replace(path)
        finally:
            Path(temp.name).unlink(missing_ok=True)
