"""Line-level reader: loads the Kraken model once and transcribes line images."""
import re
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / 'models' / 'solitreo.safetensors'
DEFAULT_CORPUS = ROOT / 'data' / 'language_corpus.txt'

# "n'" before a name is the usual abbreviation of "Ben" (son of).
BEN_ABBREVIATION = re.compile(r"(?<!\w)[nN]['’׳ʼ](?=\s+[^\W\d_]|\s*\Z)")


def expand_abbreviations(text):
    return BEN_ABBREVIATION.sub('Ben', text)


def load_line(path):
    with Image.open(path) as opened:
        rgba = opened.convert('RGBA')
    return Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba).convert('L')


class SolitreoReader:
    def __init__(self, model=DEFAULT_MODEL, corpus=DEFAULT_CORPUS, language_model=True, device=None):
        import torch
        from kraken.configs import RecognitionInferenceConfig
        from kraken.tasks import RecognitionTaskModel

        from .decoder import decode_ctc

        model = Path(model)
        if not model.is_file():
            raise FileNotFoundError(model)
        gpu = torch.cuda.is_available() if device is None else device == 'cuda'
        self.model = RecognitionTaskModel.load_model(model)
        decoder = decode_ctc
        if language_model:
            from .language_model import build_decoder
            decoder = build_decoder(Path(corpus), self.model.net.codec)
        config = RecognitionInferenceConfig(decoder=decoder, bidi_reordering=False, batch_size=4,
                                            accelerator='cuda' if gpu else 'cpu',
                                            device=[0] if gpu else 1, num_line_workers=0)
        self.model.net.prepare_for_inference(config)

    def read(self, image, expand=True):
        """Transcribe one pre-cropped line image (path or PIL image)."""
        import torch
        from kraken.containers import BBoxLine, Segmentation

        name = str(image) if isinstance(image, (str, Path)) else 'line'
        image = load_line(image) if isinstance(image, (str, Path)) else image.convert('L')
        line = BBoxLine(id='1', bbox=(0, 0, image.width, image.height))
        segmentation = Segmentation(type='bbox', imagename=name, text_direction='horizontal-lr',
                                    script_detection=False, lines=[line])
        with torch.inference_mode():
            # Kraken labels are stored reversed (right-to-left script).
            text = next(iter(self.model.net.predict(image, segmentation))).prediction[::-1].strip()
        return expand_abbreviations(text) if expand else text
