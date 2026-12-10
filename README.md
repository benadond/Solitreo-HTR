# Solitreo-HTR

Handwritten text recognition for **Solitreo**, the cursive Hebrew script used to write Judeo-Spanish (Ladino) until the mid-20th century.

Solitreo is now read by very few people, and no existing OCR or HTR engine supports it. Thousands of pages of community records from Thessaloniki (rabbinical court registers, civil certificates, censuses) therefore stay out of reach of automatic search. This project provides a line-level recognizer that reads Solitreo directly into **transliterated Ladino** in Latin script.

> **En français** — Reconnaissance d'écriture manuscrite pour le solitreo, l'écriture cursive du judéo-espagnol. Presque plus personne ne la lit et aucun OCR ne la prend en charge. Le modèle lit une ligne de manuscrit et donne directement le texte ladino translittéré.

## Examples

All lines below are **held out**: they were never used for training. Output with the language model, compared with the hand-validated reading.

| Line | Model output | Validated reading |
|---|---|---|
| ![](examples/letter_1936_line10.png) | la dechizyon ke vienesh de tomar no siendo del todo satisfazyente mos vimos en | la dezizyon ke vienesh de tomar no syendo del todo satisfazyente mos vimos en |
| ![](examples/letter_1936_line22.png) | por la komision de los 5 | por la komisyon de los 5 |
| ![](examples/certificate_line08.png) | en sea de kualo el prezente sertifikar le es | en vista de kualo el prezente sertifikato le es |
| ![](examples/akto_1941_line01.png) | Rikula ija de Avraam alto i de | Rikula ija de Avraam Eliaou Levi i de |
| ![](examples/letter_1936_date.png) | Saloniko el 30 marso 36 | Saloniko el 20 Marso 1936 |
| ![](examples/letter_1936_line15.png) | rev dikasionos ke son los siguentos | reivindikasyones ke son las sigyentes |

Common phrasing is read well; proper names, rare words and figures are where most errors remain.

Try it:

```text
$ python read.py examples/*.png
akto_1941_line01.png    Rikula ija de Avraam alto i de
bet_din_line.png        Shelomo Yose dio
...
```

## How it works

| Stage | Details |
|---|---|
| Recognition | Convolutional + recurrent (LSTM) line model (Kraken), trained with CTC loss on GPU and fine-tuned over several rounds |
| Output | Direct transliteration: the network emits Latin characters, so no separate Hebrew-to-Ladino step |
| Decoding | Prefix beam search, guided by two character n-gram models (order 6 for search, order 8 for re-ranking) trained on Ladino text |
| Data | Small hand-validated corpus: lines from rabbinical court records (1919), Gran Rabinato certificates (1936–1941), a census and a Solitreo manuscript memoir (Sa'adi Besalel a-Levi), plus synthetic sentences built from local names, trades and streets |

Training choices that mattered in this low-resource setting:

- **Dataset audit**: found a validation split leaking from the training set and quarantined 65 mislabeled pairs; scores were re-measured on truly held-out documents.
- **Replay** of every earlier dataset at each fine-tuning round, to avoid catastrophic forgetting.
- **Language model refresh** with each batch of validated lines: on held-out documents it brought as much as re-training (80.9 % → 86.2 % character accuracy).

## Results

Character accuracy (CER complement) on held-out lines:

| Test set | Accuracy |
|---|---|
| New Gran Rabinato certificates (never seen), model only | 80.9 % |
| Same, with language model | **86.7 %** |
| Historical rabbinical court lines | 88.4 % |
| JCT archive lines | 85.8 % |
| Census lines | 83.8 % |
| Sa'adi Besalel a-Levi memoir (held-out folios) | 91.5 % |

Accuracy drops on faded or very irregular hands; proper names remain the hardest part.

## Installation

Linux or WSL2, Python 3.11.

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

A CUDA GPU is used automatically when available; CPU works too.

## Usage

Input images must be **single lines**, cropped and roughly horizontal (segmentation is not included).

```bash
python read.py line.png                 # with language model (recommended)
python read.py lines/*.png              # several lines, one per output row
python read.py line.png --no-lm         # plain CTC beam search
python read.py line.png --raw           # keep abbreviations (n' instead of Ben)
```

From Python:

```python
from solitreo import SolitreoReader

reader = SolitreoReader()
print(reader.read('line.png'))
```

## Repository layout

```text
read.py                     command-line entry point
solitreo/reader.py          model loading and line transcription
solitreo/decoder.py         CTC prefix beam search and character alignment
solitreo/language_model.py  character n-gram models and guided decoding
models/solitreo.safetensors recognition weights (Kraken)
data/language_corpus.txt    Ladino text for the language model (stored reversed, Kraken label order)
```

## Notes

- Output is a reading aid. Always check names, dates and numbers against the image.
- The source documents are historical archives; the training images themselves are not distributed here.

## License

Code under the MIT License (see `LICENSE`).
