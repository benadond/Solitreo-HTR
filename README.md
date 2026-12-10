# Solitreo-HTR

Handwritten text recognition for **Solitreo**, the cursive Hebrew script used to write Judeo-Spanish (Ladino) until the mid-20th century.

Solitreo is now read by very few people, and no existing OCR or HTR engine supports it. Thousands of pages of community records from Thessaloniki (rabbinical court registers, civil certificates, censuses) therefore stay out of reach of automatic search. This project provides a line-level recognizer that reads Solitreo directly into **transliterated Ladino** in Latin script.

> **En français** — Reconnaissance d'écriture manuscrite pour le solitreo, l'écriture cursive du judéo-espagnol. Presque plus personne ne la lit et aucun OCR ne la prend en charge. Le modèle lit une ligne de manuscrit et donne directement le texte ladino translittéré.

## Why it is hard

- **Almost no data.** There is no public Solitreo dataset. Every training line had to be transcribed and checked by hand, or aligned automatically and filtered.
- **Cursive, right-to-left script** with joined letters, many letters that look alike and frequent abbreviations (`n'` for *ben*, "son of").
- **No fixed spelling.** Ladino was written phonetically; the same word appears in several forms, and the target is a Latin transliteration, not the Hebrew letters.
- **Archive conditions.** Faded ink, watermarks, stamps, printed forms with handwritten fields, many different hands.
- **Proper names and figures** carry the genealogical value but are the least predictable part of a line.

## Pipeline

```mermaid
flowchart LR
    A[Line image<br/>96 px high] --> B[PP-OCRv6 small<br/>conv backbone + SVTR neck]
    B --> C[Per-frame probabilities<br/>69 classes + CTC blank]
    C --> D[Prefix beam search<br/>guided by 6-gram LM]
    D --> E[Re-ranking<br/>8-gram LM + length bonus]
    E --> F[Ladino text<br/>Latin script]
```

The network outputs Latin characters directly, so there is no intermediate Hebrew transcription. Right-to-left order is handled by storing labels reversed (Kraken convention) and flipping the decoded string.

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

## Model

| | |
|---|---|
| Framework | [Kraken](https://kraken.re) 7.1 (PyTorch) |
| Architecture | PP-OCRv6, *small* variant: re-parameterised depthwise convolution blocks with squeeze-and-excitation, SVTR neck (local convolution + transformer block), linear CTC head |
| Parameters | 3.05 M |
| Input | grayscale line, height normalised to 96 px |
| Output | 69 classes: Latin letters, digits, punctuation, plus the CTC blank |
| Loss | CTC |
| Hardware | single GTX 1660 (6 GB), WSL2 |

## Data

| Set | Lines | Origin |
|---|---|---|
| Base corpus | ~5,500 (after quarantine) | hand-transcribed lines: rabbinical court acts (Thessaloniki, 1919), marriage records, census margins, other community documents |
| Sa'adi Besalel a-Levi memoir | 2,931 kept of 4,928 | **aligned automatically**: page transcription matched to segmented lines with a CTC dynamic-programming alignment, then filtered (length mismatch, short lines, notes, Hebrew passages) |
| Gran Rabinato certificates ("Akto", 1941) | 124 | hand-validated, spelling normalised against a 56k-word Ladino dictionary |
| Figures and dates | dedicated batch | ages, days and years, which the base corpus covered poorly |

Held-out test sets (never in training, never in the language model): 436 historical lines, 11 JCT archive lines, census lines, held-out Sa'adi folios, and 11 lines from two complete unseen Akto certificates.

## Training

Fine-tuning in successive rounds, each round starting from the previous best model:

- learning rate 2e-5, 2 epochs, batch size 4, BatchNorm kept in eval mode;
- each new line is added with **2 crops** (tight and wide) and **3 augmented copies**;
- **replay of every earlier set** in each round (1,500 base-corpus lines, 1,500 Sa'adi lines, the figures batch, earlier acts), to avoid catastrophic forgetting;
- a candidate replaces the model in service only if it improves the held-out sets without degrading the others.

### Language model

Two character n-gram models (order 6 for the beam search, order 8 for re-ranking), with interpolated back-off smoothing, trained on `data/language_corpus.txt`:

- all validated transcriptions (excluding every test line);
- the Sa'adi text, weighted ×3, and the Akto lines, weighted ×6;
- 4,542 template sentences built from local first names, family names, trades and streets, so that names are spelled plausibly.

Decoding: beam of 40, 10 best characters per frame; score = acoustic + 0.60 × LM + 0.20 × length during search, then acoustic + 0.65 × LM + 0.50 × length for the final choice.

## Evaluation

Metric: **character accuracy = 1 − CER** (edit distance divided by the length of the reference), computed on held-out lines only. Scores on training lines are never reported, as they say nothing about generalisation.

| Test set | Accuracy |
|---|---|
| New Gran Rabinato certificates (never seen), model only | 80.9 % |
| Same, with language model | **86.7 %** |
| Historical rabbinical court lines | 88.4 % |
| JCT archive lines | 85.8 % |
| Census lines | 83.8 % |
| Sa'adi Besalel a-Levi memoir (held-out folios) | 91.5 % |

On the unseen certificates, the model went from 75.6 % to 80.9 % with fine-tuning, and to 86.7 % once the language model included the validated lines.

### Dataset audit

An audit of the training setup changed how results were measured:

- the validation split had been drawn **from the training set**, so its score was meaningless; it was replaced by documents never seen in training;
- **65 mislabeled pairs** (wrong crop or wrong text) were quarantined;
- one evaluation set was also part of the replay data and was dropped as a judge;
- the original learning rate (5e-6) was too low: the weights barely moved.

### What did not work

| Attempt | Result |
|---|---|
| Fine-tuning without replaying *all* earlier sets | Sa'adi −2.2 pts, unseen act −2.6 pts (forgetting) |
| Adding 1,073 census cells | no gain; unseen act −3 pts, JCT −1 pt |
| Interpolating old and new weights (15–50 %) | never better than the full fine-tune |
| One epoch on two new acts with small replay | gains only on the training-like set |

Main lesson: in this low-resource setting, **adding validated lines to the language model gave as much as re-training the network**, at no training cost.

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

## Limitations

- Lines must be cropped beforehand; page segmentation is not included (Kraken's `blla` segmenter can be used).
- Accuracy drops on faded scans and very irregular hands.
- Proper names, rare words and figures carry most of the remaining errors. Output is a reading aid: always check names, dates and numbers against the image.
- The training images come from historical archives and are not distributed here.

## Author

David Benadon. Personal project, built to read Thessaloniki community archives for family history research.

## License

Code under the MIT License (see `LICENSE`).
