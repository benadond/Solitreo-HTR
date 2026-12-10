#!/usr/bin/env python3
"""Transcribe Solitreo line images into transliterated Ladino.

    python read.py examples/bet_din_line.png
    python read.py lines/*.png --no-lm --raw
"""
import argparse
from pathlib import Path

from solitreo.reader import DEFAULT_CORPUS, DEFAULT_MODEL, SolitreoReader


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('images', type=Path, nargs='+', help='cropped line images')
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--corpus', type=Path, default=DEFAULT_CORPUS, help='text used by the character language model')
    parser.add_argument('--no-lm', action='store_true', help='plain CTC beam search, no language model')
    parser.add_argument('--raw', action='store_true', help="keep abbreviations such as n' (Ben)")
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()

    import torch
    torch.set_num_threads(2)
    reader = SolitreoReader(args.model, args.corpus, language_model=not args.no_lm,
                            device='cpu' if args.cpu else None)
    for image in args.images:
        text = reader.read(image, expand=not args.raw)
        print(f'{image.name}\t{text}' if len(args.images) > 1 else text)


if __name__ == '__main__':
    main()
