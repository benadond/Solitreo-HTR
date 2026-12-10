"""CTC beam search guided by a character n-gram model of Ladino."""
from collections import Counter
from math import log
from pathlib import Path

import torch

from .decoder import hypotheses, timings


def log_probabilities(line):
    data = line.detach().float().cpu()
    if data.min() >= 0 and torch.allclose(data.sum(dim=0), torch.ones(data.shape[-1], device=data.device), atol=.002, rtol=0):
        return data.clamp_min(1e-20).log().numpy()
    return data.log_softmax(dim=0).numpy()


class CharacterModel:
    def __init__(self, transcripts, alphabet, order=4):
        self.order = order
        self.vocab_size = len(alphabet)+1
        self.counts = {}
        for text in transcripts:
            context = '^'
            for symbol in text+'$':
                for k in range(len(context)+1):
                    prefix = context[-k:] if k else ''
                    self.counts.setdefault(prefix, Counter())[symbol] += 1
                context = (context+symbol)[1-order:]
        self.totals = {prefix: sum(counts.values()) for prefix,counts in self.counts.items()}
        self.cache = {}

    def log_probability(self, context, symbol):
        context = context[1-self.order:]
        key = (context,symbol)
        if key in self.cache:
            return self.cache[key]
        prior = 1/self.vocab_size
        for k in range(len(context)+1):
            prefix = context[-k:] if k else ''
            counts = self.counts.get(prefix)
            if counts:
                prior = (counts[symbol]+5*prior)/(self.totals[prefix]+5)
        score = log(prior)
        self.cache[key] = score
        return score


def spell(labels, symbols):
    return ''.join(symbols[label] for label in labels)


def language_score(text, language):
    context = '^'
    score = 0.0
    for symbol in text+'$':
        score += language.log_probability(context,symbol)
        context = (context+symbol)[1-language.order:]
    return score


def rank_candidates(frames, language, symbols, width=20):
    return [(labels,acoustic,language_score(spell(labels,symbols),language))
            for labels,acoustic in hypotheses(frames,width=width)]


def select_candidate(candidates, strength, length_bonus=0.0):
    return max(candidates, key=lambda entry:entry[1]+strength*entry[2]+length_bonus*len(entry[0]))[0]


def corpus_transcripts(corpus: Path):
    """One transcription per line, stored in Kraken label order (reversed)."""
    return corpus.read_text(encoding='utf-8').splitlines()


def make_language_models(corpus, alphabet):
    texts = corpus_transcripts(corpus)
    return CharacterModel(texts, alphabet, order=6), CharacterModel(texts, alphabet, order=8)


def guided_reading(frames, search_language, ranking_language, symbols):
    scores = {(): 0.0}

    def prefix_score(labels):
        if labels not in scores:
            parent = labels[:-1]
            context_size = search_language.order - 1
            context = ('^'+spell(parent[-context_size:], symbols))[-context_size:]
            scores[labels] = scores[parent]+search_language.log_probability(context, symbols[labels[-1]])
        return .60*scores[labels]+.20*len(labels)

    alternatives = hypotheses(frames, width=40, token_width=10, prefix_score=prefix_score)
    candidates = [(labels, acoustic, language_score(spell(labels, symbols), ranking_language))
                  for labels, acoustic in alternatives]
    return select_candidate(candidates, strength=.65, length_bonus=.50)


def build_decoder(corpus: Path, codec):
    symbols = {labels[0]:char for char,labels in codec.c2l.items() if len(labels)==1}
    if len(symbols) != len(codec.c2l) or any(len(char)!=1 for char in symbols.values()):
        raise ValueError('Le décodage linguistique demande des caractères à une classe.')
    search_language, ranking_language = make_language_models(corpus, symbols.values())

    def decode(outputs, seq_lens=None):
        if outputs.ndim==2:
            outputs=outputs.unsqueeze(0)
        if seq_lens is None:
            seq_lens=[outputs.shape[-1]]*outputs.shape[0]
        result=[]
        for line,extent in zip(outputs,seq_lens,strict=True):
            if not extent:
                result.append([])
                continue
            frames=log_probabilities(line[:, :int(extent)])
            labels=guided_reading(frames, search_language, ranking_language, symbols)
            result.append(timings(labels,frames))
        return result

    return decode
