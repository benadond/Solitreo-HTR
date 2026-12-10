"""Prefix beam search for CTC outputs and character alignment."""
from math import exp, log1p

import numpy as np
import torch


NEGATIVE_INFINITY = float('-inf')


def add_log(left, right):
    if left < right:
        left, right = right, left
    return left if right == NEGATIVE_INFINITY else left + log1p(exp(right-left))


def hypotheses(frames, width=20, token_width=6, prefix_score=None):
    token_width = min(token_width,frames.shape[0]-1)
    top = np.argpartition(-frames[1:],token_width-1,axis=0)[:token_width]+1
    beam = {(): (0.0,NEGATIVE_INFINITY)}

    def rank(entry):
        labels, values = entry
        return add_log(*values) + (prefix_score(labels) if prefix_score is not None else 0.0)

    for frame,choices in zip(frames.T.tolist(),top.T.tolist(),strict=True):
        following = {}
        for prefix,(blank,occupied) in beam.items():
            total=add_log(blank,occupied)
            pb,po=following.get(prefix,(NEGATIVE_INFINITY,NEGATIVE_INFINITY))
            continued=occupied+frame[prefix[-1]] if prefix else NEGATIVE_INFINITY
            following[prefix]=add_log(pb,total+frame[0]),add_log(po,continued)
            for char in choices:
                score=blank if prefix and char==prefix[-1] else total
                if score==NEGATIVE_INFINITY:
                    continue
                extended=prefix+(char,)
                eb,eo=following.get(extended,(NEGATIVE_INFINITY,NEGATIVE_INFINITY))
                following[extended]=eb,add_log(eo,score+frame[char])
        ranked=sorted(following.items(),key=rank,reverse=True)
        beam=dict(ranked[:width])
    return [(labels,add_log(*values)) for labels,values in beam.items()]


def best_prefix(log_likelihoods, beam_width=8):
    return hypotheses(log_likelihoods, width=beam_width)[0][0]


def timings(labels, log_likelihoods):
    if not labels:
        return []
    states = np.zeros(len(labels)*2 + 1, dtype=int)
    states[1::2] = labels
    jump = np.r_[False, False, (states[2:] != 0) & (states[2:] != states[:-2])]
    score = np.full(states.size, NEGATIVE_INFINITY)
    score[0] = 0
    frames = log_likelihoods.shape[1]
    previous = np.zeros((frames, len(states)), dtype='uint8')
    columns = np.arange(len(states))
    for index, frame in enumerate(log_likelihoods.T):
        scores = np.vstack((score, np.r_[NEGATIVE_INFINITY, score[:-1]],
                            np.where(jump, np.r_[NEGATIVE_INFINITY, NEGATIVE_INFINITY, score[:-2]], NEGATIVE_INFINITY)))
        previous[index] = scores.argmax(axis=0)
        score = frame[states] + scores[previous[index], columns]
    state = len(states)-1 if score[-1] >= score[-2] else len(states)-2
    label_intervals = {}
    for frame in range(frames-1, -1, -1):
        if state % 2:
            label = states[state]
            confidence = float(np.exp(log_likelihoods[label, frame]))
            _, end, best = label_intervals.get(state, (frame, frame, 0.0))
            label_intervals[state] = (frame, end, max(best, confidence))
        state -= previous[frame, state]
    return [(label, *label_intervals[2*i+1]) for i, label in enumerate(labels)]


def decode_ctc(outputs, seq_lens=None):
    outputs = torch.as_tensor(outputs)
    if outputs.ndim == 2:
        outputs = outputs.unsqueeze(0)
    if seq_lens is None:
        if outputs.shape[0] != 1:
            raise ValueError('Longueurs requises pour un lot de plusieurs lignes.')
        seq_lens = [outputs.shape[-1]]
    results = []
    for line, extent in zip(outputs, seq_lens, strict=True):
        data = line[:, :int(extent)].detach().float().cpu()
        if data.shape[1] == 0:
            results.append([])
            continue
        sums = data.sum(dim=0)
        if data.min() >= 0 and torch.allclose(sums, torch.ones_like(sums), atol=.002, rtol=0):
            log_likelihoods = data.clamp_min(1e-20).log().numpy()
        else:
            log_likelihoods = data.log_softmax(dim=0).numpy()
        labels = best_prefix(log_likelihoods)
        results.append(timings(labels, log_likelihoods))
    return results
