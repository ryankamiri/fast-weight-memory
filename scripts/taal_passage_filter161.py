"""Optional, task-specific prefilter for tokenized BABILong context prefixes."""
from collections import Counter
import random

def trigrams(tokens):
    return zip(tokens, tokens[1:], tokens[2:])

def fit_counts(tokenizer, training_prefixes):
    counts = Counter()
    for prefix in training_prefixes:
        passage = tokenizer.decode(prefix).split('<context>')[-1].split('</context>')[0]
        tokens = tokenizer.encode(passage, add_special_tokens=False).ids
        counts.update(set(trigrams(tokens)))
    return counts

def filter_context(tokenizer, prefix, counts, uniform=False):
    """Keep at most 1792 tokens when the original prefix exceeds 2304 tokens."""
    if len(prefix) <= 2304:
        return prefix
    text = tokenizer.decode(prefix)
    header, opening, _ = text.partition('<context>')
    _, closing, footer = text.partition('</context>')
    if not opening or not closing:
        raise ValueError('Expected the BABILong context tags')
    start = len(tokenizer.encode(header + opening, add_special_tokens=False).ids)
    end = len(prefix) - len(tokenizer.encode(closing + footer, add_special_tokens=False).ids)
    width = 32
    budget = (1792 - start - len(prefix) + end) // width
    if budget <= 0 or end <= start:
        raise ValueError('Unexpected prompt length or context boundaries')
    windows = list(range(start, end - width + 1, width))
    if uniform:
        selected = [windows[int((i + .5) * len(windows) / budget)] for i in range(budget)]
    else:
        tie_break = random.Random(161)
        def rank(offset):
            grams = trigrams(prefix[offset:offset + width + 2])
            return max((counts.get(g, 0) for g in grams), default=0), tie_break.random()
        selected = sorted(windows, key=rank, reverse=True)[:budget]
    result = prefix[:start]
    for offset in sorted(selected):
        result.extend(prefix[offset:offset + width])
    result.extend(prefix[end:])
    return result
