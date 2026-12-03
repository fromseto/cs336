import collections
from multiprocessing import Pool
import regex as re

from cs336_basics.pretokenization_example import find_chunk_boundaries

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

def counts(args):
    input_path, start, end = args
    with open(input_path, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")
        # return dict(re.finditer(PAT, chunk))
        counts_dict = {}
        for match in re.finditer(PAT, chunk):
            word = match.group(0)
            counts_dict[word] = counts_dict.get(word, 0) + 1
        return counts_dict


def get_stats(pre_tokens):
    pairs = collections.defaultdict(int)
    for token_tuple, freq in pre_tokens.items():
        symbols = list(token_tuple)
        for i in range(len(symbols)-1):
            pairs[symbols[i],symbols[i+1]] += freq
    return pairs

def merge_tuple(token_tuple: tuple[bytes, ...], pair: tuple[bytes, bytes]) -> tuple[bytes, ...]:
    first, second = pair
    merged_bytes = first + second

    new_tokens = []
    i = 0
    while i < len(token_tuple):
        # Look ahead for the target pair
        if i < len(token_tuple) - 1 and token_tuple[i] == first and token_tuple[i + 1] == second:
            new_tokens.append(merged_bytes)
            i += 2
        else:
            new_tokens.append(token_tuple[i])
            i += 1

    return tuple(new_tokens)

def update_vocab_freqs(
    vocab_freqs: dict[tuple[bytes, ...], int],
    best_pair: tuple[bytes, bytes]
) -> dict[tuple[bytes, ...], int]:
    new_vocab_freqs = {}

    for token_tuple, count in vocab_freqs.items():
        new_tuple = merge_tuple(token_tuple, best_pair)

        # If two different tuples collapse into the same merged tuple, sum their counts
        new_vocab_freqs[new_tuple] = new_vocab_freqs.get(new_tuple, 0) + count

    return new_vocab_freqs


def train_bpe(
    input_path: str,
    vocab_size: int = 1024,
    special_tokens: list[str] = ("<|endoftext|>"),
) ->tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Train a BPE."""
    num_processes = 4
    with open(input_path, "rb") as f:
        boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")

    # The following is a serial implementation, but you can parallelize this
    # by sending each start/end pair to a set of processes.
    args = [(input_path, start, end) for start, end in zip(boundaries[:-1], boundaries[1:])]

    with Pool(num_processes) as p:
        results = p.map(counts, args)

    pre_tokens = {}
    for r in results:
        for words, count in r.items():
            word_in_bytes = tuple(bytes([b]) for b in words.encode("utf-8"))
            pre_tokens[word_in_bytes] = pre_tokens.get(word_in_bytes, 0) + count

    num_merges = vocab_size - len(special_tokens) - 256

    merges = []
    vocab = []
    special_tokens_bytes = [i.encode("utf-8") for i in special_tokens]
    vocab.extend(special_tokens_bytes)
    vocab.extend([bytes([i]) for i in range(256)])
    for i in range(num_merges):
        pairs = get_stats(pre_tokens)
        best = max(pairs, key=pairs.get)
        print(best)
        # print(chr(best[0]), chr(best[1]))
        merges.append(best)
        pre_tokens = update_vocab_freqs(pre_tokens, best)
        vocab.append(best[0] + best[1])

    return {i: vocab[i] for i in range(len(vocab))}, merges

if __name__== "__main__":
    train_bpe("/home/user/lin/assignment1-basics/data/TinyStoriesV2-GPT4-valid.txt")