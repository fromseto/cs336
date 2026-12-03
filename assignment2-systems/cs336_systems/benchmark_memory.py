import torch
import torch.cuda.nvtx as nvtx
import time
import numpy.random as nr

from cs336_basics import model
from cs336_basics import data


def benmark_model(
    vocab_size,
    context_length,
    d_model,
    num_layers,
    num_heads,
    d_ff,
    syn_data
):
    x = syn_data[0]
    y = syn_data[1]
    transformerlm = model.BasicsTransformerLM(
        vocab_size, context_length,
        d_model, num_layers,
        num_heads, d_ff
    ).to(x.device)
    y_pred = transformerlm(x)

    for _ in range(4):
        _ = transformerlm(x)
    torch.cuda.synchronize()

    # start_time = time.perf_counter()
    # torch.cuda.nvtx.range_push("profiled_steps")
    torch.cuda.memory._record_memory_history(max_entries=1000000)
    # with nvtx.range("forward_pass"):
    for _ in range(4):
        _ = transformerlm(x)
    torch.cuda.synchronize()
    torch.cuda.memory._dump_snapshot("memory_snapshot.pickle")
    torch.cuda.memory._record_memory_history(enabled=None)

    # torch.cuda.nvtx.range_pop()
    # end_time = time.perf_counter()

    # forward_time = (end_time - start_time) / 4
    # print(f"Average forward step time: {forward_time * 1000:.2f}ms")

if __name__ == "__main__":
    vocab_size = 10000
    context_length = 512

    # args
    d_model = 512
    num_layers = 6
    num_heads = 8
    d_ff = 2048

    dataset = nr.randint(0, vocab_size, (10000,))
    syn_data = data.get_batch(dataset, 4, context_length, device="cuda:0") 
    benmark_model(vocab_size, context_length, d_model, num_layers, num_heads, d_ff, syn_data)
