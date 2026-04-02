# notes on "Attention Is All You Need" (Vaswani et al. 2017)

reading this because I wanted to understand transformers from first principles before just using HuggingFace. these are rough notes, not a clean summary.

---

## the main idea

the paper kills RNNs for sequence tasks by using attention instead of recurrence. no sequential computation — the whole sequence is processed in parallel.

the key insight: you can model relationships between any two positions in a sequence directly (in O(1) steps) instead of sequentially like an RNN does. for long sequences this is a massive win.

## the architecture

encoder-decoder structure. encoder maps input to continuous representations, decoder generates output one token at a time.

both encoder and decoder are stacks of N=6 identical layers. each layer has:
1. multi-head self-attention
2. feed-forward network (two linear layers + ReLU)
residual connections + layer norm around each sub-layer.

## attention — the part I spent the most time on

`Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V`

it clicked for me when I thought of it as a soft lookup table. you have a query, you compare it against all keys, get a distribution over keys (the attention weights), then use that distribution to read values.

the `/ sqrt(d_k)` scaling was confusing at first. the reason: for large d_k, dot products get large in magnitude which makes softmax output near-one-hot. that kills gradients. dividing by sqrt(d_k) keeps the variance around 1.

### why multiple heads?

each head learns different "types" of attention relationships. the paper shows some heads attend to adjacent tokens (local structure), others attend across the whole sentence (global dependencies). you couldn't do this with a single attention operation.

## positional encoding

this one took me a while. since there's no recurrence, the model needs another way to know word positions. the solution: add a position-dependent signal to each embedding.

they use sin/cos at different frequencies. the key property I thought was clever: relative positions can be represented as linear functions of absolute positions. so the model can learn to attend based on relative position.

## things that confused me initially

- **why layer norm instead of batch norm?** batch norm is over the batch dimension, which is weird for variable-length sequences. layer norm normalizes over features, which works better here.

- **why the 3x head count?** using 8 heads with d_k=64 instead of 1 head with d_k=512. empirically it works better, the explanation in the paper is a bit hand-wavy ("different representation subspaces").

- **learned vs fixed positional encoding** — the paper tried both and got similar results. they went with sinusoidal because it generalizes to longer sequences.

## questions I still have

- how does the model handle very long sequences? the attention computation is O(n^2) in sequence length. this seems like a big problem for long documents. (follow up: this led to sparse transformers, longformer, etc.)
- is there a cleaner intuition for why the Transformer is better at long-range dependencies than LSTMs? I get that it's O(1) vs O(n) path length but I want a more concrete example.

## implementation

I built the attention mechanism from scratch in `experiments/attention_mechanism.py`. recommended — doing it manually makes the shapes a lot clearer.
