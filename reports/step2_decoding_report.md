# Step 2: Decoding Strategies and KV Cache

## Decoding comparison

We compared four decoding strategies on the same three prompts, using the LoRA-adapted DistilGPT2 checkpoint and allowing up to 60 new tokens per output. 

**Greedy decoding** selects the highest-probability next token at each step, making it deterministic but prone to repeating a likely phrase. 

**Top-k sampling** samples from the `k` most probable next tokens; here, `k = 50` and temperature is `0.8`. 

**Nucleus (top-p) sampling** samples from the smallest set of tokens whose cumulative probability reaches `p`; here, `p = 0.92` and temperature is `0.8` (Holtzman et al., 2020). 

**Beam search** keeps several candidate sequences—in this run, four—and returns a high-scoring sequence; it is not a guarantee of fluent text.

The saved results in `step2_decode.json` show different continuations for the shared prompts, but not a clearly fluent winner. For **“Ang mga estudyante sa Cebu,”** greedy decoding repeats “mga kaso nga nagkadawat,” and beam search repeats “Gipasabot nga.” Top-k produces the fragment “abunay ang pagpahigayon sa mga klasuk-an,” while nucleus sampling produces names and phrases such as “Nacantino, MBCU” and “mga gihapas.” These samples illustrate that sampling changes the continuation and can reduce the exact repetition seen in greedy or beam outputs, but the outputs remain noisy and do not establish Cebuano fluency. Since top-k and nucleus are stochastic, treat saved generations as examples rather than guaranteed reproducible outputs; set and report a random seed for repeatable comparisons.

## KV-cache benchmark

During autoregressive generation, a KV cache retains attention keys and values from previous tokens so the model need not recompute them for every new token. This can reduce repeated computation, at the cost of memory for the growing cache. The notebook benchmarks both `use_cache=True` and `False` over five runs and defines speedup as `uncached time / cached time`; a value above 1 means caching was faster.

The benchmark artifacts currently disagree, so no single speedup should be presented as the final result:

| Artifact | Benchmark described | Reported speedup |
|---|---|---|
| Notebook's recorded run | One prompt; 50, 100, and 150 generated tokens; five runs | 3.96×, 3.96×, 5.55× |
| `step2_decode.json` | Three prompts; cached and uncached time per prompt | 0.95×, 1.51×, 1.02× |
| Supplied benchmark figure | 50, 100, and 150 tokens | 0.59×, 1.02×, 0.86× |

These are different measurements and are not directly interchangeable. Rerun the benchmark with a documented prompt, device, generation lengths, warm-up policy, and repeated runs; save the raw timings and regenerate both the JSON and figure from that same run. Until then, report the discrepancy rather than claiming consistent acceleration.

## Mixture-of-Experts inference cost

In a Mixture-of-Experts (MoE) model, a router typically activates only a subset of experts for each token, which can reduce computation compared with activating all parameters. However, the full expert weights may still need to reside in memory, and routing, memory traffic, and communication between devices can add cost. Thus, fewer active parameters per token do not automatically mean lower end-to-end inference cost (Fedus et al., 2022).

## References

- Fedus, W., Zoph, B., & Shazeer, N. (2022). *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity*. Journal of Machine Learning Research, 23(120), 1–39.
- Holtzman, A., Buys, J., Du, L., Forbes, M., & Choi, Y. (2020). *The Curious Case of Neural Text Degeneration*. International Conference on Learning Representations.

*Evidence: [`step2_decoding.ipynb`](../notebooks/step2_decoding.ipynb), [`step2_decode.json`](../outputs/step2_decode.json), and [`kvcache_benchmark.png`](../outputs/figures/kvcache_benchmark.png).*
