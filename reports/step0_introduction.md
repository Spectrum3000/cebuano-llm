# Introduction and Step 0 Baseline

This project evaluates how well a pretrained language model can be adapted for Cebuano text generation and how its behavior changes after fine-tuning and preference optimization. We begin with DistilGPT2, establish a baseline for its Cebuano tokenization and generation, and then fine-tune it with LoRA on a Cebuano corpus. The later stages compare decoding strategies and KV-cache inference, apply Direct Preference Optimization (DPO) to target a formal-versus-casual register distinction, and discuss positional encodings and model architectures suited to Cebuano tasks. We use the baseline, training curves, generated examples, and inference timings to assess these methods; the experiments test for improvement rather than assume it.

The baseline tokenizer splits several sampled Cebuano words into more pieces than their English counterparts. For example, `buntag` (“morning”) becomes `b`, `unt`, `ag` (3 tokens), while `morning` is 1 token. `gikinahanglan` (“necessary”) becomes `g`, `ik`, `in`, `ah`, `ang`, `lan` (6 tokens), compared with 1 token for `necessary`; `panimalay` (“household”) becomes `pan`, `imal`, `ay` (3 tokens), compared with 2 tokens for `household` (`house`, `hold`). These examples illustrate fragmentation in the sampled vocabulary, not a comprehensive measure of Cebuano coverage or language ability.

Baseline generation also shows repetition. 
With the prompt: **“Nagsugod na ang”**, 
DistilGPT2 produced: **“Nagsugod na angi ng nga nga nga …”**. 

The notebook uses greedy decoding (`do_sample=False`) with `max_new_tokens=50`; the prompt is included in the saved output. Keep these settings and prompts consistent when comparing later generations.

*Evidence: [`step0_baseline.ipynb`](../notebooks/step0_baseline.ipynb) and [`step0_baseline.json`](../outputs/step0_baseline.json).*
