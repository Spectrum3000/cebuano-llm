# Step 4: Architecture Comparison Note

## Part 1: Positional Embeddings — Learned Absolute vs. RoPE/ALiBi

GPT-2, and DistilGPT2 by inheritance, uses **learned absolute positional embeddings**: a
separate trainable embedding vector for each position index (0 to 1023 for GPT-2), added
directly to the token embedding before the first transformer block. The model has to learn,
from data, what "position 5" vs. "position 500" means — there's no built-in notion of
relative distance between tokens.

**RoPE (Rotary Position Embeddings)**, introduced in Su et al.'s RoFormer (2021), instead
encodes position by rotating the query and key vectors in attention by an angle proportional
to their position, so that the dot product between two tokens' query/key vectors naturally
encodes their *relative* distance, not their absolute position. **ALiBi** (Press et al., 2021)
takes a simpler approach: it adds a fixed, non-learned penalty to attention scores that grows
linearly with the distance between the query and key token, biasing attention toward nearby
tokens without any extra parameters at all.

**Would either help a setup like ours?** A few considerations specific to this project:

- Our fine-tuning is short-context (128-token chunks) and small-scale, so RoPE's main
  advantage — better extrapolation to sequence lengths longer than what the model saw in
  training — is largely irrelevant here. We are not asking the model to generalize to
  longer contexts than it trained on.
- Learned absolute embeddings are the *weakest* for low-resource adaptation in one specific
  way: adapting to a new language via LoRA only touches attention weights (`c_attn`), not the
  positional embedding table itself, which was fit almost entirely on English text's
  positional statistics. In principle, RoPE or ALiBi would sidestep this issue entirely,
  since neither has a learned embedding table to adapt in the first place — position is
  computed, not looked up.
- In practice, this is a second-order effect for our project: our core bottleneck (shown in
  Step 0 and Step 1) is vocabulary/subword coverage for Cebuano, not positional reasoning.
  Swapping position embedding schemes would not fix the tokenizer fragmentation issue that
  drives most of our baseline's poor performance.
- Conclusion: RoPE/ALiBi are architecturally more elegant and would plausibly offer small
  robustness benefits (less reliance on a position table that never saw Cebuano-specific
  positional patterns during pretraining), but they are not the primary lever for our
  low-resource adaptation problem. If we were building a model for longer-context Cebuano
  generation from scratch, RoPE or ALiBi would be the more sensible default; for adapting an
  already-pretrained short-context model like DistilGPT2, the choice is architecturally
  fixed and not worth changing via LoRA alone.

## Part 2: Decoder-Only vs. Encoder-Only — Which Architecture Fits Which Cebuano Task

GPT-2/DistilGPT2 is **decoder-only**: it processes tokens left-to-right with causal
(unidirectional) attention, so each token can only attend to the tokens before it. This
architecture is naturally suited to *generation* — predicting what comes next — which is
exactly what Steps 1–3 of this project exercise did.

**Encoder-only models** (e.g. mBERT, or Filipino-specific variants like RoBERTa-Tagalog or
similar Filipino BERT checkpoints) use **bidirectional** attention: every token can attend to
every other token in the sequence, both before and after it. This makes them much better
suited to *understanding* tasks — classification, tagging, extraction — where the goal is to
produce a label or structured output for an already-complete input, rather than to generate
new text.

**Concrete example — CebuaNER (from Step 1):** our corpus-prep step discarded CebuaNER's
named-entity tags to get plain text for language-model fine-tuning. But NER tagging itself —
labeling each token as a person, organization, location, etc. — is fundamentally a
*token classification* task over a fixed, fully visible input sentence. For this task, an
encoder-only model is the architecturally better fit:

- Every token's tag can depend on context from *both* directions (e.g., a name following "Mr."
  vs. preceding "Street" disambiguates person vs. location), which bidirectional attention
  captures directly. A decoder-only model attending only left-to-right has to infer the same
  distinction without ever seeing what comes after the token it's tagging.
- NER doesn't require open-ended generation — there's one correct labeling for a given
  sentence, not a creative continuation. Encoder-only models paired with a classification
  head are the standard, more parameter-efficient choice for this kind of task (this is
  exactly why BERT-family models dominate NER/tagging leaderboards, while GPT-family models
  dominate open-ended generation benchmarks).
- A Filipino/Tagalog BERT variant, further fine-tuned on Cebuano NER data, would likely
  outperform a decoder-only model like DistilGPT2 adapted for the same task — not because of
  scale, but because the architecture's bidirectional attention is a better structural match
  for what the task actually requires.

**Where decoder-only remains the right choice:** our project's actual goals — open-ended
text generation, decoding-strategy comparison, and behavior alignment via DPO — are
inherently generative tasks. For these, decoder-only is the correct architectural choice,
which is why we built on DistilGPT2 rather than a BERT-family model throughout this project.

## Summary

| Choice | What we used | Alternative | Would it help *this* project? |
|---|---|---|---|
| Position embeddings | Learned absolute (GPT-2 family) | RoPE / ALiBi | Marginal — not our actual bottleneck |
| Architecture | Decoder-only (GPT-2 family) | Encoder-only (mBERT, Filipino BERT) | Not for generation/DPO; yes for NER-style tasks like CebuaNER's original tagging |
