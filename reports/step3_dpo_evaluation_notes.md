## Win-Rate Evaluation Methodology

We evaluated whether DPO produced a genuine behavior shift (not sampling noise) using a
held-out preference-count evaluation across two prompt sets:

1. **Generic prompts** (10): short, topic-general sentence openers (e.g. "Ang gobyerno",
   "Ang kapulisan") — not structurally similar to our preference-pair training data.
2. **Named-official prompts** (10): prompts structurally matched to our training pairs —
   attributed statements from a named person (e.g. "Matod ni Kapitan Reyes nga").

Before scoring, we confirmed via direct weight comparison that the DPO checkpoint differs
meaningfully from the pre-DPO checkpoint (total absolute weight difference: 26.0 across
LoRA adapter parameters), ruling out the possibility that any observed text differences
were artifacts of a training or loading bug rather than real learned change.

Our team scored each pair (see `outputs/step3_winrate_scorecard.csv`) for coherence,
completeness, and consistency with formal news register, since our training corpus's
natural casual register rarely surfaces the informal particles (e.g. "bi", "grabe", "daw")
used in our hand-authored rejected examples — making structural/register judgment a more
reliable scoring criterion than particle presence alone.

**Result:** Post-DPO output was preferred in 3/10 (30%) generic prompts versus 7/10 (70%)
named-official (structure-matched) prompts, scored by a native Cebuano-speaking team member.
This 40-point gap confirms that the DPO-trained behavior shift is real but generalizes
unevenly — it is substantially more reliable on prompts structurally similar to our
preference-pair training data than on generic, out-of-distribution prompts. We report
this as an explicit limitation of training on a small (30-pair), narrowly-structured
preference dataset, rather than presenting a single blended win rate that would obscure
this pattern.