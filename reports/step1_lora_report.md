# Step 1: Cebuano Data, Scaling Laws, and LoRA Fine-Tuning

## Scaling laws and the adaptation strategy

Scaling-law research shows that language-model performance depends predictably on model size, dataset size, and compute (Kaplan et al., 2020). Hoffmann et al. (2022) further estimated that compute-optimal pretraining requires approximately 20 training tokens for each model parameter, the idea commonly associated with Chinchilla scaling. DistilGPT2 has 82,207,488 parameters. For a full pretraining model of this size, this estimate would correspond to roughly 1.64 billion training tokens. The project's cleaned Cebuano corpus contains 479,835 tokens, far below that approximate scale.

This does not make the project comparable to pretraining a competitive language model from scratch. It makes full pretraining inappropriate for the available data and resources. Instead, the project adapts a pretrained DistilGPT2 model to Cebuano text through LoRA (Low-Rank Adaptation). LoRA freezes the pretrained weights and adds small trainable low-rank matrices to selected layers (Hu et al., 2021). The training update therefore changes only a narrow set of parameters while preserving the model's general linguistic representations.

In this project, LoRA was applied to DistilGPT2's `c_attn` attention modules with rank 16 and alpha 32. The notebook reports 294,912 trainable parameters out of 82,207,488 total parameters, or approximately 0.36%. This parameter-efficient setup is appropriate for a low-resource, reproducible academic experiment, but it does not turn the small corpus into the equivalent of billion-token pretraining data.

## Data preparation

The text was cleaned in `step1_data_prep.ipynb` and stored as `cebuano_corpus_cleaned.txt`. Cleaning began with 11,302 entries and retained 7,298 entries; 1,240 entries were excluded as truncated, in addition to entries with metadata or fewer than 20 characters. The training notebook converted the cleaned text into 128-token chunks. It created 3,748 chunks, of which 3,373 were used for training and 375 for evaluation after a 90/10 split.

The project uses Cebuano text associated with `josephimperial/CebuaNER` and `filbench/cebuano-readability`. CebuaNER is licensed under CC BY-NC 4.0, and the plain text used for the language-model experiment is reconstructed from its tagged tokens. The Cebuano readability dataset is licensed under CC BY 4.0. These dataset licences and the intended academic use should be stated in the repository and in any public release.

## Training and results

The LoRA model was trained for 20 epochs with a learning rate of 5×10⁻⁴, cosine learning-rate scheduling, 100 warmup steps, and 128-token training chunks. Training reported a final training loss of 3.778 and an evaluation loss of 3.669. The saved result gives perplexity of 39.20.

The loss decrease provides evidence that the model adapted numerically to the Cebuano training distribution. It does not by itself establish fluent or factually correct Cebuano. The before-and-after generations are useful qualitative evidence:

| Prompt | Before LoRA | After LoRA |
|---|---|---|
| `Nagsugod na ang` | `Nagsugod na angi ng nga nga nga nga ...` | `Nagsugod na ang mga kapulisan sa mga kapulisan sa mga kapulisan ...` |

The generated text after fine-tuning is more recognizably Cebuano and longer, but it remains highly repetitive and is not complete fluent prose. The outputs demonstrate an initial adaptation toward Cebuano patterns while showing that the data size, training setup, or both remain insufficient for high-quality generation. Lower perplexity should therefore be interpreted as improved fit to the corpus, not as proof of general production-quality Cebuano language ability.

## References

- Kaplan, J., McCandlish, S., Henighan, T., Brown, T. B., Chess, B., Child, R., ... & Amodei, D. (2020). *Scaling Laws for Neural Language Models*. arXiv:2001.08361.
- Hoffmann, J., Borgeaud, S., Mensch, A., Buchatskiy, I., Cai, T., Rutherford, E., ... & Sifre, L. (2022). *Training Compute-Optimal Large Language Models*. arXiv:2203.15556.
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, W., Wang, L., & Chen, W. (2021). *LoRA: Low-Rank Adaptation of Large Language Models*. arXiv:2106.09685.

*Evidence: [`step1_data_prep.ipynb`](../notebooks/step1_data_prep.ipynb), [`step1_lora.ipynb`](../notebooks/step1_lora.ipynb), [`step1_lora.json`](../outputs/step1_lora.json), [`step1_before_after.json`](../outputs/step1_before_after.json), and [`loss_curve.png`](../outputs/figures/loss_curve.png).*
