# BhashaAI V1 · English-to-Hindi research pipeline

**Intended use** is controlled local research on translation and language accessibility. The release contains code and documentation. It requires separately obtained local model files. The semantic acceptance gate failed, and 535 statistical audit decisions remain deferred.

| Mode | Engine | Availability |
| --- | --- | --- |
| Translate | IndicTrans2-200M in FP16 | Default |
| Simplify | IndicTrans2 followed by Qwen3-1.7B with the step-300 adapter | Experimental, explicit opt-in |
| Explain | Same two stages with a distinct explanation prompt | Experimental, explicit opt-in |

The English source is authoritative. The B prompt supplies the intermediate Hindi translation separately. The original translation remains available for comparison. Inputs are limited to 6,000 characters, 256 Indic encoder tokens and 1,024 Qwen prompt tokens. The output budget is 256 tokens per stage. The frozen routing, revisions, hashes and decoder settings are recorded in [the selection](configs/phase5_final_selection.json).

## Training

The Qwen adapter used supervised QLoRA on 2,500 examples and 250 validation references. It used NF4 with double quantization, BF16 compute, rank 16, alpha 32 and dropout 0.05. The 17,432,576 trainable parameters cover attention and feed-forward projections. The two-epoch run completed 626 optimizer steps with microbatch size one and eight accumulation steps.

The best checkpoint at step 300 reduced teacher-forced validation loss from 1.33312 to 0.61626. The final checkpoint scored 0.63021. All 392 selected adapter tensors passed reload verification. The exported adapter SHA-256 is `cb71ce9e87484f974a667ea9c400ef417fec1a1703ef4189ca85443a798236cf`. The base weights were frozen. See [dataset documentation](DATASET_CARD.md).

## Evidence and limitations

The final evaluation covered 2,617 predictions. The [README results](README.md#evaluation) report corpus BLEU and chrF++ separately. In the 70-case development comparison, B introduced three new critical regressions. It sometimes changed obligations into permissions, omitted conditions or added unsupported instructions. Translation can also confuse literal and contextual meanings. The output warnings are heuristics. Review sources directly for consequential information.

The adapter and training examples remain local. The [third-party notices](THIRD_PARTY_NOTICES.md) cover upstream rights. The owner has yet to authorize distribution of the adapter or project-authored dataset.
