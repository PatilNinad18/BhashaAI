# BhashaAI research-v1 dataset documentation

The dataset is a local English-to-Hindi research collection. This document describes the completed release without providing rows, private review decisions or reference files. The owner authorized local training and evaluation. Public distribution of project-authored material requires a separate decision.

| Split | Translate | Simplify | Explain | Total |
| --- | ---: | ---: | ---: | ---: |
| Training | 1,800 | 400 | 300 | 2,500 |
| Validation | 180 | 40 | 30 | 250 |
| Held-out | 30 | 30 | 30 | 90 |

Training includes 1,400 BPCC-H-Daily pairs and 1,100 project-authored examples. Translate covers 1,000 everyday examples, 500 domain notices and 300 factual-preservation challenges. The custom references cover education, scholarships, payments, government services, utilities, employment, support and everyday communication.

## Preparation and review

The pipeline verified the pinned English–Hindi TSV, normalized Unicode and whitespace, screened for sensitive information, removed duplicates and checked source families and normalized text against reserved evaluation sources. Corrections preserve the original target in private provenance. Final Qwen examples retain complete responses within a 512-token budget, with assistant-only loss and supervised EOS.

The 2,500 training rows comprise 256 human-verified rows, 1,155 AI-reviewed unchanged targets and 1,089 AI-reviewed corrected targets. The AI assessments are correlated. All 340 custom references passed individual human verification. The 40-record priority audit passed. The full statistical audit has 535 deferred decisions, so population-level quality remains uncertified. Automated leakage checks have limited paraphrase coverage.

IN22-Gen (1,024 pairs) and IN22-Conv (1,503 pairs) were reserved for final evaluation. The 90 custom held-out references were isolated from model selection. See [source attribution and terms](THIRD_PARTY_NOTICES.md) and [model card](MODEL_CARD.md).
