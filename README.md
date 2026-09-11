# SigExt + Extensions: Faithfulness, Agentic Refinement, and Semantic Coverage

## Introduction

Large Language Models (LLMs) can produce fluent abstractive summaries, but prompting alone gives limited control over **what information is covered** and **whether every generated claim is supported by the source**.

[**SigExt**](https://www.amazon.science/publications/salient-information-prompting-to-steer-content-in-prompt-based-abstractive-summarization) (Xu et al., EMNLP 2024) addresses content steering by extracting salient keyphrases from the source document and injecting them into the summarization prompt.

This project reproduces the SigExt pipeline and adds **three extensions**:

1. **Hallucination Filter** — post-generation faithfulness verification and source-grounded correction.
2. **Three-Layer Agentic Refinement** — LLM-based critique and targeted enhancement of SigExt summaries.
3. **Semantic Coverage Feedback Refinement** — reference-free detection of omitted salient source information using contextual semantic units, SBERT, and a guarded refinement policy.

The experiments use the **CNN/DailyMail** dataset. The baseline and earlier extensions are evaluated with **Mistral** and **Claude Haiku**; Extension 3 is evaluated on the 500-example Mistral Extension-2 output set.

---

## System Architecture

The project contains one SigExt baseline and three improvement modules.

```text
                         ┌─────────────────────────────────────┐
                         │          SOURCE DOCUMENT            │
                         └──────────────┬──────────────────────┘
                                        │
                         ┌──────────────▼──────────────────────┐
                         │           STAGE 1: SigExt           │
                         │                                     │
                         │  1. Candidate phrase extraction     │
                         │  2. Longformer salience scoring     │
                         │  3. Top-K selection + deduplication │
                         │  4. Prompt enrichment → LLM         │
                         └──────────────┬──────────────────────┘
                                        │
                                  Baseline Summary
                                        │
                   ┌────────────────────┴────────────────────┐
                   │                                         │
        ┌──────────▼──────────┐                  ┌───────────▼────────────┐
        │ EXT 1: Hallucination│                  │ EXT 2: Three-Layer    │
        │ Filter              │                  │ Agentic Refinement    │
        │                     │                  │                       │
        │ Evidence retrieval  │                  │ Layer 1: Drafter     │
        │ SBERT + NLI         │                  │ Layer 2: Critic      │
        │ Conditional repair  │                  │ Layer 3: Enhancer    │
        └──────────┬──────────┘                  └───────────┬───────────┘
                   │                                         │
            Verified Summary                         E2 Refined Summary
                                                              │
                                                   ┌──────────▼───────────┐
                                                   │ EXT 3: Semantic     │
                                                   │ Coverage Feedback   │
                                                   │                     │
                                                   │ Semantic units      │
                                                   │ SBERT coverage      │
                                                   │ Guarded refinement  │
                                                   └──────────┬───────────┘
                                                              │
                                                       Final E3 Summary
```

**Important experimental relationship**

- **Extension 1** and **Extension 2** are independent alternatives applied to SigExt outputs.
- **Extension 3** is evaluated on the **Extension-2 Mistral outputs**. It does not use Extension 1 as an input.
- Gold/reference summaries are **not used during Extension-3 inference**. They are used only afterward for offline evaluation.

---

## Stage 1 — SigExt Baseline

SigExt steers LLM summarization by identifying source phrases that are likely to be relevant to the target summary and injecting the selected phrases into the LLM prompt.

### 1.1 Data Preparation

The pipeline downloads CNN/DailyMail and applies preprocessing including:

- **Tokenization and truncation** using the Longformer tokenizer
- **Candidate phrase extraction** from the source and reference
- Storage of raw text, truncated text, phrase spans, and metadata in JSONL files

### 1.2 Keyphrase Extractor Training

A **Longformer-base** model is fine-tuned to distinguish summary-relevant phrases from irrelevant phrases.

For each source candidate phrase, ROUGE-1 is computed against reference-summary phrases. A candidate is labeled positive if it satisfies at least one of:

- ROUGE-1 F1 >= 0.6
- precision >= 0.8
- recall >= 0.8

The model is trained with class balancing to handle the strong positive/negative imbalance.

### 1.3 Keyphrase Inference

The trained Longformer scores candidate phrases in each test document. Phrase-level scores are obtained from the underlying token scores and merged back into the dataset.

### 1.4 Zero-Shot Summarization

The prompt-construction stage:

1. ranks candidate phrases by model score;
2. filters low-scoring phrases;
3. removes near-duplicates using `rapidfuzz`;
4. selects the top-K phrases (**K=15** for CNN/DailyMail);
5. injects them into the summarization prompt.

Example prompt suffix:

```text
Please write a short summary for the article in 1-2 sentences.
Consider include the following information:
[phrase1]; [phrase2]; ...; [phrase15]
```

The enriched prompt is then sent to the active LLM.

---

# Extension 1 — Hallucination Filter

## Motivation

SigExt improves content steering, but a generated summary may still contain claims that are unsupported by the source. Extension 1 adds a **post-generation faithfulness verifier**.

## Method

The filter operates at sentence level.

### Step 1 — Sentence Segmentation

The generated summary is split into sentences using NLTK.

### Step 2 — Evidence Retrieval

For every generated sentence, source sentences are ranked with a hybrid score combining:

- **SBERT cosine similarity**
- **Jaccard lexical overlap**

Redundant evidence sentences are removed before selecting the final evidence set.

### Step 3 — Faithfulness Classification

Each generated sentence is checked with two signals:

- SBERT source similarity
- NLI entailment probability using `dleemiller/ModernCE-large-nli`

A sentence is flagged only when both semantic similarity and entailment are weak.

### Step 4 — Conditional Regeneration

Flagged sentences are passed back to the active LLM together with retrieved source evidence.

The LLM either:

- returns a source-grounded replacement, or
- returns `UNSUPPORTED`.

A repaired sentence must pass a relaxed verification check. Dropping is used only as a fallback.

## Hyperparameter Tuning

The evidence-set size and faithfulness thresholds are tuned with **Optuna** on a separate tuning set.

The tuning/verification split is kept separate to reduce overfitting.

## Results

| Metric | Mistral Baseline | Mistral Filtered | Claude Baseline | Claude Filtered |
|---|:---:|:---:|:---:|:---:|
| ROUGE-1 F1 | 37.81 | 37.00 | 37.92 | 37.27 |
| ROUGE-L F1 | 23.54 | 23.05 | 23.22 | 22.89 |
| BERTScore F1 vs. source | 65.52 | 79.88 | 80.20 | 80.16 |
| Hallucination rate | 12.56% | — | 8.51% | — |

### Key Findings

- Mistral receives the largest faithfulness gain: BERTScore F1 against the source improves from **65.52 to 79.88**.
- Claude starts from a substantially stronger faithfulness level, so its post-filter change is small.
- ROUGE decreases slightly while source-grounded faithfulness improves, illustrating a quality/faithfulness trade-off.
- The filter modifies **147/500 Mistral summaries** and **81/500 Claude summaries**.

---

# Extension 2 — Three-Layer Agentic Refinement

## Motivation

Even when the correct keyphrases are inserted into the prompt, an LLM may omit them or fail to express their underlying meaning. Extension 2 turns summarization into a structured critique-and-revision loop.

## Method

### Layer 1 — Drafter

The standard SigExt prompt produces the initial summary.

### Layer 2 — Critic

A second LLM call acts as a data auditor and checks:

- whether required SigExt keyphrases are missing;
- whether the draft contains factual discrepancies relative to the source.

The critic returns either `PASS` or structured feedback.

### Layer 3 — Enhancer

If the critic does not return `PASS`, a third LLM call revises the draft while attempting to preserve the original structure and supported content.

If the critic returns `PASS`, the draft is returned unchanged.

## Results

| Metric | Mistral Initial | Mistral Refined | Claude Initial | Claude Refined |
|---|:---:|:---:|:---:|:---:|
| ROUGE-1 F1 | 38.89 | 37.85 | 37.64 | 36.95 |
| ROUGE-1 Recall | 47.26 | 50.18 | 59.95 | 60.90 |
| ROUGE-2 F1 | 14.11 | 13.72 | 14.30 | 14.01 |
| ROUGE-L F1 | 24.28 | 23.51 | 23.16 | 22.58 |
| Average length | 77.59 | 90.87 | 116.05 | 120.88 |

### Key Findings

- ROUGE-1 recall improves for both models.
- The stronger recall comes with a modest decrease in ROUGE F1.
- Refined summaries are longer, especially for Mistral.
- Extension 2 therefore behaves primarily as a **recall-oriented refinement mechanism**.

---

# Extension 3 — Semantic Coverage Feedback Refinement

## Motivation

Extension 1 asks:

> **Is the generated content supported by the source?**

Extension 3 asks the complementary question:

> **Did the generated summary semantically cover the salient information identified from the source?**

This makes Extension 3 an **omission/coverage detector**, rather than another hallucination detector.

It also differs from Extension 2: the Extension-2 critic is another LLM, while the main coverage decision in Extension 3 is produced by a deterministic **semantic-unit + SBERT evaluator**. The LLM is used only for optional final editing.

## Reference-Free Inference

Extension 3 intentionally excludes gold/reference summaries from the inference loop.

During inference it uses only:

- the source document;
- the exact SigExt-selected K=15 keyphrases recovered from `prompt_input`;
- the generated Extension-2 summary.

Human references are introduced only after all E3 outputs are finalized, for offline ROUGE/SBERT evaluation.

## Step 1 — Recover the Actual SigExt Keyphrases

Rather than taking the first 15 candidate phrases from the stored candidate list, E3 parses the exact keyphrases that were actually injected into the SigExt prompt.

This is important because the candidate list can contain many phrases that were never selected for generation.

## Step 2 — Contextualize Keyphrases

Each selected keyphrase is mapped back to its source sentence using:

1. exact normalized matching;
2. fuzzy matching as a fallback.

Keyphrases that map to the same source sentence are grouped into one **Salient Semantic Unit**.

This avoids treating isolated words as independent semantic requirements and gives the evaluator the local context needed to recognize paraphrases.

## Step 3 — Semantic Coverage Evaluation

Each semantic unit is embedded with:

```text
sentence-transformers/all-MiniLM-L6-v2
```

It is compared with:

- each generated-summary sentence;
- the whole generated summary.

The maximum cosine similarity is used as the semantic context score.

Exact keyphrase occurrence is also recorded as a supporting anchor signal.

### Coverage Decision

The prototype fixed thresholds are:

```text
COVERED:
    context similarity >= 0.60
    OR all lexical anchors are present

PARTIAL:
    context similarity >= 0.45
    OR at least one anchor is present

MISSING:
    otherwise
```

The semantic score is primary; lexical anchors are safeguards for cases where SBERT gives a low similarity despite explicit phrase preservation.

## Step 4 — Batch Coverage Analysis

The evaluator was run on the 500 Mistral Extension-2 predictions.

One upstream E2 output was invalid (`Error: Layer 3 Failed`), leaving **499 valid summaries**.

### E2 Coverage Status Before E3 Refinement

| Status | Count |
|---|---:|
| PASS | 89 |
| PARTIAL | 221 |
| MISSING | 189 |
| **Valid total** | **499** |

Across the valid set:

- **3,921** salient semantic units were evaluated;
- baseline average full semantic coverage was **0.7705**.

## Step 5 — Conservative Refinement Routing

To avoid unnecessary rewriting:

```text
PASS     → keep E2 summary unchanged
PARTIAL  → keep E2 summary unchanged; retain diagnostic feedback
MISSING  → generate one targeted refinement candidate
```

Only the **189 MISSING** cases are sent to the local editor.

## Step 6 — Local Mistral Refinement

Because hosted API rate limits prevented reliable completion calls during the experiment, final E3 candidate generation uses:

```text
mistralai/Mistral-7B-Instruct-v0.3
```

loaded locally in Google Colab using **4-bit quantization**.

The prompt asks the model to:

- preserve supported E2 content;
- integrate only genuinely missing information;
- avoid duplication;
- avoid unsupported facts;
- keep the result concise;
- return only the revised summary.

## Step 7 — Guarded Acceptance Gate

A generated candidate is **not automatically accepted**.

The system re-runs the semantic coverage evaluator and accepts the candidate only if all constraints hold:

- semantic coverage improves;
- the number of `MISSING` units does not increase;
- the candidate adds no more than 25 words;
- total length is at most 120 words;
- the candidate contains at most 2 sentences;
- no meta-commentary is detected;
- the generation is non-empty.

If any condition fails, the system falls back to the original E2 summary.

This makes the refinement stage **selective and failure-safe** with respect to the E3 coverage objective.

## Final Extension-3 Results

### Routing

| Metric | Result |
|---|---:|
| Valid examples | 499 |
| PASS left unchanged | 89 |
| PARTIAL left unchanged | 221 |
| MISSING candidates generated | 189 |
| Refinements accepted | 7 |
| Refinements rejected | 182 |
| Candidate acceptance rate | 3.70% |
| Final system intervention rate | 1.40% |
| Processing failures | 0 |

### Final E2 vs. E3 Evaluation

| Metric | E2 | E3 | Delta |
|---|---:|---:|---:|
| ROUGE-1 F1 | 37.9290 | 37.8865 | -0.0425 |
| ROUGE-2 F1 | 13.7474 | 13.7133 | -0.0341 |
| ROUGE-L F1 | 23.5558 | 23.5379 | -0.0179 |
| ROUGE-Lsum F1 | 32.9404 | 32.9103 | -0.0301 |
| ROUGE-1 Recall | 50.2853 | 50.2398 | -0.0455 |
| ROUGE-1 Precision | 32.5187 | 32.4842 | -0.0345 |
| SBERT vs. reference | 0.7573 | 0.7569 | -0.0004 |
| SBERT vs. source | 0.8328 | 0.8326 | -0.0002 |
| **Semantic coverage** | **0.7705** | **0.7727** | **+0.0022** |
| Average words | 75.6493 | 75.6954 | +0.0461 |

No accepted final summary had lower semantic coverage than its E2 input.

### Accepted Refinement Subset

For the 7 accepted cases:

| Metric | Before | After | Delta |
|---|---:|---:|---:|
| **Semantic coverage** | **0.7044** | **0.8595** | **+0.1552** |
| ROUGE-1 F1 | 40.3520 | 37.3245 | -3.0275 |
| ROUGE-1 Recall | 51.6387 | 48.3934 | -3.2453 |
| SBERT vs. reference | 0.7303 | 0.6995 | -0.0308 |

### Interpretation

The final E3 system is intentionally conservative.

- Only **1.40%** of valid summaries are ultimately changed.
- Overall semantic coverage improves slightly while global ROUGE, SBERT, and average length remain almost unchanged.
- On accepted cases, source-derived semantic coverage improves substantially.
- The accepted subset also shows that maximizing source-salient coverage is **not equivalent to maximizing similarity to one human-written reference summary**. Human highlights can legitimately omit source details that SigExt considers salient.
- Because coverage improvement is part of the acceptance criterion, the accepted-subset coverage gain should be interpreted as the behavior of the guarded routing policy, not as an independent quality metric.

---

# Reproducing the Experiments

## Environment

The notebooks are designed for **Google Colab**.

Recommended:

- GPU runtime for Longformer and local Mistral
- A **Tesla T4 or comparable GPU** for the final local E3 editor

Each notebook contains its required installation steps.

## Prerequisites

| Component | Requirement |
|---|---|
| AWS Bedrock experiments | AWS credentials with Bedrock model invocation access |
| Hosted Mistral experiments | Mistral API key |
| Local E3 refinement | Hugging Face + Colab GPU; no Mistral API key required |
| Python | `transformers`, `sentence-transformers`, `torch`, `nltk`, `rapidfuzz`, `rouge-score`, `bitsandbytes`, `accelerate` |

## Execution Order

```text
1. Baseline
   └── sigext/SIGEXT.ipynb
       → dataset
       → Longformer keyphrase scores
       → SigExt prompts
       → baseline predictions


2a. Extension 1 — independent branch
    └── extensions/01_hallucination_filter/
        → source-grounded verification
        → repaired/verified predictions
        → faithfulness metrics


2b. Extension 2 — independent branch
    └── extensions/02_three_layer_agentic_refinement/
        → LLM critic
        → enhancer
        → E2 refined predictions


3. Extension 3 — uses Mistral Extension-2 outputs
   └── extensions/03_semantic_feedback_refinement/
       → exact SigExt K=15 recovery
       → semantic-unit construction
       → SBERT coverage evaluation
       → PASS / PARTIAL / MISSING routing
       → local guarded refinement for MISSING cases
       → final E3 predictions
       → offline E2 vs. E3 evaluation
```

## Extension-3 Output Files

The final experiment produces:

```text
mistral_e3_semantic_coverage_batch.json
mistral_e3_refinement_test.json
mistral_e3_local_refinement_test.json
mistral_e3_conservative_test.json
mistral_e3_guarded_test.json
mistral_e3_full_guarded_checkpoint.json
mistral_e3_full_guarded_results.json
mistral_e3_final_predictions.json
mistral_e3_final_evaluation.json
```

The most important final artifacts are:

- `mistral_e3_full_guarded_results.json`
- `mistral_e3_final_predictions.json`
- `mistral_e3_final_evaluation.json`

---

# Project Structure

```text
SigExt/
├── sigext/
│   ├── src/
│   │   ├── prepare_data.py
│   │   ├── train_longformer_extractor_context.py
│   │   ├── inference_longformer_extractor.py
│   │   ├── zs_summarization.py
│   │   ├── prompts.py
│   │   └── bedrock_utils.py
│   ├── SIGEXT.ipynb
│   ├── sigext_new_samples_inference.ipynb
│   ├── README.md
│   └── LICENSE
│
├── extensions/
│   ├── 01_hallucination_filter/
│   │   ├── hallucination_filter_extension.ipynb
│   │   ├── datasets/
│   │   └── results/
│   │
│   ├── 02_three_layer_agentic_refinement/
│   │   ├── three_layer_agentic_refinement_extension.ipynb
│   │   ├── semantic_evaluator.ipynb
│   │   ├── datasets/
│   │   └── results/
│   │
│   └── 03_semantic_feedback_refinement/
│       └── # Extension-3 notebook and JSON experiment outputs
│
├── experiments/
│   └── # Baseline / Extension-2 experiment outputs
│
└── STUDY_GUIDE.md
```

> The exact files inside experiment/result directories depend on which model/backend runs have been executed and committed.

---

# Experimental Takeaways

The three extensions address different failure modes:

| Module | Main Question | Main Mechanism |
|---|---|---|
| **SigExt** | What source information should guide generation? | Longformer-ranked keyphrase injection |
| **Extension 1** | Is generated content supported by the source? | Retrieval + SBERT + NLI + conditional repair |
| **Extension 2** | Can an LLM critic identify and repair draft-level gaps? | LLM critic + LLM enhancer |
| **Extension 3** | Did the summary cover the salient source meaning? | Contextual semantic units + SBERT + guarded LLM refinement |

The main project-level lesson is that **salience, faithfulness, and semantic coverage are related but distinct objectives**. Improving one objective can introduce trade-offs with another, so robust summarization benefits from modular verification, selective refinement, and explicit evaluation of each failure mode.

---

# Citation

If you use the original SigExt method, cite:

```bibtex
@inproceedings{xu2024salient,
  title     = {Salient Information Prompting to Steer Content in Prompt-based Abstractive Summarization},
  author    = {Xu, Lei and Karim, Mohammed Asad and Dingliwal, Saket and Elangovan, Aparna},
  booktitle = {Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing: Industry Track},
  year      = {2024}
}
```

---

# License

The original SigExt code is licensed under the [Apache-2.0 License](sigext/LICENSE).
