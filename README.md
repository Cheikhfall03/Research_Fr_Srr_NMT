# Neural Machine Translation from French to the Low-Resource Serer Language

Code, configurations and results for the paper

> C. Fall, C. M. B. Dione, J. R. Nteupe, A. Ndione. **Neural Machine Translation from French to the Low-Resource Serer Language.** Accepted at CNRIA 2026, IEEE Xplore proceedings.

Serer is spoken by more than a million people in Senegal but has almost no machine translation resources. This work benchmarks seven French→Serer systems on a 28,892-pair parallel corpus, from a Transformer trained from scratch to fine-tuned NLLB-200, and checks what the automatic scores really mean.

## Results

Test set, beam search 5. Values are the ones reproduced for the revised manuscript; the originally submitted values are kept in [`Paper_code/paper_results.json`](Paper_code/paper_results.json) for traceability.

| ID | System | BLEU | chrF | BERTScore F1 |
|---|---|---:|---:|---:|
| A | NLLB, unadapted (Wolof proximity probe) | 0.24 | 14.33 | 0.797 |
| **B** | **NLLB-200 600M, full fine-tuning** | **21.11** | **41.36** | **0.882** |
| C | NLLB + LoRA | 17.93 | 38.72 | 0.876 |
| D | NLLB + LoRA + back-translation | 16.88 | 38.90 | 0.875 |
| E | OPUS-MT, full fine-tuning | 17.74 | – | 0.875 |
| F | Transformer from scratch | 12.04 | – | 0.863 |
| G | NLLB + LoRA with a native `srr_Latn` token | 19.59 | 41.28 | 0.882 |

How to read these numbers:

- NLLB-200 has no Serer language tag, so configurations A–D decode with the Wolof tag `wol_Latn` as a proxy; G adds a dedicated `srr_Latn` token instead.
- Configuration A is not a Serer translator. It measures how much BLEU can come from lexical overlap between Serer and Wolof, which calibrates the other scores.
- Differences between systems are tested with paired bootstrap resampling, and configurations C and D are run with several seeds (`Paper_code/results/`).
- An expert reviewed a small sample of outputs per system (single annotator). A larger blinded annotation is listed as future work.

## Models

The fine-tuned checkpoints are on the Hugging Face Hub:

| ID | Model |
|---|---|
| B | [Fallovski/french-serer-nllb-full-ft](https://huggingface.co/Fallovski/french-serer-nllb-full-ft) |
| C | [Fallovski/french-serer-nllb-lora](https://huggingface.co/Fallovski/french-serer-nllb-lora) |
| D | [Fallovski/french-serer-nllb-lora-backtranslation](https://huggingface.co/Fallovski/french-serer-nllb-lora-backtranslation) |
| E | [Fallovski/french-serer-opusmt-full-ft](https://huggingface.co/Fallovski/french-serer-opusmt-full-ft) |
| F | [Fallovski/french-serer-transformer-scratch](https://huggingface.co/Fallovski/french-serer-transformer-scratch) |
| G | [Fallovski/french-serer-nllb-lora-srr-token](https://huggingface.co/Fallovski/french-serer-nllb-lora-srr-token) |

## Reproduce

Everything lives in [`Paper_code/`](Paper_code/). Its [README](Paper_code/README.md) gives the environment, the training command for each configuration, evaluation, inference and the Hugging Face export.

```bash
cd Paper_code
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python prepare_data.py
python training/train_B_full.py
python evaluate_test.py --configs B
```

## Data

The parallel corpus (about 90% religious text and 10% educational glossaries, mostly in the Siin dialect) is **not** distributed here: its redistribution rights are not yet confirmed. The repository keeps the split sizes, SHA-256 fingerprints and statistics ([`Paper_code/data/dataset_manifest.json`](Paper_code/data/dataset_manifest.json), [`DATASET_CARD.md`](Paper_code/DATASET_CARD.md)). The raw corpus is available on request for research use. The monolingual Serer data used for back-translation can be rebuilt from the CC BY 4.0 Kallaama transcriptions with `build_kallaama_monolingual.py`.

## Citation

```bibtex
@inproceedings{fall2026serer,
  title     = {Neural Machine Translation from French to the Low-Resource Serer Language},
  author    = {Fall, C. and Dione, C. M. B. and Nteupe, J. R. and Ndione, A.},
  booktitle = {CNRIA 2026},
  year      = {2026},
  note      = {Accepted, IEEE Xplore proceedings}
}
```

## License

Code: MIT, see [`LICENSE`](LICENSE). The corpus is not covered by this license.

Contact: Cheikh Fall, cheikh.fall.0398@gmail.com, [cheikhfall03.github.io](https://cheikhfall03.github.io)
