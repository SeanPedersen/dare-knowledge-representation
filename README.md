# DREGA

**Decorrelated Representations with Energy-based Grouped Activations** is a training approach for more modular and robust neural knowledge representations. It groups dense activations into subvectors, penalizes correlations between them, and adds a model-specific relational objective. The vision experiments use a learned slot energy, and the language pretraining experiments use cosine losses on SwiGLU keys.

[Read the preprint online](https://seanpedersen.github.io/drega-knowledge-representation/) · [Preprint HTML source](preprint/drega_continual_editing_preprint.html)

## Results

- **CIFAR-10.** A ResNet-9 trained from scratch with spatial slots, decorrelation, and learned energy improves accuracy under the tested 10-step projected gradient attack at 4/255 from 1.8% to 10.3%, with similar clean accuracy. [CIFAR-10 report](results/exp_cifar10_v2_report.md)
- **Language editing.** In a single-seed study of a 94M Qwen2 trained on 200M tokens, selected recipes improve CounterFact edit success and reduce collateral drift over 500 AlphaEdit edits. Transfer to rephrased prompts depends on the recipe and benchmark. [FineWeb pilot report](results/exp_fineweb_scratch_pilot_report.md) · [Slot-count screen](results/exp_fineweb_slot_screen_report.md)
- **Post-training adaptation.** A separate study evaluates AlphaEdit and ENCORE on Llama-3-8B across three seeds. [Llama-3 adaptation report](results/exp_llama3_8b_alphaedit_sota_report.md)

## Repository

- [`src/kr/`](src/kr) contains training losses, adapters, and editing solvers.
- [`experiments/`](experiments) contains training and evaluation scripts.
- [`results/`](results) contains reports and evaluation artifacts.
- [`tests/`](tests) contains the test suite.
