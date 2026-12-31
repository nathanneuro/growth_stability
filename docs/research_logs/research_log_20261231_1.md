# Research log 2026-12-31 #1: initial lit review

Question: can a ~1B LLM be grown to ~3B (depth, width, or looping) and keep a trained persona / behavioral tendencies through growth plus continued training?

Short answer from the literature: nobody has tested this directly. Growth papers measure loss and benchmarks; persona papers measure persistence through fine-tuning and post-training, not through architectural growth. The gap is real and the pieces needed to study it exist.

## A. Model growth (function-preserving expansion)

- HyperCloning (Samragh et al., Apple, arXiv 2409.12903). Function-preserving width expansion for decoder LMs (OPT, Pythia, OLMo 1B -> 2.9B). Exact logit match at init, 2.2-4x speedup to baseline accuracy. Important for us: they report an initial "catastrophic forgetting" dip right after training resumes, which recovers. Behavior is exactly preserved at t=0, so any persona loss happens during continued training, not at the growth step. Symmetry between cloned blocks decays during training; rank recovers.
- SCALE (Lee et al., Samsung SDS, arXiv 2511.03270). Width upscaling with frozen original weights and zero-init/frozen W_12 block, so the original function is preserved permanently (SCALE-Preserve), or partly trainable (SCALE-Adapt), or token-routed (SCALE-Route). Base model: Llama-3.2-1B, continual pretraining on Korean. Finds depth upscaling (LLaMA Pro style) causes abrupt representation drift and more forgetting than width upscaling. Training W_12 in attention forgets less than in FFN. Forgetting grows roughly exponentially as fewer lower layers are kept function-preserving.
- Mitigating Catastrophic Forgetting through Model Growth (Süalp & Rezaei, LMU, arXiv 2509.01213). Stacked-grown 7B (Du et al. 2024 StackLLM) vs scratch 7B under sequential fine-tuning. Grown model forgets less on reasoning and reading comprehension, but its social-bias score barely moves under fine-tuning while the scratch model's does. Read as: grown models may be more behaviorally "sticky," which cuts both ways. Small study, overfitting issues, one model pair.
- KITE / Step Scale Transformer (StepFun, arXiv 2609.27294). Grows a 34B MoE to 67B by adding a second tower that reads the first tower's KV. Loss jumps at conversion then recovers below scratch baselines at equal FLOPs. Not about behavior, but a recent example that growth mid-training can match/beat scratch.
- Other leads to read: Schur-Gated function-preserving expansion (arXiv 2612.29153), DAMG difficulty-aware growth (2612.30244), UpLoop looped-transformer upcycling (2610.41720), One Model Two Paths looped/single-pass (2610.33517), SPARKLING width-progressive (2602.02472), Net2Net (1511.05641), LLaMA Pro block expansion, Du et al. 2024 stacking (StackLLM).

## B. Persona persistence and representation

- Tracing Persona Vectors Through LLM Pretraining (Moskvoretskii et al., EPFL, arXiv 2605.13329). Persona vectors (evil, sycophantic, impolite, humorous) appear within ~0.22% of OLMo-3-7B pretraining. Vectors from early checkpoints still steer the fully post-trained model: directions persist and refine (cosine to final rises from ~0.3), they are not rebuilt. Directly reusable method for tracking a persona direction across the growth step: if d_model is unchanged (depth growth, FFN widening, looping), the 1B vector can be applied to the grown model as-is.
- Synthetic Persona Pretraining (Minder et al., EPFL, arXiv 2608.13482). Persona/value reflections inserted from token zero vs only at midtraining, at 1.7B and 3B. Token-zero persona is more robust (value alignment survives abliteration and continual training better than refusal behavior does). Continual training on a new domain degrades alignment for everyone; 5% replay largely restores it. Useful baseline for the replay ablation and evidence that "depth of installation" matters.
- Open Character Training (Maiya, Bartsch, Lambert, Hubinger, arXiv 2511.01689). Open pipeline: constitution -> DPO distillation -> introspective SFT (self-reflection + self-interaction) on Llama 3.1 8B, Qwen 2.5 7B, Gemma 3 4B with 11 personas. Revealed-preference Elo eval of traits, adversarial robustness classifier, no capability loss. Code and data released; a candidate imprinting pipeline and eval for the 1B stage.
- Persona Vectors (Chen et al., Anthropic, arXiv 2507.21509). Extraction/steering/monitoring method the above build on.
- Assistant Axis (arXiv 2601.10387). Structure of persona space and stabilizing the default persona.
- Two Timescales of Forgetting (arXiv 2611.33302): fast behavioral suppression vs slow representational drift during fine-tuning. Relevant to distinguishing "persona hidden" from "persona gone" after growth; pair with Spurious Forgetting (2501.13453, 2610.08718), which shows apparently forgotten behavior is often recoverable.
- Iterative Finetuning is Mostly Idempotent (2605.01130): self-replay does not amplify tendencies much; relevant to on-policy self-replay as a stabilizer.
- Also worth reading: Persona Cartography (2607.07916), Is Persona Generalization Predictable? (2611.12864), Behavioral Couplings (2610.23847), Persona Hierarchy Model (2610.09384).

## Implications for the design

1. Growth step itself is not the risk if it is function-preserving (HyperCloning, zero-init blocks, SCALE). The question is drift during post-growth training. Measure persona at t=0 (sanity: should be identical), then along the continued-training trajectory.
2. Width/FFN expansion and frozen-original schemes look most preserving in prior work; depth insertion least (SCALE vs LLaMA Pro). That is a testable prior, not a settled fact for behavior.
3. Separate suppression from erasure: after drift, check whether the 1B persona vector still steers the grown model and whether a few steps of re-imprinting recover it quickly.
4. Natural native comparator exists: Llama-3.2-1B and Llama-3.2-3B share tokenizer and family, and Qwen2.5 has 0.5B/1.5B/3B. A persona trained directly on the native 3B gives the "what would 3B-with-this-persona look like" reference.
5. Scale-matched budget: a grown 3B needs a proportionally larger continued-training budget before comparing it to a native 3B.

## Paper catalogue (local copies: none yet)

| arXiv | Title | Cited in |
|---|---|---|
| 2409.12903 | Scaling Smart: Accelerating LLM Pre-training with Small Model Initialization (HyperCloning) | this log |
| 2511.03270 | SCALE: Upscaled Continual Learning of LLMs | this log |
| 2509.01213 | Mitigating Catastrophic Forgetting in Continual Learning through Model Growth | this log |
| 2609.27294 | KITE: KV-Invariant Transformer Expansion | this log |
| 2605.13329 | Tracing Persona Vectors Through LLM Pretraining | this log |
| 2608.13482 | Synthetic Persona Pretraining: Alignment from Token Zero | this log |
| 2511.01689 | Open Character Training | this log |
| 2507.21509 | Persona Vectors | this log |
| 2601.10387 | The Assistant Axis | this log |
| 2611.33302 | Two Timescales of Forgetting in Fine-tuning | this log |
| 2501.13453 | Spurious Forgetting in Continual Learning of LMs | this log |
| 2610.08718 | When Forgetting is not Catastrophic | this log |
| 2605.01130 | Iterative Finetuning is Mostly Idempotent | this log |
| 2612.29153 | Schur-Gated Function-Preserving Network Expansion | to read |
| 2610.41720 | UpLoop: Looped Transformers via Upcycling | to read |
| 2610.33517 | One Model, Two Paths (looped vs single-pass) | to read |
| 2602.02472 | SPARKLING: width-progressive learning | to read |
| 1511.05641 | Net2Net | to read |
