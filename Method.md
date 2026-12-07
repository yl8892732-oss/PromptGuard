# Method

PromptGuard allocates visual attention according to the individual requirements in a text-to-video prompt. The method runs at inference time and uses the pretrained model's existing representations.

1. **Localize semantic units.** Parse the prompt once and map semantic units such as objects with attributes, actions, and relationships to text token spans. For each unit, compare block-averaged visual queries with its text keys. Normalize the resulting scores over all visual blocks to obtain a localization distribution.
2. **Reserve interactions under a fixed budget.** For `B` visual blocks and target density `rho`, select `K = floor(rho × B²)` visual block pairs. For each of the `M` semantic units, reserve up to `floor(alpha × K / M)` pairs ranked by the product of the unit's localization score and the pair's block attention importance. Merge overlapping selections and fill the remaining slots by block attention importance.
3. **Refresh on semantic drift.** After a short denoising warmup, cache the selected block pairs and localization distributions per layer and head. Reuse the pattern until the maximum cosine distance across units exceeds `delta` relative to the last refresh. On refresh, recompute the selection and update the cached distributions.

In CogVideoX-2B, the visual queries and text keys come from joint attention. Sparsity applies to visual-to-visual interactions in the positive classifier-free guidance branch. Text-query attention, video-to-text interactions, and the negative branch remain dense. The semantic quota protects attention allocation at the routing level. Generated videos still need evaluation to measure semantic fidelity.

The implementation lives in [semantics.py](promptguard/semantics.py), [core.py](promptguard/core.py), and [cogvideox.py](promptguard/cogvideox.py). The executor uses reference PyTorch operations. End-to-end runtime depends on the hardware and attention implementation.
