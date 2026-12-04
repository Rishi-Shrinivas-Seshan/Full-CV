# V2-T: Weighted Loss Training for LayoutLM

## 1. Overview

This version introduces **class-weighted token-level Cross Entropy loss** into the existing LayoutLM training pipeline.

The primary motivation was to improve the model's ability to identify the `TOTAL` entity in receipt documents, particularly when multiple monetary values appear within the same receipt.

Rather than changing the dataset annotations, introducing synthetic training samples, or acquiring additional receipts, the intervention increases the contribution of existing TOTAL-labelled tokens to the training objective.

The implementation retains the Hugging Face `Trainer` API and introduces a custom Trainer subclass that overrides `compute_loss()`.

### Summary of the intervention

| Component | Implementation |
|---|---|
| Model | Existing LayoutLM architecture |
| Training framework | Hugging Face Trainer |
| Loss function | Weighted Cross Entropy |
| TOTAL token weight | 2.0 |
| Other token weights | 1.0 |
| Ignored labels | -100 |
| Validation weighting | Uniform (1.0) |
| Training loop | Hugging Face Trainer with custom loss |

The intention was to introduce a modest, controlled intervention without unnecessarily changing the rest of the training architecture.

---

## 2. Motivation: Why introduce weighted loss?

### 2.1 The original TOTAL extraction problem

The SROIE dataset contains receipts with multiple monetary values.

A receipt can contain:

- Individual item prices
- Subtotals
- Tax amounts
- Discounts
- Cash received
- Change
- The actual payable total

Although these values may have similar visual and numerical characteristics, only one occurrence represents the semantic `TOTAL` entity.

The model therefore needs to learn more than monetary-number recognition. It needs to distinguish the actual payable amount from competing monetary values using textual and spatial context.

Our earlier annotation refactor addressed this at the dataset level.

Instead of labelling every exact occurrence of the ground-truth amount as TOTAL, the refactored selector identifies one occurrence using receipt context.

This produces cleaner supervision, but it also reduces the number of TOTAL-labelled tokens available during training.

### 2.2 The resulting class imbalance

The TOTAL entity is significantly underrepresented compared with OTHER.

This is particularly relevant because the model must learn to distinguish TOTAL from OTHER even when both contain visually similar monetary values.

We had already investigated the model's failures using row-level prediction diagnostics.

The diagnostics showed that some correctly selected GT total occurrences were competing closely with OTHER in prediction scores.

In certain cases, the correct occurrence was the runner-up rather than the winning prediction.

This suggested that the model was not necessarily incapable of recognising the correct occurrence. Instead, the learned decision boundary sometimes favoured OTHER.

### 2.3 Why not acquire more training data?

Additional original receipts would provide genuinely new visual and contextual information.

However, acquiring more annotated receipts was not feasible.

Cropping existing receipts was also considered unsuitable because it could remove important contextual information, particularly company details near the top of the receipt. Receipt rotation and skew introduced further complications.

We therefore explored an alternative:

**Increase the learning importance of existing TOTAL annotations without changing the underlying training examples.**

This led to weighted loss.

---

## 3. Why weighted loss instead of duplicating annotations?

There are two conceptually different approaches to increasing the influence of an underrepresented class.

### Approach A: Increase training information

This involves introducing additional independent examples or annotations.

Examples include:
- Acquiring more receipts.
- Annotating additional genuine occurrences.
- Introducing carefully designed data augmentation.

These approaches potentially increase the diversity of information available to the model.

### Approach B: Increase training weight

This retains the existing training examples but changes how much each example contributes to the optimisation objective.

For this implementation, we chose Approach B.

We did not create additional receipts or duplicate the TOTAL rows in the TSV files.

Instead, every existing TOTAL-labelled token receives a larger contribution to the loss.

This distinction is important:

**Loss weighting does not create new information. It changes the relative importance of the information already present.**

---

## 4. Implementation: Weighted Cross Entropy

### 4.1 Original training objective

The ordinary token-level Cross Entropy objective treats every valid training token equally.

For a token with ground-truth class \(y_i\) and predicted probability distribution \(p_i\):

\[
L_i = -\log(p_{i,y_i})
\]

The overall loss is the mean across valid tokens.

Consequently, a large number of OTHER tokens can dominate the aggregate training objective.

### 4.2 Weighted training objective

We introduced a token-specific weight:

\[
w_i =
\begin{cases}
2.0 & \text{if } y_i = TOTAL\\
1.0 & \text{otherwise}
\end{cases}
\]

The weighted loss is:

\[
L =
\frac{
\sum_{i \in V} w_i L_i
}{
\sum_{i \in V} w_i
}
\]

Where:

- \(V\) represents valid tokens.
- \(L_i\) is the Cross Entropy loss for token \(i\).
- \(w_i\) is the corresponding token weight.

Tokens with label `-100` are excluded from the loss, as in the original token-classification training setup.

### 4.3 Why normalise by the sum of weights?

Instead of simply multiplying the original loss by the class weight, we divide by the sum of valid token weights.

This ensures that the loss remains a weighted average.

Without this normalisation, increasing the class weights would also change the overall scale of the loss, potentially affecting gradient magnitudes and making optimisation behaviour harder to compare.

The chosen formulation changes the relative contribution of classes rather than arbitrarily scaling the entire objective.

### 4.4 Why use a weight of 2.0?

We deliberately started with modest uniform weighting.

A weight of 2.0 means that a TOTAL-labelled token contributes twice as much as an ordinary token to the weighted loss numerator.

All other classes retain their original weight.

This was intended as a controlled first experiment, not an attempt to aggressively compensate for class imbalance.

The weighting is applied consistently to every TOTAL-labelled token rather than being restricted to particular receipts or specific monetary amounts.

---

## 5. Custom Trainer implementation

The existing pipeline already used the Hugging Face `Trainer` API.

Replacing the entire training loop with a manually implemented PyTorch loop would have introduced unnecessary complexity.

Instead, we retained Trainer and introduced a subclass overriding `compute_loss()`.

Conceptually, the custom implementation performs the following operations:

1. Receives the batch from the Trainer.
2. Removes the auxiliary `token_weights` field before passing inputs to LayoutLM.
3. Runs the model forward pass.
4. Retrieves token-level logits.
5. Calculates unreduced Cross Entropy for individual tokens.
6. Applies the corresponding token weights.
7. Excludes ignored tokens (`-100`).
8. Normalises the weighted loss by the sum of valid weights.
9. Returns the loss to the Hugging Face training machinery.

The important implementation detail is that Cross Entropy must be calculated with `reduction="none"`.

This produces an individual loss for each token, allowing the corresponding weight to be applied before aggregation.

The implementation also accommodates the `num_items_in_batch` argument in the `compute_loss()` signature.

### Why not use the standard Trainer loss?

The default token-classification loss does not automatically know which individual tokens should receive additional importance.

We therefore needed control over the loss calculation itself.

Overriding `compute_loss()` provided that control while retaining the Trainer's existing functionality, including optimisation, scheduling, checkpointing, evaluation and logging.

---

## 6. Pipeline modifications

Introducing token weights required changes beyond `train.py`.

The weights needed to originate from the original document annotations, survive document chunking, remain aligned with their corresponding token labels, and reach the custom loss function.

The following pipeline components were therefore modified.

### 6.1 chunking.py

**Responsibility: Generate and propagate token weights during chunking.**

The chunking stage is important because the original documents can exceed LayoutLM's maximum sequence length.

The pipeline divides documents into smaller chunks before training.

Token weights therefore need to follow the same indexing and slicing operations as their corresponding labels.

The modifications introduced:

- Generation of token weights from the token-level labels.
- Assignment of weight 2.0 to TOTAL-labelled tokens.
- Assignment of weight 1.0 to all other valid tokens.
- Preservation of alignment between token IDs, bounding boxes, labels and token weights.
- Propagation of the weights into the resulting chunks.

This ensures that chunking does not break the association between a token and its intended training weight.

The weighting is applied at token level, not document level.

### 6.2 dataset.py

**Responsibility: Preserve token weights in the training dataset.**

The dataset preparation stage was modified to accommodate the additional `token_weights` field.

The implementation preserves the existing dataset structure while allowing the optional weighting information to be carried through.

This was important for backward compatibility.

The existing dataset preparation functionality should not become dependent on weighted training when the additional field is not supplied.

In other words, the pipeline should remain capable of handling the original unweighted dataset representation.

### 6.3 train.py

**Responsibility: Connect token weights to the training process.**

The training script received several modifications.

**A. Pass the TOTAL label ID into chunking**

The training script supplies the relevant label ID and TOTAL weight to the chunking stage.

This avoids hardcoding class-specific label IDs in multiple unrelated locations.

**B. Modify the data collator**

The original collator handled the normal model inputs.

We wrapped the collator to additionally collect and stack `token_weights` into a batch tensor.

This is necessary because the custom loss function operates on batched token weights.

**C. Introduce the custom Trainer**

The standard Trainer instance was replaced with the custom weighted Trainer subclass.

The remainder of the training architecture continues to use Hugging Face Trainer.

**D. Preserve auxiliary inputs**

`remove_unused_columns=False` is required so that the auxiliary `token_weights` field is not discarded before reaching the custom Trainer.

The custom loss implementation then removes this field before calling LayoutLM, because it is not a model input.

### 6.4 Validation behaviour

An important design decision was to avoid applying the training intervention to validation.

During validation, token weights are reset to 1.0.

This means validation continues to measure performance under the ordinary token-classification objective.

The purpose is to ensure that improvements are evaluated using the same unweighted evaluation conditions rather than benefiting from the additional training weights.

The weighting intervention is therefore restricted to training.

---

## 7. Transformers compatibility

The environment used for this refactor:

```bash
python -c "import transformers; print(transformers.__version__)"
```

Output:

```text
5.3.0
```

The custom Trainer implementation accommodates the relevant Transformers 5.3.0 `compute_loss()` interface.

In particular:

- The custom method accepts `num_items_in_batch=None`.
- The auxiliary token-weight field is removed before model invocation.
- `model_accepts_loss_kwargs=False` is configured to prevent the Trainer from assuming that the model itself accepts the additional loss-related arguments.

These details matter when revisiting or upgrading the implementation.

If the Transformers version changes, check the Trainer's `compute_loss()` signature and its handling of loss-related keyword arguments before assuming the existing override remains compatible.

---

## 8. Experimental results

The original V2-T checkpoint was trained without the additional loss weighting.

The updated experiment introduced TOTAL weight 2.0 while retaining the same underlying dataset annotations.

### 8.1 Overall evaluation results

| Metric | Original V2-T (Epoch 4) | Weighted (Epoch 4) |
|---|---:|---:|
| Eval loss | 0.1267 | 0.1040 |
| Precision | 0.8036 | 0.8132 |
| Recall | 0.8571 | 0.8705 |
| F1 | 0.8295 | 0.8408 |
| Accuracy | 0.9701 | 0.9741 |

The weighted experiment achieved a higher evaluation F1 at epoch 4.

The weighted experiment continued to epoch 5, where its evaluation F1 was 0.8330.

Epoch 4 therefore remained the best-performing checkpoint based on evaluation F1.

### 8.2 Class-wise TEST results

| Entity | Metric | Original V2-T | Weighted |
|---|---|---:|---:|
| OTHER | F1 | 0.9755 | 0.9785 |
| COMPANY | F1 | 0.8299 | 0.8705 |
| ADDRESS | F1 | 0.9127 | 0.9072 |
| DATE | F1 | 0.9498 | 0.9602 |
| TOTAL | F1 | 0.7731 | 0.8020 |

### 8.3 TOTAL-specific improvement

| Metric | Original V2-T | Weighted |
|---|---:|---:|
| Precision | 0.7301 | 0.7468 |
| Recall | 0.8213 | 0.8660 |
| F1 | 0.7731 | 0.8020 |
| Support | 1,209 | 1,209 |

The TOTAL entity showed improvement across all three classification metrics.

In particular, recall increased from 82.13% to 86.60%.

This is consistent with the original motivation: increasing the relative importance of TOTAL-labelled tokens helped the model identify more genuine TOTAL tokens.

Precision also improved, suggesting that the improvement was not achieved simply by predicting TOTAL more aggressively.

### 8.4 Training-set results

| Entity | Metric | Original V2-T | Weighted |
|---|---|---:|---:|
| OTHER | F1 | 0.9764 | 0.9800 |
| COMPANY | F1 | 0.8078 | 0.8428 |
| ADDRESS | F1 | 0.9337 | 0.9360 |
| DATE | F1 | 0.9623 | 0.9719 |
| TOTAL | F1 | 0.7327 | 0.7733 |

The improvements were not limited to the validation set. The test classification report also showed improved TOTAL performance.

---

## 9. Important observations and limitations

### 9.1 No additional annotation information was introduced

The original TSV annotations remained unchanged.

The class statistics were identical before and after the weighted-loss refactor.

Consequently, the improvement cannot be attributed to additional TOTAL-labelled training examples or altered dataset selection.

The intervention changed the loss contribution of existing tokens.

### 9.2 Weighting does not guarantee better generalisation

A larger TOTAL weight does not automatically mean that the model will identify every correct occurrence.

The model still has to learn the visual, textual and spatial relationships present in the training data.

Weighting changes the optimisation objective, not the underlying information available to the model.

### 9.3 Monitor the other entities

Although TOTAL was the primary motivation, the intervention affects the overall optimisation process.

ADDRESS, COMPANY, DATE and OTHER must therefore continue to be monitored.

In this experiment, ADDRESS F1 decreased slightly on the test set, while the other reported entities improved.

This is why class-wise evaluation is more informative than relying exclusively on aggregate F1.

### 9.4 Do not confuse token classification with field extraction

The reported precision, recall and F1 are token-classification metrics.

They do not directly establish the accuracy of final receipt-level key-value extraction.

A model can correctly identify the semantic TOTAL row while still encountering OCR transcription errors or downstream aggregation issues.

Receipt-level entity comparison should therefore remain a separate evaluation stage.

---

## 10. Reproducing the experiment

Before training:

1. Verify that the intended dataset annotations are being loaded.
2. Verify that `chunking.py` generates the expected token weights.
3. Verify that the dataset preserves `token_weights`.
4. Verify that the collator stacks weights correctly.
5. Verify that the custom Trainer removes `token_weights` before model invocation.
6. Verify that ignored tokens (`-100`) do not contribute to the weighted loss.
7. Verify that validation uses uniform weights.

The training configuration should retain:

```text
TOTAL weight: 2.0
All other valid token weights: 1.0
Ignored labels: -100
```

After training:

- Compare evaluation metrics across epochs.
- Select the best checkpoint using the established evaluation criterion.
- Generate the training and test classification reports.
- Compare per-class precision, recall and F1.
- Run the existing receipt-level entity comparison evaluation.

---

## 11. Final engineering decision

The weighted-loss refactor was introduced to address a specific limitation in the original training objective: the relatively weak contribution of the underrepresented TOTAL entity.

Rather than changing the annotation pipeline or introducing synthetic training information, we retained the existing dataset and modified the optimisation objective.

The implementation required coordinated changes to:

- `chunking.py`
- `dataset.py`
- `train.py`

The existing Hugging Face Trainer architecture was retained through a custom `compute_loss()` implementation.

The initial experiment used a modest TOTAL weight of 2.0, leaving every other valid token at weight 1.0.

The resulting experiment improved test TOTAL F1 from **0.7731 to 0.8020**, with recall improving from **0.8213 to 0.8660**.

The best overall evaluation F1 also increased from **0.8295 to 0.8408** at epoch 4.

**Conclusion:** Weighted loss was a relatively small architectural intervention with measurable improvements in the intended entity. It preserved the existing dataset, annotation strategy, model architecture and Hugging Face training workflow while providing finer control over the contribution of individual training tokens.

The weight of 2.0 should be treated as the experimentally evaluated configuration, not a universally optimal value.