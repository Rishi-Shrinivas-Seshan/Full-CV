# TOTAL Entity Labelling Upgrade

## Overview

This update improves the assignment of the `TOTAL` entity during SROIE dataset conversion.

The legacy implementation assigned the `TOTAL` label whenever an OCR row's normalized text exactly matched the ground-truth total. Consequently, multiple OCR occurrences of the same monetary value could all receive the `TOTAL` label, even when some occurrences represented item prices, subtotals, or other monetary values.

The updated implementation introduces a receipt-level selection strategy. It identifies a single OCR row corresponding to the ground-truth total using monetary-value matching and surrounding textual context. Only the selected row receives the `TOTAL` label.

## 1. Legacy implementation

Previously, TOTAL assignment used an exact normalized-text comparison:

```python
elif label == "total":
    if normalized_text == normalized_entity:
        return label
```

The existing `normalize_text()` function:
- Converts text to lowercase.
- Removes leading and trailing whitespace.
- Removes all internal whitespace.
- Removes commas and periods.

This approach worked when the ground-truth total appeared as an exact OCR row. However, it had two limitations:

- It did not account for different OCR representations of the same monetary value.
- If the same amount appeared multiple times on a receipt, every exact occurrence could be labelled `TOTAL`, regardless of its semantic role.

## 2. Updated implementation

The updated implementation separates TOTAL identification from token-level label assignment.

Instead of independently matching each OCR row against the ground truth, it first selects one OCR occurrence for the receipt. The selected index is subsequently used during label assignment.

### 2.1 Monetary amount extraction

`extract_amount()` extracts the first monetary amount from a value and converts it into a `Decimal` quantized to two decimal places.

For example, amounts containing thousands separators are normalized before conversion.

Using `Decimal` avoids relying on floating-point comparisons when matching monetary values.

If the amount cannot be extracted or parsed, the function returns `None`.

### 2.2 Standalone amount recognition

`_STANDALONE_AMOUNT_RE` defines accepted formats for standalone monetary rows.

It supports:
- Optional `RM`, `MYR`, or `$` currency prefixes.
- Optional positive or negative signs.
- Integers and comma-separated thousands.
- Amounts with one or two decimal places.
- Optional `RM`, `MYR`, or `DH` suffixes.

This provides a stricter recognition mechanism for standalone amounts, reducing the likelihood of treating arbitrary numeric OCR rows as total candidates.

### 2.3 Positive and negative contextual cues

Two groups of textual cues are introduced to help distinguish the payable total from other monetary values.

**Positive total cues**

Examples include:
- `grand total`
- `total payable`
- `amount payable`
- `amount due`
- `amount to be paid`
- `nett total`
- `net total`
- `total amount`
- `total sales`

A standalone `TOTAL` or `TOTAL:` label is also recognized as a positive cue.

**Negative total cues**

Examples include:
- `subtotal`, `sub-total`, and `sub total`
- `total tax`
- `total qty` and `total quantity`
- `gst summary` and `tax summary`
- `taxable amount`
- `unit price`
- `cash received`
- `amount tendered`
- `change`
- `rounding`
- `discount`
- `saving`
- `paid by`

Negative cues take precedence: a row containing a negative cue is not treated as a positive total line.

### 2.4 Positive total-line recognition

`is_positive_total_line()` determines whether an OCR row explicitly indicates a payable or final total.

It:
1. Converts the row to case-folded text.
2. Rejects the row if it contains any negative total cue.
3. Checks for positive total cues.
4. Recognizes a trailing standalone `TOTAL` or `TOTAL:` label.

This function provides contextual evidence for identifying the correct monetary occurrence.

### 2.5 Context-based candidate scoring

`score_total_candidate()` scores an OCR row using its surrounding context.

The scoring window includes:
- The candidate row itself.
- Up to three preceding OCR rows.

The implementation looks backwards because receipt labels normally precede their corresponding amounts. Looking ahead could incorrectly associate an item price with a later `TOTAL` label.

Positive total cues increase the score, while negative cues decrease it.

The contribution of each cue is weighted by its distance from the candidate row. Closer contextual evidence receives a higher weight.

### 2.6 Receipt-level TOTAL occurrence selection

`select_total_index()` is the central addition.

It accepts the receipt's OCR text rows and the ground-truth total, then returns the index of the selected OCR row. If no suitable occurrence is found, it returns `None`.

If the ground-truth total is supplied as a list, the implementation uses the first non-empty value.

The selection process consists of two stages.

#### Stage 1: Contextual candidate selection

The function first identifies candidate rows that satisfy either of these conditions:

1. The normalized OCR row exactly matches the normalized ground-truth total.
2. The OCR row contains a positive total cue and its extracted monetary amount exactly matches the ground-truth amount.

If contextual candidates exist, the function selects the candidate with the highest context score.

If multiple candidates have the same score, the later OCR occurrence is preferred through the index-based tie-breaker.

#### Stage 2: Conservative amount-based fallback

If Stage 1 does not identify any candidates, the function performs a fallback search.

A fallback candidate must satisfy all of the following:

1. Its extracted monetary amount matches the ground-truth amount.
2. Its OCR row does not contain any negative total cue.
3. The exact monetary amount appears at the end of the OCR row.
4. The amount has two decimal places, with an optional `RM`, `MYR`, or `DH` suffix.

This allows recovery when the surrounding total label is corrupted or unrecognized by OCR, while avoiding rows explicitly associated with non-total amounts.

If multiple fallback candidates remain, the same contextual score and later-index tie-breaker are applied.

If no candidate satisfies the fallback conditions, the function returns `None`.

## 3. Integration into token-level label assignment

The selection is performed once per receipt inside `prepare_dataset()`:

```python
selected_total_index = select_total_index(
    texts,
    entities.get("total", "")
)
```

The selected index is then passed to `assign_label()` for every OCR row.

The TOTAL assignment logic becomes:

```python
elif label == "total":
    if index == selected_total_index:
        return label
```

This ensures that only the selected OCR occurrence receives the `TOTAL` label.

All other occurrences of the same monetary value remain `OTHER`, unless they independently match another entity category.

If no suitable candidate is found, `selected_total_index` is `None`, and no OCR row receives the `TOTAL` label for that receipt.

## 4. Behavioural change

| Scenario | Legacy implementation | Updated implementation |
|---|---|---|
| Exact GT amount appears once | Labels the matching row | Selects and labels the matching row |
| Exact GT amount appears multiple times | May label every matching occurrence | Selects one occurrence using context |
| Amount appears alongside a positive total cue | Requires exact normalized text match | Can match using the extracted monetary amount |
| Total label is OCR-corrupted | May fail to match | Can use the amount-based fallback |
| Amount is associated with a negative cue | May label it if it exactly matches GT | Rejects it as a candidate |
| No suitable occurrence is found | No exact match means no TOTAL label | Returns `None`; no TOTAL label is assigned |

## 5. Scope of this update

The intended change is limited to `TOTAL` entity identification and assignment.

The following components retain their existing implementation from the supplied legacy script:
- ADDRESS matching
- COMPANY matching
- DATE matching
- Default matching for other entity types
- OCR annotation loading
- Bounding-box conversion
- TSV generation
- Image copying
- Train and test directory configuration

No changes to the downstream LayoutLM training or inference pipeline are required specifically for this TOTAL labelling update.

**Implementation note:** The updated script also removes the legacy validation checks for `rec_texts` and `rec_boxes` types and matching lengths. Those checks are unrelated to TOTAL selection and should be restored if this commit is intended to isolate the TOTAL upgrade.

## 6. Design rationale

The central design decision is to treat TOTAL identification as a receipt-level selection problem rather than independent row-level exact matching.

A monetary value can occur multiple times on the same receipt, but only one occurrence should represent the payable total. Combining ground-truth amount matching, positive and negative textual cues, nearby OCR context, and a conservative fallback provides a more selective labelling strategy.

The implementation deliberately favours identifying one semantically plausible occurrence over assigning the `TOTAL` label to every matching monetary value.