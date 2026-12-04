# SROIE Dataset Conversion – Consolidated Entity Labelling Upgrades

## Overview

This update consolidates the DATE, COMPANY and TOTAL entity-labelling improvements into a single SROIE dataset conversion pipeline.

The legacy conversion script relied primarily on normalized text matching to assign entity labels to OCR rows. Although this worked for straightforward cases, it had limitations when dealing with different representations of dates, OCR errors in company names, and repeated monetary values within the same receipt.

The updated implementation introduces entity-specific matching and selection strategies to address these limitations.

The three principal upgrades are:

1. **DATE:** Calendar-date extraction and equivalence matching across different OCR and ground-truth representations.
2. **COMPANY:** Conditional fuzzy matching, multi-row recovery and validation of assigned company labels.
3. **TOTAL:** Receipt-level selection of a single ground-truth total occurrence using monetary-value matching and surrounding context.

The resulting converted dataset is subsequently used with the refactored LayoutLM training pipeline, which incorporates weighted loss for the TOTAL entity.

---

## 1. DATE Entity Upgrade

### 1.1 Limitation of the legacy implementation

The legacy DATE implementation used normalized substring matching:

```python
elif label == "date":
    if normalized_entity in normalized_text:
        return label
```

This required the normalized ground-truth date to appear within the normalized OCR row.

However, the same calendar date can be represented in different formats. For example, a ground-truth date and its OCR representation may use different separators or date formats while referring to the same day.

### 1.2 Date pattern recognition

The updated implementation introduces `DATE_PATTERNS` to recognise four groups of date representations:

- Compact year-month-day format, such as `20180304`.
- Year-first numeric formats, such as `2018-04-06` and `2018/04/06`.
- Day-first numeric formats, including mixed separators and whitespace.
- Day followed by an English month name and year, such as `21 March, 2018`.

### 1.3 Date extraction and validation

The new `extract_dates()` function:

1. Searches the input text using the defined date patterns.
2. Identifies the appropriate parsing format for each matched representation.
3. Uses `datetime.strptime()` to validate and parse the date.
4. Returns a set of unique Python `date` objects.

Invalid calendar dates are rejected during parsing.

For numeric dates, the implementation interprets year-first formats separately from day-first formats. Day-first formats support both two-digit and four-digit years.

### 1.4 Updated DATE assignment

The original normalized substring comparison is retained as the first matching condition.

If that comparison fails, the implementation extracts dates from both the ground-truth entity and the OCR row. The OCR row receives the DATE label when both extracted date sets contain at least one common date.

This allows equivalent calendar dates to match even when their textual representations differ.

---

## 2. COMPANY Entity Upgrade

### 2.1 Limitations of the legacy implementation

The legacy COMPANY implementation supported:
- Exact normalized substring matching within an OCR row.
- Exact concatenation of selected neighbouring OCR rows when the current row was already identified as part of the ground-truth company name.

The multi-row matching logic considered five configurations:

- `(i-1, i)`
- `(i, i+1)`
- `(i-2, i-1, i)`
- `(i-1, i, i+1)`
- `(i, i+1, i+2)`

However, these combinations required exact matches. OCR character-level errors could therefore prevent a company name from being recovered.

### 2.2 Company-specific normalization

`normalize_company_text()` is introduced to normalize company names independently of the existing `normalize_text()` function.

It:
- Converts characters to lowercase.
- Retains only alphanumeric characters.
- Removes whitespace and punctuation.

This provides a consistent representation for fuzzy company-name comparisons.

### 2.3 Partial matching and character-span identification

`best_partial_match_span()` uses `SequenceMatcher` to calculate character-level similarity and identify the best matching span.

Its behaviour depends on the relative lengths of the OCR candidate and ground-truth company name:

- When the candidate is shorter than or equal to the ground truth, the complete candidate is compared against the complete ground-truth entity.
- When the candidate is longer, substrings approximately equal in length to the ground-truth entity are evaluated.

The function returns both the similarity score and the corresponding character span.

This avoids artificially high similarity scores caused by comparing short OCR fragments against arbitrary substrings of the ground-truth company name.

### 2.4 Multi-row fuzzy recovery

`company_row_matches_entity()` determines whether an OCR row belongs to the ground-truth company entity.

It supports:
- Exact company-name containment within an individual OCR row.
- Character-level OCR errors.
- Company names fragmented across up to four adjacent OCR rows.
- Additional text before or after the company name.

For multi-row matching, the function constructs contiguous OCR windows containing the current row and evaluates their similarity against the ground-truth company name.

The implementation:
- Ignores candidate windows shorter than five characters.
- Rejects suffix-only candidates such as `sdn`, `bhd`, `sdnbhd` and `berhad`.
- Requires a similarity score of at least `0.72`.
- Determines the character span corresponding to the current OCR row within the concatenated candidate.
- Requires that the current row overlap the best-matching company span.

The overlap requirement prevents an adjacent registration-number or unrelated OCR row from being labelled COMPANY merely because it belongs to a window containing a matching company name.

### 2.5 Conditional document-level fuzzy recovery

Fuzzy matching is deliberately not applied indiscriminately to every document.

The updated `prepare_dataset()` implements a two-stage strategy.

**Stage 1 – Legacy matching**

The original strict COMPANY matching logic is executed across all OCR rows.

This preserves the existing exact-match behaviour and avoids expanding already identified company labels through fuzzy matching.

**Stage 2 – Conditional fuzzy recovery**

The implementation checks whether Stage 1 assigned at least one COMPANY label.

- If a legacy COMPANY label exists, fuzzy recovery is skipped for that receipt.
- If no legacy COMPANY label exists, fuzzy recovery is attempted on rows currently labelled `OTHER`.

Only matching `OTHER` rows are relabelled as COMPANY. Rows already assigned to another entity are not overwritten.

This makes fuzzy recovery a document-level fallback rather than an additional matching condition applied to every OCR row.

### 2.6 Final COMPANY label validation

Before writing the converted TSV, every row labelled COMPANY is passed through `is_company_row_fragment()`.

The validation function supports:
- Exact containment in either direction.
- Partial-span similarity using a threshold of `0.78`.
- Fuzzy comparisons against similarly sized ground-truth company-name fragments, using a threshold of `0.86`.
- A minimum OCR fragment length of five characters.

Rows that fail validation are downgraded to `OTHER`.

Consequently, final COMPANY labels are subject to validation even when they originate from the legacy strict matching stage.

---

## 3. TOTAL Entity Upgrade

### 3.1 Limitation of the legacy implementation

The legacy TOTAL implementation used exact normalized-text equality:

```python
elif label == "total":
    if normalized_text == normalized_entity:
        return label
```

This could assign the TOTAL label to multiple OCR rows when the same monetary amount appeared more than once on a receipt.

For example, a monetary value might occur as an item price, subtotal or final payable amount. Exact text matching alone cannot distinguish these occurrences.

### 3.2 Monetary amount extraction

`extract_amount()` extracts a monetary amount and converts it into a `Decimal` value quantized to two decimal places.

This allows equivalent monetary representations to be compared numerically rather than relying exclusively on their textual formatting.

### 3.3 Standalone amount recognition

`_STANDALONE_AMOUNT_RE` defines accepted formats for standalone monetary rows.

It supports:
- Optional `RM`, `MYR` and `$` prefixes.
- Optional positive or negative signs.
- Integers and comma-separated thousands.
- One- or two-decimal-place amounts.
- Optional `RM`, `MYR` and `DH` suffixes.

### 3.4 Positive and negative contextual cues

Two groups of textual cues are used to distinguish final totals from other monetary values.

**Positive cues** include:
- `grand total`
- `total incl`
- `total inclusive`
- `total payable`
- `amount payable`
- `amount due`
- `amount to be paid`
- `nett total`
- `net total`
- `total amount`
- `total sales`

A trailing standalone `TOTAL` or `TOTAL:` label is also recognised.

**Negative cues** include:
- `subtotal`, `sub-total` and `sub total`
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

Negative cues take precedence over positive cues when determining whether a line explicitly indicates a payable total.

### 3.5 Context-based candidate scoring

`score_total_candidate()` evaluates the OCR context surrounding a candidate row.

The scoring window includes the candidate itself and up to three preceding OCR rows.

This backward-looking window reflects the typical reading order of receipts, where labels generally precede their corresponding amounts.

Positive total cues increase the candidate's score, while negative cues reduce it.

The contribution of each cue is weighted according to its distance from the candidate row.

### 3.6 Receipt-level occurrence selection

`select_total_index()` performs the actual selection of the OCR row corresponding to the ground-truth total.

It returns one selected OCR index or `None` if no suitable occurrence can be identified.

The selection process has two stages.

**Stage 1 – Contextual candidate selection**

Candidate rows are identified when either:
- Their normalized text exactly matches the normalized ground-truth total.
- They contain a positive total cue and their extracted monetary amount matches the ground-truth amount.

If multiple candidates are identified, the one with the highest contextual score is selected. The later OCR index is used as a deterministic tie-breaker.

**Stage 2 – Conservative amount-based fallback**

If Stage 1 finds no candidates, the implementation searches for rows satisfying the following conditions:

- Their extracted amount matches the ground-truth amount.
- They do not contain any negative total cue.
- The exact monetary amount appears at the end of the OCR row.
- The amount has two decimal places, optionally followed by an accepted currency suffix.

This provides a fallback when the total label is corrupted or unrecognised by OCR.

If multiple fallback candidates remain, contextual scoring and the later-index tie-breaker are applied.

If no candidate satisfies the fallback conditions, the function returns `None`.

### 3.7 Single-occurrence TOTAL assignment

The selected index is computed once per receipt inside `prepare_dataset()`:

```python
selected_total_index = select_total_index(
    texts,
    entities.get("total", "")
)
```

It is then passed to `assign_label()` for every OCR row.

The TOTAL assignment condition is based on index equality:

```python
elif label == "total":
    if index == selected_total_index:
        return label
```

This ensures that only the selected OCR occurrence receives the TOTAL label.

Other occurrences of the same monetary amount are not automatically labelled TOTAL.

If no suitable occurrence is found, no OCR row receives the TOTAL label for that receipt.

---

## 4. Consolidated Entity Labelling Behaviour

| Entity | Legacy behaviour | Updated behaviour |
|---|---|---|
| ADDRESS | Normalized substring matching | Retained |
| COMPANY | Exact matching and selected exact multi-row combinations | Conditional fuzzy recovery, multi-row matching and final validation |
| DATE | Normalized substring matching | Retained as first condition, followed by parsed calendar-date equivalence |
| TOTAL | Exact normalized-text equality; potentially multiple matching rows | Single receipt-level occurrence selected using monetary matching and contextual scoring |
| Other entities | Exact normalized-text equality | Retained |

The changes are entity-specific. The existing ADDRESS and default entity-matching logic are preserved.

---

## 5. Dataset Conversion and Output

The overall conversion workflow remains unchanged.

For each receipt, the script:

1. Loads the ground-truth entity JSON.
2. Loads the corresponding PaddleOCR annotations.
3. Reads the OCR text rows and bounding boxes.
4. Selects the TOTAL occurrence once per receipt.
5. Performs strict COMPANY matching and conditional fuzzy recovery.
6. Assigns labels to the OCR rows using the updated entity-specific logic.
7. Validates COMPANY labels before writing the TSV.
8. Converts PaddleOCR bounding boxes from `[x1, y1, x2, y2]` into the existing eight-coordinate polygon representation.
9. Writes the resulting coordinates, OCR text and entity label to the TSV.
10. Copies the corresponding receipt image into the output dataset directory.

The existing train/test directory configuration and TSV structure are retained.

The script also retains validation checks for the OCR text and bounding-box lists, including a check that their lengths match.

---

## 6. Downstream LayoutLM Training Integration

The converted dataset generated using this consolidated labelling logic is run through the refactored LayoutLM training pipeline.

The downstream pipeline accommodates the weighted loss introduced for the TOTAL entity.

This is particularly relevant because the updated converter deliberately selects only one TOTAL occurrence per receipt, rather than labelling every matching monetary value.

The weighted-loss training intervention is implemented in the training pipeline, not in this conversion script.

The two components therefore serve distinct purposes:

**Dataset conversion**
- Produces more selective and context-aware entity labels.
- Identifies one appropriate TOTAL occurrence per receipt.
- Improves DATE and COMPANY label assignment.

**LayoutLM training**
- Consumes the converted dataset.
- Uses the refactored weighted-loss implementation to give additional importance to TOTAL tokens during training.

The conversion and training changes should therefore be understood as complementary parts of the same workflow.

---

## 7. Scope and Design Rationale

This consolidated update brings together three previously isolated entity-specific improvements.

The overall design favours entity-aware matching rather than applying a single generic matching strategy to every field.

- DATE matching considers calendar-date equivalence.
- COMPANY matching considers OCR errors, fragmented names and the validity of assigned fragments.
- TOTAL matching considers monetary equivalence and receipt context to select a single occurrence.

The objective is to generate more semantically appropriate token-level labels before training LayoutLM.

The downstream weighted-loss intervention complements the selective TOTAL labelling strategy by addressing the training importance of TOTAL tokens.

No changes to the underlying PaddleOCR annotation format, output TSV structure, bounding-box representation or receipt-image copying workflow are introduced as part of these entity-labelling upgrades.