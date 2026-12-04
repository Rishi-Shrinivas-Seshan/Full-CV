# COMPANY Entity Matching Upgrade

## 1. Overview

This commit enhances COMPANY entity labelling in the SROIE dataset conversion pipeline.

The legacy implementation relied on normalized exact matching and concatenation of adjacent OCR rows. Although this worked for many receipts, it was sensitive to OCR character recognition errors and variations in how company names were split across OCR rows.

The upgraded implementation introduces conditional fuzzy matching to recover COMPANY labels when the original strict matching logic fails to identify any company rows in a document.

The approach combines:

- Alphanumeric text normalization.
- Character-level similarity using `difflib.SequenceMatcher`.
- Partial matching to handle additional OCR text surrounding a company name.
- Matching across contiguous windows of up to four OCR rows.
- Character-span overlap checks to identify which individual OCR rows belong to the company name.
- Document-level conditional fallback.
- A final validation pass to filter questionable COMPANY assignments.

**Scope:** COMPANY matching only. The other entity categories retain their matching logic from the supplied legacy implementation.

---

## 2. Motivation

The legacy COMPANY matching logic used two main approaches.

### 2.1 Single-row matching

After normalizing the OCR text and ground-truth (GT) company name, the implementation checked whether the GT company name was contained within the current OCR row.

```python
if normalized_entity in normalized_text:
    return label
```

This handled cases where the entire company name appeared in a single OCR row, including cases where the OCR row contained additional text.

### 2.2 Multi-row matching

Company names can also be split across multiple OCR rows.

The legacy implementation attempted to reconstruct the company name by concatenating adjacent rows in five configurations:

| Configuration | Rows |
|---|---|
| 1 | `(i-1, i)` |
| 2 | `(i, i+1)` |
| 3 | `(i-2, i-1, i)` |
| 4 | `(i-1, i, i+1)` |
| 5 | `(i, i+1, i+2)` |

A COMPANY label was assigned when the concatenated text exactly matched the normalized GT company name.

### 2.3 Limitations identified

The legacy approach was restrictive when OCR introduced character-level errors.

For example, a company name could be recognized with one or more incorrect characters, preventing an exact match even when the OCR output was otherwise very close to the ground truth.

It also required the current OCR row to be an exact substring of the GT company name before attempting multi-row matching.

This meant that certain fragmented company names could not be recovered even when their combined OCR text was sufficiently similar to the GT.

The objective was to improve recovery without indiscriminately expanding COMPANY labels across neighbouring rows.

---

## 3. Implementation

### 3.1 Additional dependency

The upgraded script imports:

```python
from difflib import SequenceMatcher
```

`SequenceMatcher` provides character-level similarity scores through its `ratio()` method.

These scores are used to compare OCR text against the ground-truth company name or relevant portions of it.

### 3.2 Company-specific normalization

A new function, `normalize_company_text()`, is introduced.

```python
def normalize_company_text(text):
    return "".join(
        character
        for character in str(text).lower()
        if character.isalnum()
    )
```

Unlike the existing `normalize_text()`, this function removes all non-alphanumeric characters.

This provides a consistent representation for COMPANY matching by removing:
- Whitespace.
- Punctuation.
- Other non-alphanumeric characters.

The existing `normalize_text()` function is retained for the other entity categories and legacy matching operations.

### 3.3 Partial matching: `best_partial_match_span()`

This helper compares a candidate OCR string against a GT company name and returns:

- The best similarity score.
- The character span corresponding to the best match.

It handles two scenarios.

**Scenario A: OCR candidate is shorter than or equal to the GT company name**

The entire candidate is compared against the entire GT entity.

```python
SequenceMatcher(None, candidate, entity).ratio()
```

Importantly, a shorter OCR fragment is not compared against arbitrary substrings of the GT company name.

This prevents short fragments from obtaining artificially high similarity scores simply because they resemble a small portion of the company name.

**Scenario B: OCR candidate is longer than the GT company name**

The helper searches candidate substrings having the same character length as the GT entity.

It identifies the substring with the highest similarity score and returns its corresponding character span.

This allows additional OCR text before or after the company name to be excluded from the comparison.

The returned span is subsequently used to determine which OCR rows actually overlap the matched company-name portion.

### 3.4 Multi-row fuzzy matching: `company_row_matches_entity()`

This function determines whether a particular OCR row belongs to the GT company name.

It supports:

- Exact GT containment within a single OCR row.
- Character-level OCR errors.
- Company names fragmented across up to four adjacent OCR rows.
- Additional text before or after the company name.

#### Step 1: Normalize OCR rows and GT

All OCR rows and the GT company name are normalized using `normalize_company_text()`.

An empty current OCR row or empty GT entity is rejected.

#### Step 2: Check single-row containment

Before attempting multi-row matching, the function checks whether the GT company name is contained within the current OCR row.

If so, the row is accepted immediately.

#### Step 3: Examine contiguous OCR-row windows

The function considers contiguous windows of one to four OCR rows containing the current row.

This differs from the legacy approach because the current OCR row does not first need to be an exact substring of the GT company name.

Each window is concatenated into a single candidate string.

Candidates shorter than five characters are ignored.

#### Step 4: Exclude generic legal suffixes

The following values are explicitly excluded when they appear as the complete candidate window:

- `sdn`
- `bhd`
- `sdnbhd`
- `berhad`

This prevents a generic legal suffix from independently triggering a COMPANY assignment.

Such fragments can still be labelled when they form part of a larger matching multi-row window.

#### Step 5: Calculate approximate similarity

The candidate window is compared against the GT company name using `best_partial_match_span()`.

A similarity score of at least **0.72** is required.

#### Step 6: Verify character-span overlap

A sufficiently similar window is not enough by itself.

The function calculates the character span occupied by the current OCR row within the concatenated candidate.

It then checks whether that span overlaps the best-matching portion of the candidate.

Only rows that overlap the matched company-name span are accepted.

This is important because a neighbouring OCR row might contain a registration number or unrelated text. Its presence in a matching window should not automatically make it part of the company name.

### 3.5 Candidate validation: `is_company_row_fragment()`

A separate helper validates individual COMPANY-labelled OCR rows.

It is used during the final TSV-writing stage to remove assignments that do not sufficiently resemble a fragment of the GT company name.

The function applies the following checks:

**Initial filtering**

- Reject empty normalized rows.
- Reject rows shorter than five characters.

**Stage 1: Exact containment**

The normalized OCR row must be contained within the normalized GT company name, or vice versa.

**Stage 2: Partial-span similarity**

The function uses `best_partial_match_span()` to compare the row against the GT company name.

A similarity score of at least **0.78** is required.

**Stage 3: Fuzzy fragment matching**

If the previous checks fail, the function compares the OCR row against GT substrings of approximately the same length.

The candidate substring lengths range from:

```python
max(min_chars, len(normalized_row) - 1)
```

to:

```python
min(len(normalized_company), len(normalized_row) + 1)
```

A similarity score of at least **0.86** is required.

If none of these checks succeeds, the OCR row is not retained as COMPANY.

---

## 4. Conditional Fuzzy-Matching Strategy

The most important design decision in this upgrade is that fuzzy matching is **not applied indiscriminately to every document**.

Instead, the implementation follows a two-stage document-level strategy.

### Stage 1: Run legacy matching first

For every OCR row, the script calls:

```python
assign_label(
    i,
    texts,
    entities,
    allow_fuzzy_company=False
)
```

This executes the original strict COMPANY matching logic.

The resulting labels are collected for the entire document.

### Stage 2: Check whether legacy matching found any COMPANY rows

The script checks:

```python
has_legacy_company = any(
    label == "company" for label in labels
)
```

Two scenarios are possible.

**Scenario A: Legacy matching found at least one COMPANY row**

The fuzzy recovery stage is skipped entirely.

Existing legacy COMPANY assignments are retained at this stage, and no additional rows are introduced through fuzzy matching.

**Scenario B: Legacy matching found no COMPANY rows**

The script attempts fuzzy recovery.

It iterates through the existing labels and considers only rows labelled `OTHER`.

For each eligible row, it checks whether the OCR text belongs to the GT company name using `company_row_matches_entity()`.

If a match is found, the row is relabelled as `company`.

Rows already assigned to other entity categories are not overwritten.

### Why this approach?

The objective is to recover company names that the strict legacy implementation completely missed, without routinely expanding existing legacy predictions through fuzzy neighbouring-row matches.

This makes fuzzy matching a fallback mechanism rather than a replacement for the original approach.

---

## 5. Final COMPANY Label Validation

After the document-level matching process, the script prepares the output TSV.

Before writing each row, it performs an additional validation step.

If the row is labelled `company`, it is checked using `is_company_row_fragment()`.

If the row fails validation, its label is changed to `OTHER`.

```python
if row[9] == "company":
    if not is_company_row_fragment(
        row[8],
        company_gt,
    ):
        row[9] = "OTHER"
```

This validation is applied to all COMPANY-labelled rows in the output, including rows initially identified by legacy matching.

Consequently, the final output is not simply the legacy output plus additional fuzzy matches. The validation stage can also remove COMPANY assignments that do not pass the fragment checks.

The purpose is to ensure that the final COMPANY labels retain a reasonable textual relationship with the GT company name.

---

## 6. Similarity Thresholds

The implementation uses three separate thresholds.

| Parameter | Value | Purpose |
|---|---:|---|
| `threshold` | 0.86 | Fuzzy matching against similarly sized GT fragments in `is_company_row_fragment()` |
| `span_threshold` | 0.78 | Partial-span similarity in `is_company_row_fragment()` |
| Multi-row matching threshold | 0.72 | Similarity required by `company_row_matches_entity()` |

Additional minimum-length constraints:

| Parameter | Value | Purpose |
|---|---:|---|
| `min_chars` | 5 | Minimum OCR-row length for candidate validation |
| Multi-row candidate length | 5 | Minimum concatenated candidate length |

These thresholds serve different purposes and should not be treated as interchangeable.

They are initial matching thresholds intended to be evaluated against the generated labelled TSVs.

---

## 7. Pipeline Impact

The changes are contained within the SROIE dataset conversion script.

The following remain unchanged:

- Dataset directory structure.
- PaddleOCR annotation JSON inputs.
- SROIE ground-truth entity JSON inputs.
- OCR text and bounding-box extraction.
- TSV output structure.
- Image copying.
- ADDRESS matching.
- DATE matching.
- TOTAL matching.
- Fallback matching for other entity categories.

The COMPANY matching workflow is the only entity-specific workflow enhanced in this commit.

No changes to the downstream LayoutLM training or inference scripts are required specifically for this COMPANY matching upgrade.

However, the generated TSV files may contain different COMPANY and OTHER assignments because of the new matching and validation stages.

---

## 8. Design Summary

The final implementation follows this sequence:

1. Run the original strict COMPANY matching logic across the document.
2. Check whether any COMPANY rows were identified.
3. If at least one was identified, skip fuzzy recovery.
4. If none was identified, attempt fuzzy recovery on OTHER rows.
5. Use contiguous OCR-row windows of up to four rows.
6. Apply character-level similarity and matched-span overlap checks.
7. Validate every COMPANY-labelled row against the GT company name.
8. Write the final labels to the TSV.

The central design principle is to **preserve strict legacy matching as the first choice and use fuzzy matching as a controlled recovery mechanism**.

---

## 9. Scope of This Commit

| Entity | Matching behaviour |
|---|---|
| ADDRESS | Unchanged |
| COMPANY | Enhanced with conditional fuzzy recovery and final candidate validation |
| DATE | Unchanged |
| TOTAL | Unchanged |
| Other entities | Unchanged |

This commit is part of the category-by-category refinement of the SROIE annotation conversion pipeline.

Each entity-specific change is isolated so its impact on generated labels and subsequent model performance can be evaluated independently.

**This commit documents the COMPANY-specific upgrade only.**