# DATE Entity Matching Upgrade

## Overview

This commit improves DATE entity assignment in the SROIE dataset conversion pipeline.

The change addresses a limitation in the legacy implementation, where DATE labels were assigned using normalized substring matching alone. This worked when the OCR output and ground-truth (GT) date had sufficiently similar textual representations, but could fail when the same date appeared in different formats.

The upgraded implementation introduces date extraction and parsing so that equivalent calendar dates can be matched even when their textual representations differ.

**Scope:** DATE matching only. The matching logic for ADDRESS, COMPANY, TOTAL, and other entity types remains unchanged from the legacy implementation.

---

## 1. Motivation

The legacy DATE matching logic was:

```python
if normalized_entity in normalized_text:
    return label
```

Both OCR text and GT entity text were passed through `normalize_text()`, which:
- Converts text to lowercase.
- Removes leading and trailing whitespace.
- Removes all whitespace within the text.
- Removes commas and periods.

This handled superficial formatting differences, but it did not account for different representations of the same date.

For example, the following strings represent the same calendar date:

| Ground truth | OCR output |
|---|---|
| `2018-03-28` | `28/03/2018` |
| `28/03/2018` | `28-03-2018` |
| `20180328` | `28 March 2018` |

Although these values are semantically equivalent, normalized substring matching cannot reliably identify them as equal.

The objective was therefore to move beyond textual similarity and compare the actual calendar dates represented by the strings.

---

## 2. Implementation

### 2.1 Date pattern definitions

A new `DATE_PATTERNS` collection defines the supported date representations.

The implementation recognizes four broad categories:

**1. Compact year-first dates**

Example:

- `20180304`

Pattern:

```python
r"(?<!\d)(?:19|20)\d{6}(?!\d)"
```

**2. Year-first numeric dates**

Examples:

- `2018-04-06`
- `2018/04/06`
- `2018.04.06`

**3. Day-first numeric dates**

Examples:

- `28/03/18`
- `05 02-18`
- `04/03/2018`

The pattern allows mixed separators, including whitespace, periods, slashes, and hyphens.

**4. Day-month-name-year dates**

Examples:

- `21 March, 2018`
- `21 Mar 2018`

Both abbreviated and full English month names are supported.

### 2.2 Date extraction and validation

A new function, `extract_dates(text)`, performs the extraction and parsing.

Its workflow is:

1. Convert the input to a string.
2. Search for matches using the predefined regular-expression patterns.
3. Extract candidate date strings.
4. Select an appropriate parsing format based on the candidate representation.
5. Parse candidates using Python's `datetime.strptime()`.
6. Convert successfully parsed values into `date` objects.
7. Return the unique dates as a set.

Importantly, regular-expression matching alone is not sufficient to produce a valid date.

The candidate must also pass calendar validation through `datetime.strptime()`. Invalid dates are ignored.

For example, a syntactically date-like value with an impossible calendar day will not be accepted as a valid date.

The function returns a set because the input may contain multiple date occurrences.

### 2.3 Updated DATE assignment logic

The DATE section of `assign_label()` now uses a two-stage matching strategy.

**Stage 1: Legacy normalized substring matching**

```python
if normalized_entity in normalized_text:
    return label
```

The original matching condition is retained.

**Stage 2: Parsed calendar-date comparison**

If the original condition does not match, the implementation extracts dates from both the GT entity and OCR text:

```python
gt_dates = extract_dates(entity_text)
ocr_dates = extract_dates(text)

if gt_dates and ocr_dates and not gt_dates.isdisjoint(ocr_dates):
    return label
```

The OCR token receives the DATE label when the two extracted sets contain at least one common calendar date.

This allows equivalent dates to match despite differences in their textual representation.

The original substring matching is deliberately retained as the first check, preserving the legacy behaviour wherever it already works.

---

## 3. Behaviour and Design Decisions

The implementation follows a few deliberate choices:

- **Preserve existing matching:** Normalized substring matching remains the first stage rather than being replaced.
- **Compare calendar values:** When textual matching fails, compare parsed date objects instead of relying on character-level similarity.
- **Validate candidates:** Use `datetime.strptime()` to reject invalid calendar dates.
- **Support multiple representations:** Recognize compact, year-first, day-first, and month-name date formats.
- **Avoid ambiguous interpretation:** The implementation treats numeric dates as day-first unless they explicitly match the year-first pattern. It does not attempt to infer locale-specific date ordering.
- **Keep the change isolated:** No changes are made to the matching logic of other entity categories.

---

## 4. Pipeline Impact

The upgrade is contained within the dataset conversion script.

The following remain unchanged:

- Dataset directory structure.
- PaddleOCR annotation JSON inputs.
- SROIE ground-truth entity JSON inputs.
- OCR text and bounding-box extraction.
- Token-level TSV generation.
- Image copying.
- Output TSV column structure.
- ADDRESS, COMPANY, TOTAL, and fallback entity matching.

No changes to the downstream LayoutLM training or inference pipeline are required specifically for this DATE matching upgrade.

The generated TSV files will, however, contain DATE labels assigned using the improved matching logic.

---

## 5. Limitations

The implementation supports the explicitly defined patterns rather than attempting unrestricted date interpretation.

In particular:

- Numeric day-first dates are interpreted as `%d/%m/%Y` or `%d/%m/%y`.
- Year-first numeric dates are interpreted as `%Y/%m/%d`.
- Month-name dates support English month names.
- Two-digit years are parsed using Python's `%y` convention.
- Dates outside the defined patterns will not be recognized by the extraction function.
- Ambiguous numeric dates are not resolved using external locale information.

These limitations are intentional: the goal is to improve matching for the date representations encountered in the OCR and ground-truth data without introducing speculative interpretation.

---

## 6. Scope of This Commit

| Entity | Matching behaviour |
|---|---|
| ADDRESS | Unchanged |
| COMPANY | Unchanged |
| DATE | Upgraded with pattern-based extraction and calendar-date comparison |
| TOTAL | Unchanged |
| Other entities | Unchanged |

This commit is part of a broader, isolated effort to improve entity-specific annotation logic.

Each entity category is being upgraded and evaluated independently so that changes in dataset labelling can be attributed to a particular matching strategy.

**This commit establishes the DATE-specific change only.** COMPANY and TOTAL improvements are intentionally excluded and will be documented in their respective commits.