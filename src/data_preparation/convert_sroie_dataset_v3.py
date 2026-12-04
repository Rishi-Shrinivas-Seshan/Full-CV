import os
import json
import shutil
from difflib import SequenceMatcher
import re
from datetime import datetime
from decimal import Decimal, InvalidOperation

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SROIE_DIR = os.path.join(BASE_DIR, "SROIE_dataset")

OUTPUT_DATASET_DIR = os.path.join(BASE_DIR, "dataset")

TRAIN_PADDLE_JSON_DIR = os.path.join(OUTPUT_DATASET_DIR, "train", "ocr_annotations")

TRAIN_ENTITY_DIR = os.path.join(SROIE_DIR, "train", "entities")

TRAIN_IMAGE_DIR = os.path.join(SROIE_DIR, "train", "img")

OUTPUT_TRAIN_TSV_DIR = os.path.join(OUTPUT_DATASET_DIR, "train", "boxes_transcripts_labels")

OUTPUT_TRAIN_IMAGE_DIR = os.path.join(OUTPUT_DATASET_DIR, "train", "images")

TEST_PADDLE_JSON_DIR = os.path.join(OUTPUT_DATASET_DIR, "test", "ocr_annotations")

TEST_ENTITY_DIR = os.path.join(SROIE_DIR, "test", "entities")

TEST_IMAGE_DIR = os.path.join(SROIE_DIR, "test", "img")

OUTPUT_TEST_TSV_DIR = os.path.join(OUTPUT_DATASET_DIR, "test", "boxes_transcripts")

OUTPUT_TEST_IMAGE_DIR = os.path.join(OUTPUT_DATASET_DIR, "test", "images")

# Handle different representations of the SAME Date
DATE_PATTERNS = [
    # Compact YYYYMMDD, e.g. 20180304
    r"(?<!\d)(?:19|20)\d{6}(?!\d)",

    # Year-first, e.g. 2018-04-06 or 2018/04/06
    r"(?<!\d)(?:19|20)\d{2}[-/.](?:0?[1-9]|1[0-2])[-/.](?:0?[1-9]|[12]\d|3[01])(?!\d)",

    # Day-first numeric dates, including mixed separators
    # e.g. 28/03/18, 05 02-18, 04/03/2018
    r"(?<!\d)(?:0?[1-9]|[12]\d|3[01])[\s./-]+(?:0?[1-9]|1[0-2])[\s./-]+(?:\d{2}|\d{4})(?!\d)",

    # Day + month name + year, e.g. 21 March, 2018
    r"\b(?:0?[1-9]|[12]\d|3[01])\s+"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|"
    r"May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|"
    r"Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\.?,?\s+(?:19|20)\d{2}\b",
]


def extract_dates(text):
    """Extract unambiguous calendar dates from raw OCR or GT text."""
    dates = set()
    text = str(text)

    for pattern in DATE_PATTERNS:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            candidate = match.group(0).strip()

            # Compact YYYYMMDD
            if re.fullmatch(r"(?:19|20)\d{6}", candidate):
                formats = ["%Y%m%d"]

            # Month-name dates
            elif re.search(r"[A-Za-z]", candidate):
                candidate = re.sub(r"[,.]", "", candidate)
                formats = ["%d %B %Y", "%d %b %Y"]

            else:
                # Standardise separators without changing date order.
                candidate = re.sub(r"[\s./-]+", "/", candidate)

                if re.match(r"^(?:19|20)\d{2}/", candidate):
                    formats = ["%Y/%m/%d"]
                else:
                    formats = ["%d/%m/%Y", "%d/%m/%y"]

            for fmt in formats:
                try:
                    dates.add(datetime.strptime(candidate, fmt).date())
                    break
                except ValueError:
                    continue

    return dates

# Create the directory without crashes
def create_directory(path):

    os.makedirs(path, exist_ok=True)

def normalize_text(text):

    text = str(text)
    
    text = text.strip()

    text = text.lower()

    text = "".join(text.split())

    text = text.replace(",", "")

    text = text.replace(".", "")

    return text


def normalize_company_text(text):
    """Normalize company text by removing whitespace and punctuation."""
    return "".join(
        character
        for character in str(text).lower()
        if character.isalnum()
    )

def is_company_row_fragment(
    row_text,
    company_gt,
    threshold=0.86,
    span_threshold=0.78,
    min_chars=5,
):
    """
    Keep an OCR row as company if it is either:
    1. An exact substring of the normalized GT company name.
    2. A sufficiently similar fragment, allowing OCR errors.
    """
    normalized_row = normalize_company_text(row_text)

    if not normalized_row or len(normalized_row) < min_chars:
        return False

    if isinstance(company_gt, list):
        company_values = company_gt
    else:
        company_values = [company_gt]

    for company in company_values:
        if not company:
            continue

        normalized_company = normalize_company_text(company)

        if not normalized_company:
            continue


        # Stage 1: exact containment in either direction
        if (
            normalized_row in normalized_company
            or normalized_company in normalized_row
        ):
            return True

        # Stage 2: allow OCR errors within a longer row
        # that also contains registration or other extra text.
        score, _ = best_partial_match_span(
            normalized_row,
            normalized_company,
        )

        if score >= span_threshold:
            return True


        # Stage 2: fuzzy matching against similarly sized
        # fragments of the full GT company name.
        min_length = max(min_chars, len(normalized_row) - 1)
        max_length = min(
            len(normalized_company),
            len(normalized_row) + 1,
        )

        for fragment_length in range(min_length, max_length + 1):
            for start in range(
                len(normalized_company) - fragment_length + 1
            ):
                gt_fragment = normalized_company[
                    start:start + fragment_length
                ]

                score = SequenceMatcher(
                    None,
                    normalized_row,
                    gt_fragment,
                ).ratio()

                if score >= threshold:
                    return True

    return False

def best_partial_match_span(candidate, entity):
    """Return similarity and the company span within an OCR candidate.

    If the candidate is shorter than the GT entity, compare the whole
    candidate against the whole entity. Do not compare a short OCR fragment
    against arbitrary substrings of the entity: that can give fragments an
    artificially perfect score.

    If the candidate is longer, search for a substring approximately the
    length of the GT entity so surrounding OCR text can be excluded.
    """
    if not candidate or not entity:
        return 0.0, (0, 0)

    if len(candidate) <= len(entity):
        score = SequenceMatcher(None, candidate, entity).ratio()
        return score, (0, len(candidate))

    best_score = 0.0
    best_span = (0, 0)
    entity_length = len(entity)

    for start in range(len(candidate) - entity_length + 1):
        candidate_part = candidate[start:start + entity_length]
        score = SequenceMatcher(None, entity, candidate_part).ratio()
        if score > best_score:
            best_score = score
            best_span = (start, start + entity_length)

    return best_score, best_span


def company_row_matches_entity(index, ocr_texts, normalized_entity):
    """
    Determine whether the OCR row at `index` belongs to the GT company.

    Supports:
    - Exact GT containment within a single OCR row.
    - Character-level OCR errors.
    - Company names fragmented across up to four adjacent rows.
    - Extra text before or after the company name.

    The matched character span must overlap the current OCR row.
    This prevents a neighbouring registration-number row from
    being labelled company merely because another row contains
    the complete company name.
    """

    normalized_entity = normalize_company_text(normalized_entity)

    if not normalized_entity:
        return False

    normalized_texts = [
        normalize_company_text(text) for text in ocr_texts
    ]

    current = normalized_texts[index]

    if not current:
        return False

    # Exact match or GT contained in a single OCR row.
    if normalized_entity in current:
        return True

    # Avoid assigning a company label based only on a generic
    # legal suffix. Such fragments can still be labelled when
    # they belong to a larger matching multi-row window.
    suffix_only = {
        "sdn",
        "bhd",
        "sdnbhd",
        "berhad",
    }

    # Consider all contiguous windows of 1–4 rows that contain
    # the current OCR row. Unlike the previous implementation,
    # this does not require the current row to be an exact
    # substring of the ground-truth entity first.
    first_start = max(0, index - 3)

    for start in range(first_start, index + 1):
        last_end = min(len(ocr_texts), start + 4)

        for end in range(index + 1, last_end + 1):
            candidate = "".join(normalized_texts[start:end])

            if len(candidate) < 5:
                continue

            if candidate in suffix_only:
                continue

            # Find the best approximate alignment between this
            # window and a substring of the GT company name.
            score, (match_start, match_end) = (
                best_partial_match_span(
                    candidate,
                    normalized_entity,
                )
            )

            # Require reasonable character-level similarity.
            # This is deliberately a starting threshold to
            # validate against the labelled TSV after conversion.
            if score < 0.72:
                continue

            # Calculate the current row's character span within
            # the concatenated candidate.
            row_start = sum(
                len(normalized_texts[i])
                for i in range(start, index)
            )
            row_end = row_start + len(current)

            # Only label this row if its text overlaps the
            # best-matching portion of the candidate.
            if (
                max(row_start, match_start)
                < min(row_end, match_end)
            ):
                return True

    return False


# --------------------------------------------------
# SELECT ONE TOTAL OCCURRENCE USING CONTEXT
# --------------------------------------------------

# A monetary value, optionally prefixed/suffixed with a currency marker.
# This is intentionally strict for standalone amount rows, so product
# descriptions and receipt/invoice identifiers are not treated as totals.
_STANDALONE_AMOUNT_RE = re.compile(
    r"^\s*(?:(?:RM|MYR|\$)\s*)?[-+]?"
    r"(?:\d{1,3}(?:,\d{3})+|\d+)"
    r"(?:\.\d{1,2})?\s*(?:(?:RM|MYR|DH))?\s*$",
    re.IGNORECASE,
)
_AMOUNT_RE = re.compile(
    r"(?<!\d)(?:\d{1,3}(?:,\d{3})+|\d+)"
    r"(?:\.\d{1,2})?(?!\d)(?!\s*%)"
)

_POSITIVE_TOTAL_CUES = (
    "grand total",
    "total incl",
    "total inclusive",
    "total payable",
    "amount payable",
    "amount due",
    "amount to be paid",
    "nett total",
    "net total",
    "total amount",
    "total sales",
    "total rm",
    "amount paid incl gst",
    "amt paid incl gst",
)

_NEGATIVE_TOTAL_CUES = (
    "sub-total",
    "subtotal",
    "sub total",
    "total tax",
    "total qty",
    "total quantity",
    "gst summary",
    "tax summary",
    "taxable amount",
    "unit price",
    "cash received",
    "amount tendered",
    "change",
    "rounding",
    "discount",
    "saving",
    "paid by",
    "mtd ",
)


def extract_amount(value):
    """Return the first decimal amount in a GT value, or None."""
    if value is None:
        return None

    match = _AMOUNT_RE.search(str(value).replace(" ", ""))
    if not match:
        return None

    try:
        return Decimal(match.group(0).replace(",", "")).quantize(Decimal("0.01"))
    except InvalidOperation:
        return None


def is_positive_total_line(text):
    """Whether a line explicitly signals a payable/final total."""
    lowered = str(text).casefold()
    
    if any(cue in lowered for cue in _NEGATIVE_TOTAL_CUES):
        return False

    if any(cue in lowered for cue in _POSITIVE_TOTAL_CUES):
        return True

    # A standalone TOTAL / TOTAL: label is useful context too.
    return bool(re.search(r"\btotal\b\s*:?\s*$", lowered))


def is_total_candidate(text, normalized_entity, gt_amount):
    """Recognize exact GT text, standalone currency amounts, or explicit total lines."""
    normalized_text = normalize_text(text)

    if normalized_text == normalized_entity:
        return True

    # Standalone amount such as 'RM 28.00', '28.00 RM', or '28.00'.
    if _STANDALONE_AMOUNT_RE.fullmatch(str(text)):
        return extract_amount(text) == gt_amount

    # Some OCR engines combine 'Grand Total' and the amount into one row.
    if is_positive_total_line(text):
        return extract_amount(text) == gt_amount

    return False


def score_total_candidate(index, ocr_texts):
    """Score a candidate using nearby total labels and non-total cues."""
    score = 0
    # Labels normally precede the amount in receipt reading order, so use
    # the candidate row and up to three preceding OCR rows. Looking ahead
    # could incorrectly associate an item price with a later TOTAL label.
    start = max(0, index - 3)
    end = index + 1

    for neighbour_index in range(start, end):
        line = str(ocr_texts[neighbour_index]).casefold()
        distance = abs(index - neighbour_index)
        weight = max(2, 10 - 2 * distance)

        if is_positive_total_line(line):
            score += weight

        if any(cue in line for cue in _NEGATIVE_TOTAL_CUES):
            score -= max(2, 8 - 2 * distance)

    return score



def select_total_index(ocr_texts, total_entity):
    """Select the best OCR row for the GT total, using a conservative fallback."""
    if isinstance(total_entity, list):
        total_entity = next((value for value in total_entity if value), "")

    normalized_entity = normalize_text(total_entity)
    gt_amount = extract_amount(total_entity)

    if not normalized_entity or gt_amount is None:
        return None

    # Stage 1: Prefer exact GT text or a row with a positive total cue
    # and an exact GT amount.
    contextual_candidates = []

    for index, text in enumerate(ocr_texts):
        if normalize_text(text) == normalized_entity:
            contextual_candidates.append(index)
        elif (
            is_positive_total_line(text)
            and extract_amount(text) == gt_amount
        ):
            contextual_candidates.append(index)

    if contextual_candidates:
        return max(
            contextual_candidates,
            key=lambda index: (
                score_total_candidate(index, ocr_texts),
                index,
            ),
        )

    
    # Stage 2: No contextual candidate was found.
    # Accept an exact GT amount at the end of an OCR row, even if
    # the surrounding label is OCR-corrupted or unrecognised.
    fallback_candidates = []

    for index, text in enumerate(ocr_texts):
        text_str = str(text).strip()

        # Do not use rows explicitly associated with non-total amounts.
        if any(
            cue in text_str.casefold()
            for cue in _NEGATIVE_TOTAL_CUES
        ):
            continue

        if extract_amount(text_str) != gt_amount:
            continue

        # Require the exact amount to be at the end of the row,
        # optionally followed by a currency suffix.
        amount_at_end = re.search(
            r"(?<!\d)\d[\d,]*\.\d{2}\s*(?:RM|MYR|DH)?\s*$",
            text_str,
            re.IGNORECASE,
        )

        if amount_at_end:
            fallback_candidates.append(index)

    if not fallback_candidates:
        return None

    # Select one occurrence, not every occurrence.
    # Prefer the later occurrence as a deterministic tie-breaker.
    return max(
        fallback_candidates,
        key=lambda index: (
            score_total_candidate(index, ocr_texts),
            index,
        ),
    )


# Assign token level labels by matching field level entities
def assign_label(index, ocr_texts, entities, selected_total_index=None, allow_fuzzy_company=True):

    text = ocr_texts[index]
    normalized_text = normalize_text(text)
    
    for label, value in entities.items():

        if value is None:
            continue

        if isinstance(value, list):
            values = value
        else:
            values = [value]

        for entity_text in values:
            
            normalized_entity = normalize_text(entity_text)

            # -----------------------------
            # ADDRESS
            # -----------------------------
            if label == "address":

                # Ignore tiny OCR fragments
                if len(normalized_text) < 5:
                    continue

                # Address GT often spans multiple OCR rows
                if normalized_text in normalized_entity:
                    return label

            
            # -----------------------------
            # COMPANY
            # -----------------------------
            elif label == "company":

                # Legacy mode is used first for every document. Fuzzy matching
                # is only enabled as a fallback when legacy logic labels no
                # company rows at all (see prepare_dataset below).
                if allow_fuzzy_company and company_row_matches_entity(
                    index,
                    ocr_texts,
                    normalized_entity,
                ):
                    return label

                if not allow_fuzzy_company:
                    # Preserve the original company-labeling rules exactly.
                    if len(normalized_text) < 5:
                        continue

                    if normalized_entity in normalized_text:
                        return label

                    if normalized_text in normalized_entity:
                        current = normalize_text(ocr_texts[index])

                        combined_candidates = []
                        if index >= 1:
                            combined_candidates.append(
                                normalize_text(ocr_texts[index - 1]) + current
                            )
                        if index + 1 < len(ocr_texts):
                            combined_candidates.append(
                                current + normalize_text(ocr_texts[index + 1])
                            )
                        if index >= 2:
                            combined_candidates.append(
                                normalize_text(ocr_texts[index - 2])
                                + normalize_text(ocr_texts[index - 1])
                                + current
                            )
                        if index >= 1 and index + 1 < len(ocr_texts):
                            combined_candidates.append(
                                normalize_text(ocr_texts[index - 1])
                                + current
                                + normalize_text(ocr_texts[index + 1])
                            )
                        if index + 2 < len(ocr_texts):
                            combined_candidates.append(
                                current
                                + normalize_text(ocr_texts[index + 1])
                                + normalize_text(ocr_texts[index + 2])
                            )

                        if normalized_entity in combined_candidates:
                            return label

            # -----------------------------
            # DATE
            # -----------------------------
            elif label == "date":

                if normalized_entity in normalized_text:
                    return label

                # Compare parsed dates using the original, unnormalised strings.
                gt_dates = extract_dates(entity_text)
                ocr_dates = extract_dates(text)

                if gt_dates and ocr_dates and not gt_dates.isdisjoint(ocr_dates):
                    return label
                
            # -----------------------------
            # TOTAL
            # -----------------------------
            elif label == "total":

                # Label only the single occurrence selected from receipt context.
                if index == selected_total_index:
                    return label
                
            # -----------------------------
            # FUTURE ENTITY TYPES
            # -----------------------------
            else:

                if normalized_text == normalized_entity:
                    return label

    return "OTHER"

# Preapre the dataset 
def prepare_dataset(annotation_dir, entity_dir, image_dir, output_tsv_dir, output_image_dir):

    for file_name in os.listdir(entity_dir):

        if not file_name.endswith(".txt"):
            continue

        file_id = file_name.replace(".txt", "")
            
        entity_path = os.path.join(entity_dir, file_name)

        paddle_json_path = os.path.join(annotation_dir, f"{file_id}.json")

        image_path = os.path.join(image_dir, f"{file_id}.jpg")

        output_tsv_path = os.path.join(output_tsv_dir, f"{file_id}.tsv")

        output_image_path = os.path.join(output_image_dir, f"{file_id}.jpg")

        # Loading field-level labels from entities folder
        with open(entity_path, "r", encoding="utf-8") as f:

            entities = json.load(f)

        # Loading spatial information from ocr annotations folder
        with open(paddle_json_path, "r", encoding="utf-8") as f:

            data = json.load(f)

        texts = data.get("rec_texts", [])
        boxes = data.get("rec_boxes")
        scores = data.get("rec_scores", [])

        if not isinstance(texts, list) or not isinstance(boxes, list):
            raise ValueError(
                f"Missing or invalid rec_texts/rec_boxes for {file_id}"
            )

        if len(texts) != len(boxes):
            raise ValueError(
                f"Text/box count mismatch for {file_id}: "
                f"{len(texts)} texts vs {len(boxes)} boxes"
            )

        # Select one GT-total occurrence once per receipt, then reuse it
        # while assigning labels to each OCR row.
        selected_total_index = select_total_index(texts, entities.get("total", ""))
       
        # Stage 1: run the original strict company logic for the whole document.
        # This protects every existing legacy company prediction, including
        # exact matches, from being expanded by fuzzy neighbouring rows.
        labels = [
            assign_label(i, texts, entities, selected_total_index, allow_fuzzy_company=False)
            for i in range(len(texts))
        ]

        # Stage 2: only attempt fuzzy company recovery when legacy logic found
        # no company rows at all. Existing company predictions are left alone.
        has_legacy_company = any(label == "company" for label in labels)
        if not has_legacy_company:
            for i, label in enumerate(labels):
                if label != "OTHER":
                    continue
                company_value = entities.get("company")
                company_values = (
                    company_value
                    if isinstance(company_value, list)
                    else [company_value]
                )

                for company_entity in company_values:
                    if company_entity is None:
                        continue
                    if company_row_matches_entity(
                        i,
                        texts,
                        normalize_text(company_entity),
                    ):
                        labels[i] = "company"
                        break

        output_lines = []

        for i, (text, box) in enumerate(zip(texts, boxes)):

            label = labels[i]

            # PaddleOCR word_boxes are [x1, y1, x2, y2].
            # Convert each rectangle to four corner points for the
            # existing polygon-coordinate TSV format.
            x1, y1, x2, y2 = box
            line_coords = [x1, y1, x2, y1, x2, y2, x1, y2]

            row = line_coords + [text, label]

            output_lines.append(row)
            
        # Convert the updated data into .tsv extension
        with open(output_tsv_path, "w", encoding="utf-8") as f:

            company_gt = entities.get("company") or ""

            for row in output_lines:

                if row[9] == "company":
                    if not is_company_row_fragment(
                        row[8],
                        company_gt,
                    ):
                        row[9] = "OTHER"

                f.write("\t".join(map(str, row)) + "\n")
        
        # Copy corresponding images from the raw dataset
        if os.path.exists(image_path):

            shutil.copy(image_path, output_image_path)

def convert_sroie_dataset():

    create_directory(OUTPUT_TRAIN_TSV_DIR)
    create_directory(OUTPUT_TRAIN_IMAGE_DIR)

    create_directory(OUTPUT_TEST_TSV_DIR)
    create_directory(OUTPUT_TEST_IMAGE_DIR)

    prepare_dataset(TRAIN_PADDLE_JSON_DIR, TRAIN_ENTITY_DIR, TRAIN_IMAGE_DIR, OUTPUT_TRAIN_TSV_DIR, OUTPUT_TRAIN_IMAGE_DIR)
    print("Train Dataset transformation complete")
    
    prepare_dataset(TEST_PADDLE_JSON_DIR, TEST_ENTITY_DIR, TEST_IMAGE_DIR, OUTPUT_TEST_TSV_DIR, OUTPUT_TEST_IMAGE_DIR)
    print("Test Dataset transformation complete")

if __name__ == "__main__":

    convert_sroie_dataset()

    print("SROIE dataset successfully transformed")