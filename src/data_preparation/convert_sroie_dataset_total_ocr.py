import os
import json
import shutil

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


# --------------------------------------------------
# SELECT ONE TOTAL OCCURRENCE USING CONTEXT
# --------------------------------------------------

import re
from decimal import Decimal, InvalidOperation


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
def assign_label(index, ocr_texts, entities, selected_total_index=None):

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

                # Ignore tiny OCR fragments
                if len(normalized_text) < 5:
                    continue
                
                # If the company was a single OCR line
                if normalized_entity in normalized_text:
                    return label
                
                # Current OCR line looks like part of the company
                if normalized_text in normalized_entity:

                    current = normalize_text(ocr_texts[index])

                    # -----------------------------
                    # (i-1, i)
                    # -----------------------------
                    if index >= 1:

                        combined_text = (
                            normalize_text(ocr_texts[index - 1]) +
                            current
                        )

                        if combined_text == normalized_entity:
                            return label
                        
                    # -----------------------------
                    # (i, i+1)
                    # -----------------------------
                    if index + 1 < len(ocr_texts):

                        combined_text = (
                            current +
                            normalize_text(ocr_texts[index + 1])
                        )

                        if combined_text == normalized_entity:
                            return label
                        
                    # -----------------------------
                    # (i-2, i-1, i)
                    # -----------------------------
                    if index >= 2:

                        combined_text = (
                            normalize_text(ocr_texts[index - 2]) +
                            normalize_text(ocr_texts[index - 1]) +
                            current
                        )

                        if combined_text == normalized_entity:
                            return label

                    # -----------------------------
                    # (i-1, i, i+1)
                    # -----------------------------
                    if index >= 1 and index + 1 < len(ocr_texts):

                        combined_text = (
                            normalize_text(ocr_texts[index - 1]) +
                            current +
                            normalize_text(ocr_texts[index + 1])
                        )

                        if combined_text == normalized_entity:
                            return label

                    # -----------------------------
                    # (i, i+1, i+2)
                    # -----------------------------
                    if index + 2 < len(ocr_texts):

                        combined_text = (
                            current +
                            normalize_text(ocr_texts[index + 1]) +
                            normalize_text(ocr_texts[index + 2])
                        )

                        if combined_text == normalized_entity:
                            return label

            # -----------------------------
            # DATE
            # -----------------------------
            elif label == "date":

                if normalized_entity in normalized_text:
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

        entity_path = os.path.join(entity_dir, file_name)

        file_id = file_name.replace(".txt", "")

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

        output_lines = []

        # Select one GT-total occurrence once per receipt, then reuse it
        # while assigning labels to each OCR row.
        selected_total_index = select_total_index(texts, entities.get("total", ""))

        for i, (text, box) in enumerate(zip(texts, boxes)):

            label = assign_label(i, texts, entities, selected_total_index)

            # PaddleOCR word_boxes are [x1, y1, x2, y2].
            # Convert each rectangle to four corner points for the
            # existing polygon-coordinate TSV format.
            x1, y1, x2, y2 = box
            line_coords = [x1, y1, x2, y1, x2, y2, x1, y2]

            row = line_coords + [text, label]

            output_lines.append(row)
            
        # Convert the updated data into .tsv extension
        with open(output_tsv_path, "w", encoding="utf-8") as f:

            for row in output_lines:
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