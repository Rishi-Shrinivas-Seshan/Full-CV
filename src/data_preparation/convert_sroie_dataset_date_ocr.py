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

import re
from datetime import datetime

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

# Assign token level labels by matching field level entities
def assign_label(index, ocr_texts, entities):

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

                # Compare parsed dates using the original, unnormalised strings.
                gt_dates = extract_dates(entity_text)
                ocr_dates = extract_dates(text)

                if gt_dates and ocr_dates and not gt_dates.isdisjoint(ocr_dates):
                    return label

            # -----------------------------
            # TOTAL
            # -----------------------------
            elif label == "total":

                if normalized_text == normalized_entity:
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
        
        output_lines = []

        for i, (text, box) in enumerate(zip(texts, boxes)):

            label= assign_label(i, texts, entities)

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