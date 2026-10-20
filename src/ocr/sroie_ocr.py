import os
import tempfile
import json

import numpy as np
from PIL import Image
from paddleocr import PaddleOCR

# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SROIE_DIR = os.path.join(BASE_DIR, "SROIE_dataset")

DATASET_DIR = os.path.join(BASE_DIR, "dataset")

TRAIN_IMAGE_DIR = os.path.join(SROIE_DIR, "train", "img")

TRAIN_OUTPUT_DIR = os.path.join(DATASET_DIR, "train", "ocr_annotations")

TEST_IMAGE_DIR = os.path.join(SROIE_DIR, "test", "img")

TEST_OUTPUT_DIR = os.path.join(DATASET_DIR, "test", "ocr_annotations")

# PaddleOCR's text detection pipeline has a maximum side
# limit of 4000 pixels in the current configuration.
#
# --------------------------------------------------
# Run OCR
#
# Pass the prepared image path to PaddleOCR.
#
# If the original image exceeds MAX_SIDE, this path
# points to temporary resized image instead.
# Otherwise, it points to the original image.
# --------------------------------------------------


# Maximum permitted image dimension for OCR
MAX_SIDE = 1500

# --------------------------------------------------
# Create output directory
# --------------------------------------------------

os.makedirs(TRAIN_OUTPUT_DIR, exist_ok=True)
os.makedirs(TEST_OUTPUT_DIR, exist_ok=True)

# --------------------------------------------------
# Initialize OCR engine
# --------------------------------------------------

ocr = PaddleOCR(
    lang="en",
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False
)

# --------------------------------------------------
# Prepare image for OCR
# --------------------------------------------------


def prepare_image(image_path):

    # Load the original image.
    image = Image.open(image_path).convert("RGB")

    original_width, original_height = image.size

    longest_side = max(
        original_width,
        original_height
    )

    # --------------------------------------------------
    # No resize required
    # --------------------------------------------------

    if longest_side <= MAX_SIDE:

        return (
            image_path,
            1.0,
            None
        )

    # --------------------------------------------------
    # Calculate resize scale
    # --------------------------------------------------

    scale = MAX_SIDE / longest_side

    resized_width = round(
        original_width * scale
    )

    resized_height = round(
        original_height * scale
    )

    print(
        f"  Resizing: "
        f"{original_width}x{original_height} "
        f"-> "
        f"{resized_width}x{resized_height}"
    )

    # --------------------------------------------------
    # Resize while preserving aspect ratio
    # --------------------------------------------------

    resized_image = image.resize(
        (
            resized_width,
            resized_height
        ),
        Image.Resampling.LANCZOS
    )

    # --------------------------------------------------
    # Create a temporary image file.
    #
    # PaddleOCR will receive THIS file, not the
    # original high-resolution image.
    # --------------------------------------------------

    temp_file = tempfile.NamedTemporaryFile(
        suffix=".jpg",
        delete=False
    )

    temp_path = temp_file.name

    temp_file.close()

    resized_image.save(
        temp_path,
        format="JPEG",
        quality=95
    )

    return (
        temp_path,
        scale,
        temp_path
    )

# --------------------------------------------------
# Restore OCR coordinates to original image space
# --------------------------------------------------

def restore_coordinates(
    data,
    scale,
    original_image_path
):

    # The OCR engine saw the resized image.
    #
    # Therefore all coordinates returned by PaddleOCR
    # are currently expressed in the resized image's
    # coordinate system.
    #
    # Convert them back to the original image
    # coordinate system.
    #
    # Example:
    #
    # Original width  = 4961
    # OCR width       = 2827
    #
    # OCR x coordinate = 100
    #
    # Original x =
    # 100 / scale

    if scale != 1.0:

        # --------------------------------------------------
        # Polygon coordinates
        #
        # Example:
        #
        # [
        #     [x1, y1],
        #     [x2, y2],
        #     [x3, y3],
        #     [x4, y4]
        # ]
        # --------------------------------------------------

        for key in [
            "dt_polys",
            "rec_polys"
        ]:

            polygons = data.get(
                key,
                []
            )

            for polygon in polygons:

                for point in polygon:

                    point[0] = round(
                        point[0] / scale
                    )

                    point[1] = round(
                        point[1] / scale
                    )

        # --------------------------------------------------
        # Rectangular bounding boxes
        #
        # [x1, y1, x2, y2]
        # --------------------------------------------------

        boxes = data.get(
            "rec_boxes",
            []
        )

        for box in boxes:

            for index in range(4):

                box[index] = round(
                    box[index] / scale
                )

    # --------------------------------------------------
    # Restore the original image path.
    #
    # Because a NumPy array is passed to PaddleOCR,
    # PaddleOCR cannot know the original file path.
    # --------------------------------------------------

    data["input_path"] = original_image_path

    return data

# --------------------------------------------------
# Run OCR on a directory
# --------------------------------------------------

def run_ocr(image_dir, output_dir):

    sample_result = None
    sample_image = None

    for image_file in sorted(os.listdir(image_dir)):

        if not image_file.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):
            continue

        image_path = os.path.join(
            image_dir,
            image_file
        )

        file_id = os.path.splitext(image_file)[0]

        output_path = os.path.join(
            output_dir,
            f"{file_id}.json"
        )

        print(f"Processing: {image_file}")

        # --------------------------------------------------
        # Prepare image
        # --------------------------------------------------
        (
            ocr_image_path,
            scale,
            temp_path
        ) = prepare_image(
            image_path
        )

        result = ocr.predict(
            ocr_image_path
        )

        # Keep the sample OCR result to inspect
        # the actual structure returned by PaddleOCR.
        if sample_result is None:

            sample_result = result
            sample_image = image_file

        # --------------------------------------------------
        # Process each result item
        # --------------------------------------------------

        # Save the OCR result.
        for result_item in result:

            # --------------------------------------------------
            # Save PaddleOCR's normal JSON representation
            #
            # This gives a normal Python JSON structure
            # containing all the fields PaddleOCR returned.
            # --------------------------------------------------

            result_item.save_to_json(output_path)

            print(f"Saved: {output_path}")

            # Remove temporary resized image.
            if temp_path is not None:

                os.remove(temp_path)

            # --------------------------------------------------
            # Load the saved JSON
            # --------------------------------------------------

            with open(output_path, "r", encoding="utf-8") as f:

                data = json.load(f)

            # --------------------------------------------------
            # Convert coordinates back to ORIGINAL image space
            # --------------------------------------------------

            data = restore_coordinates(data, scale, image_path)

            # --------------------------------------------------
            # Save the corrected OCR result
            # --------------------------------------------------

            with open(output_path, "w", encoding="utf-8") as f:

                json.dump(data, f, indent=4, ensure_ascii=False)

        print(f"Saved: {output_path}")

    # --------------------------------------------------
    # Display one OCR result for inspection
    # --------------------------------------------------

    if sample_result is not None:

        print("\n" + "=" * 80)
        print("SAMPLE OCR OUTPUT")
        print("=" * 80)

        print(f"Image: {sample_image}\n")

        for result_item in sample_result:
            result_item.print()

        print("=" * 80)

# --------------------------------------------------
# Main
# --------------------------------------------------

print("\nRunning OCR on training images...")
run_ocr(TRAIN_IMAGE_DIR, TRAIN_OUTPUT_DIR)

print("\nRunning OCR on test images...")
run_ocr(TEST_IMAGE_DIR, TEST_OUTPUT_DIR)

print("\nOCR processing complete.")