import pandas as pd
import csv

# Convert the coordinates as per pipeline requirement
# SROIE contains coordinates of all the four vertices
# This pipeline needs just top right and bottom left coordinates

def load_sroie_document(tsv_file, include_labels=True):

    # Preserve OCR strings such as "N/A" by disabling Pandas' default NA parsing (i.e keep_default_na=False)
    df = pd.read_csv(tsv_file, sep="\t", header=None, quoting=csv.QUOTE_NONE, keep_default_na=False)

    # SROIE TSV always contains:
    # (x1,y1) (x2,y2) (x3,y3) (x4,y4) OCR-text Label
    df.columns = ["x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4", "text", "label"]

    # Handling missing values from dataset
    # Replacing None with blank "" which will be later removed
    df["text"] = df["text"].fillna("")

    # Convert the text column into string and remove whitespaces
    df["text"] = df["text"].astype(str)
    df["text"] = df["text"].str.strip()

    # Remove the blank strings like ""
    df = df[df["text"] != ""]

    # Convert polygon -> bounding box
    df = df[["x1", "y1", "x3", "y3", "text", "label"]]

    # Training data TSV [rename (x3,y3) as (x2,y2)]
    df.columns = ["x1", "y1", "x2", "y2", "text", "label"]
    
    if not include_labels:

        # Testing data TSV
        df = df.drop(columns=["label"])

    return df