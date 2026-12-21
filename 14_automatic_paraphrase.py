
from pathlib import Path
import re
import time
import json
import pandas as pd
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)

# ============================================================
# FILE 14 UPDATED
# Safer Paraphrase Candidate Generation
# ============================================================

ROOT = Path(__file__).resolve().parent

INPUT_FILE = (
    ROOT / "data" / "processed" /
    "pcr_paraphrase_workbook.csv"
)

OUTPUT_FILE = (
    ROOT / "data" / "processed" /
    "pcr_paraphrase_workbook_automatic_v2.csv"
)

REPORT_FILE = (
    ROOT / "reports" /
    "file14_v2_report.txt"
)

MODEL_NAME = "Vamsi/T5_Paraphrase_Paws"

DEVICE = "cpu"

MAX_INPUT_TOKENS = 220
MAX_NEW_TOKENS = 256

SAVE_EVERY = 5

REQUIRED_COLUMNS = [
    "pair_id",
    "pair_role",
    "original_split",
    "label",
    "source",
    "original_text",
    "paraphrase_text",
    "review_status",
    "review_notes"
]


# ============================================================
# PROTECT IMPORTANT VALUES
# ============================================================

PROTECTED_PATTERNS = [
    r"https?://[^\s<>\"']+",

    r"www\.[^\s<>\"']+",

    r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",

    r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",

    r"\b\d{1,2}:\d{2}(?:\s?[AP]M)?\b",

    r"\b(?:USD|EUR|GBP|EGP|\$|€|£)\s?\d[\d,]*(?:\.\d+)?\b",
]


def protect_text(text):

    matches = []

    pattern = re.compile(
        "|".join(f"(?:{p})" for p in PROTECTED_PATTERNS),
        re.I
    )

    def replace(match):

        token = f"ZXQPROTECT{len(matches):04d}QXZ"

        matches.append(
            (token, match.group(0))
        )

        return token

    protected_text = pattern.sub(
        replace,
        text
    )

    return protected_text, matches


def restore_text(text, protected):

    for token, value in protected:

        if token not in text:

            return None, (
                f"Protected value was lost: {value[:60]}"
            )

        text = text.replace(
            token,
            value
        )

    return text, ""


# ============================================================
# SPLIT LONG EMAILS INTO SMALL CHUNKS
# ============================================================

def split_chunks(text, tokenizer):

    units = re.split(
        r"(?<=[.!?])\s+|\n+",
        text
    )

    units = [
        item.strip()
        for item in units
        if item.strip()
    ]

    chunks = []

    current = ""

    for unit in units:

        candidate = (
            current + "\n" + unit
        ).strip() if current else unit

        token_count = len(
            tokenizer.encode(
                candidate,
                add_special_tokens=True
            )
        )

        if token_count <= MAX_INPUT_TOKENS:

            current = candidate

            continue

        if current:

            chunks.append(current)

            current = ""

        unit_tokens = len(
            tokenizer.encode(
                unit,
                add_special_tokens=True
            )
        )

        if unit_tokens <= MAX_INPUT_TOKENS:

            current = unit

        else:

            words = unit.split()

            part = ""

            for word in words:

                candidate = (
                    part + " " + word
                ).strip()

                token_count = len(
                    tokenizer.encode(
                        candidate,
                        add_special_tokens=True
                    )
                )

                if token_count <= MAX_INPUT_TOKENS:

                    part = candidate

                else:

                    if part:

                        chunks.append(part)

                    part = word

            current = part

    if current:

        chunks.append(current)

    return chunks


# ============================================================
# GENERATE ONE PARAPHRASE CHUNK
# ============================================================

def generate_chunk(chunk, tokenizer, model):

    prompt = "paraphrase: " + chunk

    encoded = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=False
    )

    if encoded["input_ids"].shape[1] > MAX_INPUT_TOKENS + 10:

        raise ValueError(
            "Input chunk exceeded configured token limit."
        )

    with torch.no_grad():

        generated = model.generate(
            **encoded,

            max_new_tokens=MAX_NEW_TOKENS,

            num_beams=4,

            do_sample=False,

            num_return_sequences=1,

            early_stopping=True
        )

    result = tokenizer.decode(
        generated[0],
        skip_special_tokens=True
    )

    return result.strip()


# ============================================================
# VALIDATE GENERATED OUTPUT
# ============================================================

def make_candidate(original, tokenizer, model):

    protected_text, protected = protect_text(
        original
    )

    chunks = split_chunks(
        protected_text,
        tokenizer
    )

    if not chunks:

        return "", "No text chunks were produced."

    outputs = []

    for chunk in chunks:

        result = generate_chunk(
            chunk,
            tokenizer,
            model
        )

        low = result.lower().strip()

        if not result:

            return "", "Model returned empty output."

        if low.startswith((
            "rewrite the following",
            "paraphrase the following",
            "using different natural wording",
            "rewrite this text"
        )):

            return "", "Model returned instruction text."

        outputs.append(result)

    combined = "\n".join(outputs)

    restored, error = restore_text(
        combined,
        protected
    )

    if restored is None:

        return "", error

    original_words = max(
        1,
        len(original.split())
    )

    output_words = len(
        restored.split()
    )

    ratio = output_words / original_words

    if ratio < 0.35:

        return "", (
            f"Candidate too short. Word ratio={ratio:.2f}"
        )

    if ratio > 2.5:

        return "", (
            f"Candidate unexpectedly long. Word ratio={ratio:.2f}"
        )

    return restored, ""


# ============================================================
# MAIN
# ============================================================

def main():

    started = time.time()

    print("=" * 65)
    print("PHISHGUARD AI - FILE 14 UPDATED")
    print("=" * 65)

    # --------------------------------------------------------
    # Check input
    # --------------------------------------------------------

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Original workbook not found:\n{INPUT_FILE}"
        )

    df = pd.read_csv(
        INPUT_FILE,
        dtype=str,
        keep_default_na=False
    )

    missing = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing required columns: {missing}"
        )

    original = df.copy(deep=True)

    # --------------------------------------------------------
    # Ignore previous generated paraphrases
    # --------------------------------------------------------

    df["paraphrase_text"] = ""

    df["review_status"] = "NOT_REVIEWED"

    df["review_notes"] = ""

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    print("\nLoading paraphrase model...")

    print("Model:", MODEL_NAME)

    print("Device: CPU")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME
    )

    model.to(DEVICE)

    model.eval()

    print("Model loaded successfully.")

    # --------------------------------------------------------
    # Counters
    # --------------------------------------------------------

    generated_count = 0

    rejected_count = 0

    error_count = 0

    total = len(df)

    # --------------------------------------------------------
    # Process dataset
    # --------------------------------------------------------

    for i, row in df.iterrows():

        role = row["pair_role"].strip().upper()

        source = row["original_text"].strip()

        print(
            f"\nProcessing {i + 1}/{total}"
            f" | ID: {row['pair_id']}"
            f" | Role: {role}"
        )

        if role not in (
            "PCR_TRAIN",
            "PARAPHRASE_TEST"
        ):

            df.at[i, "review_notes"] = (
                "REJECTED: Unexpected pair_role."
            )

            rejected_count += 1

        elif not source:

            df.at[i, "review_notes"] = (
                "REJECTED: Original text is empty."
            )

            rejected_count += 1

        else:

            try:

                candidate, reason = make_candidate(
                    source,
                    tokenizer,
                    model
                )

                if reason:

                    df.at[i, "review_notes"] = (
                        "REJECTED: " + reason
                    )

                    rejected_count += 1

                    print("Rejected:", reason)

                else:

                    df.at[i, "paraphrase_text"] = candidate

                    df.at[i, "review_notes"] = (
                        "Generated candidate. "
                        "Human semantic review required. "
                        "Not automatically approved."
                    )

                    generated_count += 1

                    print("Candidate generated.")

            except Exception as exc:

                df.at[i, "review_notes"] = (
                    "GENERATION_ERROR: "
                    + str(exc).replace("\n", " ")[:250]
                )

                error_count += 1

                print("Generation error:", exc)

        # ----------------------------------------------------
        # Save progress
        # ----------------------------------------------------

        if (i + 1) % SAVE_EVERY == 0:

            OUTPUT_FILE.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            df.to_csv(
                OUTPUT_FILE,
                index=False,
                encoding="utf-8-sig"
            )

            print(
                f"\nProgress: {i + 1}/{total}"
                f" | Generated: {generated_count}"
                f" | Rejected: {rejected_count}"
                f" | Errors: {error_count}"
            )

    # ========================================================
    # FINAL SAVE
    # ========================================================

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # INTEGRITY CHECK
    # ========================================================

    integrity_columns = [
        "pair_id",
        "pair_role",
        "original_split",
        "label",
        "source",
        "original_text"
    ]

    integrity_ok = all(
        df[column].tolist()
        ==
        original[column].tolist()
        for column in integrity_columns
    )

    # ========================================================
    # REPORT
    # ========================================================

    role_counts = (
        df["pair_role"]
        .value_counts()
        .to_dict()
    )

    status_counts = (
        df["review_status"]
        .value_counts()
        .to_dict()
    )

    elapsed = time.time() - started

    report = [

        "FILE 14 V2 REPORT",

        "=" * 50,

        f"Input: {INPUT_FILE}",

        f"Output: {OUTPUT_FILE}",

        f"Model: {MODEL_NAME}",

        "Device: CPU",

        f"Total rows: {len(df)}",

        f"Generated candidates: {generated_count}",

        f"Rejected: {rejected_count}",

        f"Generation errors: {error_count}",

        (
            "Integrity check: PASSED"
            if integrity_ok
            else "Integrity check: FAILED"
        ),

        f"Pair roles: {json.dumps(role_counts)}",

        f"Review statuses: {json.dumps(status_counts)}",

        f"Elapsed seconds: {elapsed:.1f}",

        "",

        "IMPORTANT:",

        "All candidates remain NOT_REVIEWED.",

        "No automatic approval is performed.",

        "Human semantic review is mandatory.",

        "PCR_TRAIN can be used for training only after approval.",

        "PARAPHRASE_TEST is evaluation-only.",

        "Never use PARAPHRASE_TEST for training or tuning.",

        "Protected values check does not prove semantic equivalence.",

        "Chunking can affect coherence and meaning.",

        "Inspect candidates before using them in experiments."

    ]

    REPORT_FILE.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 65)

    print("FILE 14 V2 FINISHED")

    print("=" * 65)

    print("Total rows:", len(df))

    print("Generated candidates:", generated_count)

    print("Rejected:", rejected_count)

    print("Generation errors:", error_count)

    print(
        "Integrity check:",
        "PASSED" if integrity_ok else "FAILED"
    )

    print("\nOutput file:")

    print(OUTPUT_FILE)

    print("\nReport file:")

    print(REPORT_FILE)

    print("\nAll candidates remain NOT_REVIEWED.")


if __name__ == "__main__":

    main()
