from pathlib import Path
import re
import unicodedata
import difflib
import os

import pandas as pd
import streamlit as st


# ============================================================
# 1. PROJECT PATHS AND SETTINGS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

QUEUE_FILE = (
    PROJECT_ROOT
    / "data"
    / "interim"
    / "near_duplicate_review_queue.csv"
)

DATASET_FILES = {
    "A_PRIMARY_CLEAN": (
        PROJECT_ROOT / "data" / "processed"
        / "phishing_emails_clean.csv"
    ),
    "B_IBM_TRAIN": (
        PROJECT_ROOT / "data" / "raw"
        / "ibm_phishing_dataset.csv"
    ),
    "B_IBM_TEST": (
        PROJECT_ROOT / "data" / "raw"
        / "ibm_phishing_test.csv"
    ),
    "C_E_PHISHGEN": (
        PROJECT_ROOT / "data" / "raw"
        / "e_phishgen_dataset.csv"
    ),
}

AUTO_LABELS = [
    "EXACT_DUPLICATE",
    "NEAR_DUPLICATE",
    "SAME_TEMPLATE",
    "NOT_DUPLICATE",
    "UNCERTAIN",
]

CONSISTENCY_LABELS = [
    "SAME",
    "CONFLICT",
    "UNKNOWN",
]


# ============================================================
# 2. GENERAL HELPERS
# ============================================================

def safe_text(value):

    if value is None:
        return ""

    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass

    return str(value)


def safe_float(value, default=0.0):

    try:
        result = float(value)

        if pd.isna(result):
            return default

        return result

    except (TypeError, ValueError):
        return default


def normalize_text(value):

    text = safe_text(value)

    text = unicodedata.normalize("NFKC", text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def normalize_for_similarity(value):

    text = normalize_text(value)

    text = re.sub(
        r"https?://\S+|www\.\S+",
        " URL ",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(
        r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
        " EMAIL ",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def word_jaccard(text_a, text_b):

    words_a = set(
        normalize_for_similarity(text_a).split()
    )

    words_b = set(
        normalize_for_similarity(text_b).split()
    )

    if not words_a or not words_b:
        return 0.0

    return len(words_a & words_b) / len(words_a | words_b)


def sequence_similarity(text_a, text_b):

    a = normalize_for_similarity(text_a)
    b = normalize_for_similarity(text_b)

    if not a or not b:
        return 0.0

    return difflib.SequenceMatcher(
        None,
        a,
        b,
    ).ratio()


def length_ratio(text_a, text_b):

    a = normalize_for_similarity(text_a)
    b = normalize_for_similarity(text_b)

    if not a or not b:
        return 0.0

    return min(len(a), len(b)) / max(len(a), len(b))


def normalize_row_id(value):

    text = safe_text(value).strip()

    try:
        number = float(text)

        if number.is_integer():
            return str(int(number))

    except (TypeError, ValueError):
        pass

    return text


# ============================================================
# 3. ORIGINAL DATASET LOADING
# ============================================================

@st.cache_data(show_spinner=False)
def load_source_dataset(dataset_name):

    path = DATASET_FILES.get(dataset_name)

    if path is None or not path.exists():
        return None

    return pd.read_csv(
        path,
        low_memory=False,
        encoding="utf-8",
        on_bad_lines="skip",
    )


def get_original_email(dataset_name, row_id):

    df = load_source_dataset(dataset_name)

    if df is None or df.empty:

        raise ValueError(
            f"Dataset not found or empty: {dataset_name}"
        )

    # Dataset A: row_id is positional
    if dataset_name == "A_PRIMARY_CLEAN":

        position = int(float(row_id))

        if position < 0 or position >= len(df):

            raise IndexError(
                f"Invalid A dataset row position: {row_id}"
            )

        row = df.iloc[position]

        return (
            safe_text(row.get("Email Text")),
            safe_text(row.get("Email Type")),
        )

    # IBM: row_id refers to the original index column
    if dataset_name in [
        "B_IBM_TRAIN",
        "B_IBM_TEST",
    ]:

        if "index" in df.columns:

            target_id = normalize_row_id(row_id)

            numeric_ids = pd.to_numeric(
                df["index"],
                errors="coerce",
            )

            try:
                target_number = float(target_id)

                matches = df[
                    numeric_ids == target_number
                ]

            except ValueError:

                matches = df[
                    df["index"].astype(str).str.strip()
                    == target_id
                ]

            if matches.empty:

                raise IndexError(
                    f"IBM index not found: {row_id}"
                )

            row = matches.iloc[0]

        else:

            position = int(float(row_id))
            row = df.iloc[position]

        return (
            safe_text(row.get("message")),
            safe_text(row.get("Classify")),
        )

    # E-PhishGen: row_id is positional in original CSV
    if dataset_name == "C_E_PHISHGEN":

        position = int(float(row_id))

        if position < 0 or position >= len(df):

            raise IndexError(
                f"Invalid E-PhishGen row position: {row_id}"
            )

        row = df.iloc[position]

        subject = safe_text(row.get("Subject"))
        body = safe_text(row.get("Body"))

        return (
            (subject + "\n\n" + body).strip(),
            safe_text(row.get("type")),
        )

    raise ValueError(
        f"Unsupported dataset: {dataset_name}"
    )


# ============================================================
# 4. ORIGINAL LABEL NORMALIZATION
# ============================================================

def normalize_original_label(dataset_name, raw_label):

    value = safe_text(raw_label).strip().lower()

    if not value or value in ["nan", "none", "null"]:
        return "UNKNOWN"

    value = re.sub(r"\s+", " ", value)

    if dataset_name == "A_PRIMARY_CLEAN":

        if value in [
            "safe email",
            "safe",
            "legitimate",
            "legit",
            "normal",
            "ham",
        ]:
            return "LEGITIMATE"

        if value in [
            "phishing email",
            "phishing",
            "phish",
            "spam",
        ]:
            return "PHISHING"

        return "UNKNOWN"

    if dataset_name in [
        "B_IBM_TRAIN",
        "B_IBM_TEST",
    ]:

        if value in [
            "normal",
            "safe",
            "legitimate",
            "legit",
            "ham",
        ]:
            return "LEGITIMATE"

        if value in [
            "phishing",
            "phish",
            "spam",
        ]:
            return "PHISHING"

        return "UNKNOWN"

    if dataset_name == "C_E_PHISHGEN":

        if value in ["0", "0.0"]:
            return "LEGITIMATE"

        if value in ["1", "1.0"]:
            return "PHISHING"

        return "UNKNOWN"

    return "UNKNOWN"


def determine_label_consistency(label_a, label_b):

    if (
        label_a == "UNKNOWN"
        or label_b == "UNKNOWN"
    ):
        return "UNKNOWN"

    if label_a == label_b:
        return "SAME"

    return "CONFLICT"


# ============================================================
# 5. AUTOMATIC SIMILARITY CLASSIFICATION
# ============================================================

def classify_pair(text_a, text_b):

    normalized_a = normalize_for_similarity(text_a)
    normalized_b = normalize_for_similarity(text_b)

    if not normalized_a or not normalized_b:

        return (
            "UNCERTAIN",
            0.0,
            "One or both original emails are empty.",
        )

    if normalized_a == normalized_b:

        return (
            "EXACT_DUPLICATE",
            100.0,
            "Normalized email contents are identical.",
        )

    seq = sequence_similarity(text_a, text_b)
    jac = word_jaccard(text_a, text_b)
    ratio = length_ratio(text_a, text_b)

    # Very strong textual similarity
    if (
        seq >= 0.95
        and jac >= 0.90
        and ratio >= 0.85
    ):

        return (
            "NEAR_DUPLICATE",
            round(seq * 100, 2),
            (
                "Very high sequence similarity, "
                "word overlap, and comparable lengths."
            ),
        )

    # Strong word overlap
    if jac >= 0.85 and ratio >= 0.50:

        return (
            "NEAR_DUPLICATE",
            round(jac * 100, 2),
            (
                "High word overlap and "
                "comparable email lengths."
            ),
        )

    # Shared template or substantial wording
    if jac >= 0.65:

        return (
            "SAME_TEMPLATE",
            round(jac * 100, 2),
            (
                "Emails share substantial wording "
                "or template structure."
            ),
        )

    # Clearly different messages
    if seq < 0.40 and jac < 0.35:

        return (
            "NOT_DUPLICATE",
            round(((seq + jac) / 2) * 100, 2),
            "Low similarity between email contents.",
        )

    # No confident automatic decision
    return (
        "UNCERTAIN",
        round(((seq + jac) / 2) * 100, 2),
        (
            "Similarity evidence is inconclusive. "
            "The automatic system cannot confidently "
            "assign a duplicate category."
        ),
    )


# ============================================================
# 6. QUEUE LOADING AND SAVING
# ============================================================

def load_review_queue():

    if not QUEUE_FILE.exists():

        raise FileNotFoundError(
            f"Review queue not found: {QUEUE_FILE}"
        )

    df = pd.read_csv(
        QUEUE_FILE,
        low_memory=False,
        encoding="utf-8",
    )

    required_columns = [
        "dataset_a",
        "dataset_b",
        "row_id_a",
        "row_id_b",
        "similarity_percentage",
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Queue is missing required columns: {missing}"
        )

    return df


def ensure_columns(df):

    defaults = {
        "auto_review_label": "",
        "auto_confidence": 0.0,
        "auto_review_reason": "",
        "auto_review_status": "NOT_ANALYZED",

        "original_label_a": "",
        "original_label_b": "",
        "normalized_label_a": "",
        "normalized_label_b": "",
        "label_consistency": "",
        "label_consistency_reason": "",

        # Keep old human-review columns for compatibility.
        # The automatic app will not modify them.
        "review_label": "",
        "review_notes": "",
        "review_status": "NOT_REVIEWED",
    }

    for column, default in defaults.items():

        if column not in df.columns:

            df[column] = default

        elif isinstance(default, str):

            df[column] = (
                df[column]
                .astype("object")
                .where(df[column].notna(), "")
            )

    return df


def save_review_queue(df):

    QUEUE_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp_file = QUEUE_FILE.with_name(
        QUEUE_FILE.stem + ".tmp.csv"
    )

    df.to_csv(
        temp_file,
        index=False,
        encoding="utf-8-sig",
    )

    os.replace(
        temp_file,
        QUEUE_FILE,
    )


# ============================================================
# 7. ORIGINAL LABEL CONSISTENCY ANALYSIS
# ============================================================

def calculate_pair_label_consistency(row):

    dataset_a = safe_text(row["dataset_a"])
    dataset_b = safe_text(row["dataset_b"])

    row_id_a = row["row_id_a"]
    row_id_b = row["row_id_b"]

    try:

        _, raw_label_a = get_original_email(
            dataset_a,
            row_id_a,
        )

        normalized_a = normalize_original_label(
            dataset_a,
            raw_label_a,
        )

        error_a = ""

    except Exception as exc:

        raw_label_a = ""
        normalized_a = "UNKNOWN"
        error_a = str(exc)

    try:

        _, raw_label_b = get_original_email(
            dataset_b,
            row_id_b,
        )

        normalized_b = normalize_original_label(
            dataset_b,
            raw_label_b,
        )

        error_b = ""

    except Exception as exc:

        raw_label_b = ""
        normalized_b = "UNKNOWN"
        error_b = str(exc)

    consistency = determine_label_consistency(
        normalized_a,
        normalized_b,
    )

    if error_a or error_b:

        reason = (
            f"Source lookup issue. "
            f"A: {error_a or 'OK'} | "
            f"B: {error_b or 'OK'}"
        )

    elif consistency == "SAME":

        reason = (
            "Both datasets assign the same normalized class."
        )

    elif consistency == "CONFLICT":

        reason = (
            "The two source datasets assign different classes."
        )

    else:

        reason = (
            "At least one original label is missing "
            "or unrecognized."
        )

    return {
        "original_label_a": raw_label_a,
        "original_label_b": raw_label_b,
        "normalized_label_a": normalized_a,
        "normalized_label_b": normalized_b,
        "label_consistency": consistency,
        "label_consistency_reason": reason,
    }


def run_label_consistency_analysis(df, force=False):

    df = ensure_columns(df)

    total = len(df)

    progress = st.progress(0)
    status = st.empty()

    for position, index in enumerate(df.index):

        existing_reason = safe_text(
            df.at[index, "label_consistency_reason"]
        ).strip()

        existing_a = safe_text(
            df.at[index, "original_label_a"]
        ).strip()

        existing_b = safe_text(
            df.at[index, "original_label_b"]
        ).strip()

        already_analyzed = (
            existing_reason != ""
            and existing_a != ""
            and existing_b != ""
        )

        if not force and already_analyzed:

            progress.progress(
                (position + 1) / max(total, 1)
            )
            continue

        result = calculate_pair_label_consistency(
            df.loc[index]
        )

        for column, value in result.items():
            df.at[index, column] = value

        progress.progress(
            (position + 1) / max(total, 1)
        )

        status.text(
            f"Label consistency: {position + 1}/{total}"
        )

        if (position + 1) % 25 == 0:
            save_review_queue(df)

    save_review_queue(df)

    progress.empty()
    status.empty()

    return df


# ============================================================
# 8. AUTOMATIC SIMILARITY REVIEW
# ============================================================

def run_automatic_review(df, force=False):

    df = ensure_columns(df)

    total = len(df)

    progress = st.progress(0)
    status = st.empty()

    for position, index in enumerate(df.index):

        current_status = safe_text(
            df.at[index, "auto_review_status"]
        )

        if (
            not force
            and current_status == "COMPLETED"
        ):

            progress.progress(
                (position + 1) / max(total, 1)
            )
            continue

        try:

            text_a, _ = get_original_email(
                df.at[index, "dataset_a"],
                df.at[index, "row_id_a"],
            )

            text_b, _ = get_original_email(
                df.at[index, "dataset_b"],
                df.at[index, "row_id_b"],
            )

            label, confidence, reason = classify_pair(
                text_a,
                text_b,
            )

            df.at[index, "auto_review_label"] = label
            df.at[index, "auto_confidence"] = confidence
            df.at[index, "auto_review_reason"] = reason
            df.at[index, "auto_review_status"] = "COMPLETED"

        except Exception as exc:

            df.at[index, "auto_review_label"] = "UNCERTAIN"
            df.at[index, "auto_confidence"] = 0.0
            df.at[index, "auto_review_reason"] = (
                f"Analysis error: {exc}"
            )
            df.at[index, "auto_review_status"] = "ERROR"

        progress.progress(
            (position + 1) / max(total, 1)
        )

        status.text(
            f"Automatic review: {position + 1}/{total}"
        )

        if (position + 1) % 25 == 0:
            save_review_queue(df)

    save_review_queue(df)

    progress.empty()
    status.empty()

    return df


# ============================================================
# 9. EMAIL DISPLAY
# ============================================================

def display_original_email(dataset_name, row_id):

    try:

        email_text, original_label = get_original_email(
            dataset_name,
            row_id,
        )

        st.caption(
            f"Original dataset label: {original_label}"
        )

        st.text_area(
            "Original email content",
            value=email_text,
            height=250,
            disabled=True,
            key=f"email_{dataset_name}_{row_id}",
        )

    except Exception as exc:

        st.error(
            f"Could not load original email: {exc}"
        )


# ============================================================
# 10. STREAMLIT PAGE
# ============================================================

st.set_page_config(
    page_title="PhishGuard AI - Automatic Review",
    page_icon="🔍",
    layout="wide",
)

st.title("🔍 PhishGuard AI")

st.subheader(
    "Automatic Near-Duplicate and Label Consistency Analysis"
)

st.caption(
    "Automatically analyze similar emails and compare "
    "their original dataset labels. No human decisions "
    "are required."
)


# ============================================================
# 11. LOAD QUEUE
# ============================================================

try:

    if (
        "queue_df" not in st.session_state
        or st.session_state.get("refresh_queue", False)
    ):

        st.session_state.queue_df = ensure_columns(
            load_review_queue()
        )

        st.session_state.refresh_queue = False

    df = ensure_columns(
        st.session_state.queue_df
    )

except Exception as exc:

    st.error(str(exc))
    st.stop()


# ============================================================
# 12. AUTOMATICALLY RUN MISSING ANALYSES
# ============================================================

needs_auto_analysis = (
    df["auto_review_status"]
    .fillna("")
    .astype(str)
    .ne("COMPLETED")
    .any()
)

needs_label_analysis = (
    df["label_consistency_reason"]
    .fillna("")
    .astype(str)
    .str.strip()
    .eq("")
    .any()
)

if needs_auto_analysis or needs_label_analysis:

    with st.spinner(
        "Running missing automatic analyses..."
    ):

        if needs_auto_analysis:

            df = run_automatic_review(
                df,
                force=False,
            )

        if needs_label_analysis:

            df = run_label_consistency_analysis(
                df,
                force=False,
            )

        st.session_state.queue_df = df


# ============================================================
# 13. METRICS
# ============================================================

total_pairs = len(df)

auto_completed = (
    df["auto_review_status"] == "COMPLETED"
).sum()

auto_errors = (
    df["auto_review_status"] == "ERROR"
).sum()

auto_uncertain = (
    df["auto_review_label"] == "UNCERTAIN"
).sum()

same_count = (
    df["label_consistency"] == "SAME"
).sum()

conflict_count = (
    df["label_consistency"] == "CONFLICT"
).sum()

unknown_count = (
    df["label_consistency"] == "UNKNOWN"
).sum()

exact_count = (
    df["auto_review_label"] == "EXACT_DUPLICATE"
).sum()

near_count = (
    df["auto_review_label"] == "NEAR_DUPLICATE"
).sum()

template_count = (
    df["auto_review_label"] == "SAME_TEMPLATE"
).sum()

not_duplicate_count = (
    df["auto_review_label"] == "NOT_DUPLICATE"
).sum()


st.markdown("## Automatic Review Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Total Pairs",
    total_pairs,
)

c2.metric(
    "Automatically Analyzed",
    auto_completed,
)

c3.metric(
    "Automatic Uncertain",
    auto_uncertain,
)

c4.metric(
    "Analysis Errors",
    auto_errors,
)


st.markdown("## Automatic Classification Results")

c1, c2, c3 = st.columns(3)

c1.metric(
    "Exact Duplicates",
    exact_count,
)

c2.metric(
    "Near Duplicates",
    near_count,
)

c3.metric(
    "Same Template",
    template_count,
)

c1, c2 = st.columns(2)

c1.metric(
    "Not Duplicate",
    not_duplicate_count,
)

c2.metric(
    "Uncertain",
    auto_uncertain,
)


st.markdown("## Original Label Consistency")

c1, c2, c3 = st.columns(3)

c1.metric(
    "Same Meaning",
    same_count,
)

c2.metric(
    "True Conflicts",
    conflict_count,
)

c3.metric(
    "Unknown Labels",
    unknown_count,
)

if total_pairs:

    st.caption(
        f"Label conflict rate: "
        f"{conflict_count / total_pairs * 100:.2f}% "
        "(based on all queue pairs)"
    )


# ============================================================
# 14. SIDEBAR CONTROLS
# ============================================================

st.sidebar.header("Automatic Review Controls")

auto_filter = st.sidebar.selectbox(
    "Automatic Classification",
    ["ALL"] + AUTO_LABELS,
)

consistency_filter = st.sidebar.selectbox(
    "Original Label Consistency",
    ["ALL"] + CONSISTENCY_LABELS,
)

st.sidebar.divider()

if st.sidebar.button("Refresh Queue from CSV"):

    st.session_state.queue_df = ensure_columns(
        load_review_queue()
    )

    st.session_state.selected_position = 0

    st.rerun()


if st.sidebar.button("Recalculate Label Consistency"):

    with st.spinner(
        "Recalculating original labels..."
    ):

        df = run_label_consistency_analysis(
            df,
            force=True,
        )

        st.session_state.queue_df = df

    st.success(
        "Original label consistency recalculated."
    )

    st.rerun()


if st.sidebar.button("Re-run Automatic Similarity Review"):

    with st.spinner(
        "Re-running automatic similarity analysis..."
    ):

        df = run_automatic_review(
            df,
            force=True,
        )

        st.session_state.queue_df = df

    st.success(
        "Automatic similarity analysis completed."
    )

    st.rerun()


# ============================================================
# 15. FILTER QUEUE
# ============================================================

filtered = df.copy()

if auto_filter != "ALL":

    filtered = filtered[
        filtered["auto_review_label"] == auto_filter
    ]

if consistency_filter != "ALL":

    filtered = filtered[
        filtered["label_consistency"] == consistency_filter
    ]


st.markdown("## Pair Explorer")

if filtered.empty:

    st.warning(
        "No pairs match the selected filters."
    )

    st.stop()


filtered_indices = filtered.index.tolist()

if "selected_position" not in st.session_state:

    st.session_state.selected_position = 0

st.session_state.selected_position = min(
    st.session_state.selected_position,
    len(filtered_indices) - 1,
)


nav1, nav2, nav3 = st.columns([1, 2, 1])

with nav1:

    if st.button(
        "⬅ Previous",
        disabled=st.session_state.selected_position <= 0,
    ):

        st.session_state.selected_position -= 1
        st.rerun()


with nav2:

    st.markdown(
        f"<div style='text-align:center'>"
        f"Pair {st.session_state.selected_position + 1} "
        f"of {len(filtered_indices)} filtered pairs"
        f"</div>",
        unsafe_allow_html=True,
    )


with nav3:

    if st.button(
        "Next ➡",
        disabled=(
            st.session_state.selected_position
            >= len(filtered_indices) - 1
        ),
    ):

        st.session_state.selected_position += 1
        st.rerun()


selected_index = filtered_indices[
    st.session_state.selected_position
]

pair = df.loc[selected_index]


# ============================================================
# 16. CURRENT PAIR INFORMATION
# ============================================================

st.divider()

st.markdown("### Current Pair")

info1, info2, info3 = st.columns(3)

info1.metric(
    "TF-IDF Similarity",
    f"{safe_float(pair.get('similarity_percentage')):.2f}%",
)

info2.metric(
    "Automatic Result",
    safe_text(pair.get("auto_review_label")),
)

info3.metric(
    "Heuristic Confidence",
    f"{safe_float(pair.get('auto_confidence')):.2f}",
)


st.write(
    f"**Comparison Group:** "
    f"{safe_text(pair.get('comparison_group', 'N/A'))}"
)

st.write(
    f"**Dataset A:** {safe_text(pair['dataset_a'])} "
    f"— Row ID: {safe_text(pair['row_id_a'])}"
)

st.write(
    f"**Dataset B:** {safe_text(pair['dataset_b'])} "
    f"— Row ID: {safe_text(pair['row_id_b'])}"
)


# ============================================================
# 17. ORIGINAL LABEL CONSISTENCY DISPLAY
# ============================================================

st.markdown("### Original Label Analysis")

label_a, label_b = st.columns(2)

with label_a:

    st.markdown("**Dataset A**")

    st.write(
        f"Original label: "
        f"{safe_text(pair.get('original_label_a')) or 'Unknown'}"
    )

    st.write(
        f"Normalized label: "
        f"{safe_text(pair.get('normalized_label_a')) or 'UNKNOWN'}"
    )


with label_b:

    st.markdown("**Dataset B**")

    st.write(
        f"Original label: "
        f"{safe_text(pair.get('original_label_b')) or 'Unknown'}"
    )

    st.write(
        f"Normalized label: "
        f"{safe_text(pair.get('normalized_label_b')) or 'UNKNOWN'}"
    )


consistency = safe_text(
    pair.get("label_consistency")
)

if consistency == "SAME":

    st.success(
        "SAME — Both datasets assign the same normalized class."
    )

elif consistency == "CONFLICT":

    st.error(
        "CONFLICT — The original labels disagree."
    )

else:

    st.warning(
        "UNKNOWN — One or both original labels "
        "could not be normalized."
    )


st.caption(
    safe_text(
        pair.get("label_consistency_reason")
    )
)


# ============================================================
# 18. ORIGINAL EMAIL CONTENT
# ============================================================

st.markdown("### Email Contents")

email_col_a, email_col_b = st.columns(2)

with email_col_a:

    st.markdown("#### Dataset A")

    display_original_email(
        pair["dataset_a"],
        pair["row_id_a"],
    )


with email_col_b:

    st.markdown("#### Dataset B")

    display_original_email(
        pair["dataset_b"],
        pair["row_id_b"],
    )


# ============================================================
# 19. AUTOMATIC REVIEW DETAILS
# ============================================================

st.markdown("### Automatic Review Details")

st.write(
    safe_text(pair.get("auto_review_reason"))
)

st.caption(
    f"Automatic analysis status: "
    f"{safe_text(pair.get('auto_review_status'))}"
)


if "text_a_preview" in df.columns:

    with st.expander("Dataset A preview"):

        st.write(
            safe_text(pair.get("text_a_preview"))
        )


if "text_b_preview" in df.columns:

    with st.expander("Dataset B preview"):

        st.write(
            safe_text(pair.get("text_b_preview"))
        )


# ============================================================
# 20. AUTOMATIC REVIEW SUMMARY
# ============================================================

st.divider()

with st.expander("View Automatic Classification Summary"):

    summary = (
        df.groupby(
            [
                "dataset_a",
                "dataset_b",
                "auto_review_label",
            ],
            dropna=False,
        )
        .size()
        .reset_index(name="pairs")
    )

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True,
    )


with st.expander("View Label Consistency Summary"):

    summary = (
        df.groupby(
            [
                "dataset_a",
                "dataset_b",
                "label_consistency",
            ],
            dropna=False,
        )
        .size()
        .reset_index(name="pairs")
    )

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True,
    )


with st.expander("View Complete Automatic Review Queue"):

    display_columns = [
        "dataset_a",
        "dataset_b",
        "row_id_a",
        "row_id_b",
        "similarity_percentage",
        "auto_review_label",
        "auto_confidence",
        "auto_review_status",
        "normalized_label_a",
        "normalized_label_b",
        "label_consistency",
    ]

    available_columns = [
        col for col in display_columns
        if col in df.columns
    ]

    st.dataframe(
        df[available_columns],
        use_container_width=True,
        hide_index=True,
    )


# ============================================================
# 21. SAVE QUEUE
# ============================================================

if st.button("Save Current Queue"):

    save_review_queue(df)

    st.session_state.queue_df = df

    st.success(
        "All automatic results saved to the existing "
        "near_duplicate_review_queue.csv file."
    )


# ============================================================
# 22. FINAL NOTE
# ============================================================

st.caption(
    "Automatic similarity confidence is a heuristic score, "
    "not a calibrated probability. Similarity categories are "
    "rule-based estimates and do not establish semantic identity. "
    "Original label consistency compares source-dataset labels; "
    "it does not independently establish the true class. "
    "Legacy human-review columns are preserved but are not used "
    "by this automatic workflow."
)