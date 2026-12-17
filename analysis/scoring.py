"""
Questionnaire scoring for the PSWQ Interpretation study.

Handles item extraction, reverse scoring, subscale computation,
and attention check flagging.
"""

import numpy as np
import pandas as pd

# -- STICSA subscales --
# Item indices are 0-based after `extract_items()` converts raw responses.
# Cognitive items: 3,4,5,9,10,11,13,16,17,19 (1-indexed in the questionnaire)
STICSA_COGNITIVE = [
    2,
    3,
    4,
    8,
    9,
    10,
    12,
    15,
    16,
    18,
]  # agonized, approval, missing out, misfortune, thought, remembering, worst, busy, irrelevant, worry control
STICSA_SOMATIC = [
    0,
    1,
    5,
    6,
    7,
    11,
    13,
    14,
    17,
    19,
    20,
]  # heart, tense, dizzy, weak, trembly, face hot, stiff, dry throat, breathing, butterflies, clammy

# -- PSWQ reverse-scored items (1-indexed) --
# Items 1, 3, 8, 10, 11 are reverse-scored (1-indexed)
PSWQ_REVERSE = [0, 2, 7, 9, 10]
PSWQ_N_OPTIONS = 5  # 1-5

# -- RRQ Rumination Subscale (columns named rrs_*): reverse-scored items --
# Items 6, 9, 10 (1-indexed)
RRS_REVERSE = [5, 8, 9]
RRS_N_OPTIONS = 5  # 1-5

# Attention-check responses that count as a pass, on the task's 0-indexed
# response scale. As pre-registered (https://osf.io/7yzw2), the most correct
# and second most correct responses pass and all others fail. The STICSA check
# ("My hands have five fingers each.") is not used (see analysis/README.md).
ATTENTION_CHECK_PASSING = {
    # "I often worry about how difficult it would be a lottery winner."
    "pswq": {0, 1},  # "Not at all typical of me", "Rarely typical of me"
    # "My thoughts seem focused on one specific breed of dog."
    "ptq": {0, 1},  # "Never", "Rarely"
    # "I often take more than one breath per day."
    "rrs": {3, 4},  # "Agree", "Strongly Agree"
}


def reverse_score(value: int, n_options: int) -> int:
    """Reverse-score a single item. E.g., for 5-point scale (1-5): 1->5, 2->4, etc."""
    return (n_options + 1) - value


def extract_items(questionnaire_data: dict) -> dict[int, int]:
    """Extract item responses from a questionnaire data dict, converting string keys to int.
    Adds 1 to convert from 0-indexed to 1-indexed scale."""
    items = questionnaire_data.get("items", {})
    return {int(k): v + 1 for k, v in items.items()}


def score_sticsa(items: dict[int, int]) -> dict:
    """Score STICSA into total, cognitive, and somatic subscales."""
    cognitive = [items.get(i, np.nan) for i in STICSA_COGNITIVE]
    somatic = [items.get(i, np.nan) for i in STICSA_SOMATIC]
    all_items = [items.get(i, np.nan) for i in range(21)]
    return {
        "sticsa_total": np.nansum(all_items)
        if not all(np.isnan(all_items))
        else np.nan,
        "sticsa_cognitive": np.nansum(cognitive)
        if not all(np.isnan(cognitive))
        else np.nan,
        "sticsa_somatic": np.nansum(somatic) if not all(np.isnan(somatic)) else np.nan,
    }


def score_pswq(items: dict[int, int]) -> dict:
    """Score PSWQ with reverse scoring applied.

    Returns total and individual item scores (pswq_item_01 … pswq_item_16).
    """
    scored = {}
    result = {}
    for i in range(16):
        val = items.get(i, np.nan)
        if not np.isnan(val) and i in PSWQ_REVERSE:
            val = reverse_score(int(val), PSWQ_N_OPTIONS)
        scored[i] = val
        result[f"pswq_item_{i + 1:02d}"] = val
    total = (
        np.nansum(list(scored.values()))
        if not all(np.isnan(list(scored.values())))
        else np.nan
    )
    result["pswq_total"] = total
    return result


def score_ptq(items: dict[int, int]) -> dict:
    """Score PTQ (no reverse-scored items)."""
    all_items = [items.get(i, np.nan) for i in range(15)]
    # PTQ subscales: core (0-2), unproductiveness (3-4, 8-9, 13), mental capacity (5, 9-10, 14)
    # Only the total is scored; the subscales are not used
    return {
        "ptq_total": np.nansum(all_items) if not all(np.isnan(all_items)) else np.nan,
    }


def score_rrs(items: dict[int, int]) -> dict:
    """Score the RRQ Rumination Subscale (``rrs_total``) with reverse scoring applied."""
    scored = {}
    for i in range(12):
        val = items.get(i, np.nan)
        if not np.isnan(val) and i in RRS_REVERSE:
            val = reverse_score(int(val), RRS_N_OPTIONS)
        scored[i] = val
    total = (
        np.nansum(list(scored.values()))
        if not all(np.isnan(list(scored.values())))
        else np.nan
    )
    return {"rrs_total": total}


SCORERS = {
    "sticsa": score_sticsa,
    "pswq": score_pswq,
    "ptq": score_ptq,
    "rrs": score_rrs,
}


def check_attention(questionnaire_data: dict, questionnaire_id: str) -> bool:
    """Check whether a participant passed a questionnaire's attention check.

    The raw response passes only if it is one of the two most correct
    responses listed in ``ATTENTION_CHECK_PASSING``, as pre-registered. A
    missing response counts as a failure.

    Args:
        questionnaire_data: Raw questionnaire record, holding the response
            under ``attentionCheck.response``.
        questionnaire_id: Questionnaire key in ``ATTENTION_CHECK_PASSING``
            (``"pswq"``, ``"ptq"`` or ``"rrs"``).

    Returns:
        True if the check was passed, False if it was failed or missing.
    """
    response = questionnaire_data.get("attentionCheck", {}).get("response")
    return response in ATTENTION_CHECK_PASSING[questionnaire_id]


def process_study1_participant(data: dict) -> list[dict]:
    """Process a single Study 1 participant into scored rows (one per vignette).

    Args:
        data: One participant's raw record from the anonymised JSON file.

    Returns:
        One row per vignette the participant saw, holding the vignette
        details, questionnaire scores, attention-check results, bot flags and
        the time taken (``duration_s``, seconds from start to end; missing if
        the participant did not finish). Empty if no vignettes were assigned.
    """
    rows = []
    pid = data.get("participant_id")
    assignments = data.get("vignette_assignments", [])

    for vi, assignment in enumerate(assignments):
        row = {
            "participant_id": pid,
            "study": 1,
            "vignette_index": vi,
            "vignette_type": assignment.get("type"),
            "vignette_id": assignment.get("id"),
            "vignette_name": assignment.get("name"),
            "vignette_gender": assignment.get("gender"),
            "completed": data.get("completed", False),
            "duration_s": data.get("duration_s"),
        }

        all_attention_passed = True
        for q_id in ["sticsa", "pswq", "ptq", "rrs"]:
            key = f"vignette_{vi}_{q_id}"
            q_data = data.get(key, {})
            items = extract_items(q_data)
            scores = SCORERS[q_id](items)
            row.update(scores)

            if q_id != "sticsa":
                ac_passed = check_attention(q_data, q_id)
                row[f"{q_id}_attention_passed"] = ac_passed
                if not ac_passed:
                    all_attention_passed = False

        row["all_attention_passed"] = all_attention_passed

        # Bot check
        bot = data.get("bot_check", {})
        row["bot_suspicious"] = bot.get("suspicious", False)
        row["honeypot_triggered"] = bot.get("honeypot_triggered", False)

        rows.append(row)

    return rows


def process_study2_participant(data: dict) -> dict:
    """Process a single Study 2 participant into a scored row.

    Args:
        data: One participant's raw record from the anonymised JSON file.

    Returns:
        The participant's condition, comprehension-check result,
        questionnaire scores, attention-check results, bot flags and the time
        taken (``duration_s``, seconds from start to end; missing if the
        participant did not finish).
    """
    pid = data.get("participant_id")
    row = {
        "participant_id": pid,
        "study": 2,
        "condition": data.get("condition"),
        "completed": data.get("completed", False),
        "duration_s": data.get("duration_s"),
    }

    # Comprehension check
    cc = data.get("comprehension_check", {})
    row["comprehension_attempts"] = cc.get("attempts")
    row["comprehension_correct"] = cc.get("correct")

    all_attention_passed = True
    for q_id in ["sticsa", "pswq", "ptq", "rrs"]:
        key = f"questionnaire_{q_id}"
        q_data = data.get(key, {})
        items = extract_items(q_data)
        scores = SCORERS[q_id](items)
        row.update(scores)

        if q_id != "sticsa":
            ac_passed = check_attention(q_data, q_id)
            row[f"{q_id}_attention_passed"] = ac_passed
            if not ac_passed:
                all_attention_passed = False

    row["all_attention_passed"] = all_attention_passed

    # Bot check
    bot = data.get("bot_check", {})
    row["bot_suspicious"] = bot.get("suspicious", False)
    row["honeypot_triggered"] = bot.get("honeypot_triggered", False)

    return row


def process_study1(raw_data: list[dict]) -> pd.DataFrame:
    """Process all Study 1 participants into a scored DataFrame."""
    rows = []
    for p in raw_data:
        rows.extend(process_study1_participant(p))
    return pd.DataFrame(rows)


def process_study2(raw_data: list[dict]) -> pd.DataFrame:
    """Process all Study 2 participants into a scored DataFrame."""
    rows = [process_study2_participant(p) for p in raw_data]
    return pd.DataFrame(rows)
