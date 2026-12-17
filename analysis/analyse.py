"""
Basic analyses for the PSWQ Interpretation study.

Loads the anonymised data in data/, scores questionnaires,
applies exclusion criteria, and runs descriptive + inferential statistics.

Usage:
    python analyse.py --data data/
"""

import argparse
import json
import logging
from pathlib import Path
from textwrap import shorten

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pingouin as pg
import seaborn as sns
from scipy.stats import binomtest, f as f_dist, false_discovery_control, gaussian_kde, norm as normal_dist, t as t_dist
from pyfonts import load_google_font
from rich.console import Console
from rich.table import Table
from analysis.scoring import PSWQ_REVERSE, process_study1, process_study2

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
console = Console()

# ── Lazy font initialisation ────────────────────────────
# We defer the Google Font download so importing the module
# works in headless / CI environments (including pytest).
_FONT_INITIALISED = False


def _init_font() -> None:
    """Download DM Sans from Google Fonts and set it as the default.

    Also loads the bold weight, so bold text (such as panel letters) is
    drawn in bold DM Sans.

    Called automatically by ``plot_study1`` and ``plot_study2``.
    """
    global _FONT_INITIALISED
    if _FONT_INITIALISED:
        return

    logger.info("Loading DM Sans from Google Fonts...")
    dm_sans = load_google_font("DM Sans")
    font_path = dm_sans.get_file()
    logger.info(f"Font file path: {font_path}")

    fm.fontManager.addfont(font_path)
    fm.fontManager.addfont(load_google_font("DM Sans", weight="bold").get_file())
    logger.info("Added regular and bold fonts to matplotlib cache")

    font_name = dm_sans.get_name()
    logger.info(f"Font name: {font_name}")

    plt.rcParams["font.family"] = font_name
    logger.info(f"Set rcParams font.family to: {font_name}")
    # Text sizes in points, chosen for figures FIGURE_WIDTH_INCHES wide
    plt.rcParams.update(
        {
            "font.size": 7,
            "axes.titlesize": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "figure.labelsize": 8,
        }
    )
    _FONT_INITIALISED = True

# Short measure names used in every figure; the figure captions give the full names.
QUESTIONNAIRE_TITLES = {
    "sticsa_total": "STICSA Total",
    "sticsa_cognitive": "STICSA Cognitive",
    "sticsa_somatic": "STICSA Somatic",
    "pswq_total": "PSWQ",
    "ptq_total": "PTQ",
    "rrs_total": "RRQ Rumination",
}

QUESTIONNAIRE_COLS = {
    "study1": [
        "pswq_total",
        "ptq_total",
        "rrs_total",
        "sticsa_total",
        "sticsa_cognitive",
        "sticsa_somatic",
    ],
    "study2": [
        "pswq_total",
        "ptq_total",
        "rrs_total",
        "sticsa_total",
        "sticsa_cognitive",
        "sticsa_somatic",
    ],
}

# The main figures are drawn at the text width of an A4 document (160 mm),
# so they can be inserted at 100% and their text sizes match across figures.
FIGURE_WIDTH_INCHES = 160 / 25.4

VIGNETTE_ORDER = ["high_worry", "low_worry", "problem_solving"]
VIGNETTE_LABELS = {
    "high_worry": "Clinical worry",
    "low_worry": "Somatic symptoms",
    "problem_solving": "Problem solving",
}
CONDITION_LABELS = {"worry": "Worry", "anhedonia": "Anhedonia"}
PSWQ_CUTOFFS = [45, 50, 62]

# Attention checks used for exclusion (the STICSA check is not used; see
# analysis/README.md) and the rules that can be chosen with --attention-rule.
ATTENTION_CHECK_COLS = [
    "pswq_attention_passed",
    "ptq_attention_passed",
    "rrs_attention_passed",
]
ATTENTION_RULES = ["pass_rate", "two_failures", "none"]
ATTENTION_MIN_PASS_RATE = 0.8  # "pass_rate": exclude below 80% of checks passed
ATTENTION_FAILURE_LIMIT = 2  # "two_failures": exclude at 2 or more failed checks

# Theoretical score ranges for normalised contrasts
QUESTIONNAIRE_RANGES = {
    "sticsa_cognitive": 30,  # 10 items × 1-4
    "sticsa_somatic": 33,  # 11 items × 1-4
    "pswq_total": 64,  # 16 items × 1-5
    "ptq_total": 60,  # 15 items × 1-5
    "rrs_total": 48,  # 12 items × 1-5
}
# Lowest possible scores (every item answered 1), used for POMP scores.
# These are also the questionnaires in the Study 2 mixed ANOVA.
QUESTIONNAIRE_MINIMUMS = {
    "sticsa_cognitive": 10,
    "sticsa_somatic": 11,
    "pswq_total": 16,
    "ptq_total": 15,
    "rrs_total": 12,
}
CONTRAST_QUESTIONNAIRES = ["sticsa_cognitive", "pswq_total", "ptq_total", "rrs_total"]

# Within-subject discrimination: vignettes in their correct order of worry
# (rank 1 = highest expected score), bootstrap settings, and the metrics with
# their chance levels.
WITHIN_SUBJECT_TRUE_ORDER = ["high_worry", "problem_solving", "low_worry"]
WITHIN_SUBJECT_N_BOOTSTRAP = 10_000
WITHIN_SUBJECT_SEED = 20260930
WITHIN_SUBJECT_REFERENCE = "pswq_total"
WITHIN_SUBJECT_METRICS = {
    "concordance_high_vs_low": 1 / 2,
    "concordance_high_vs_problem_solving": 1 / 2,
    "concordance_problem_solving_vs_low": 1 / 2,
    "high_worry_ranked_highest": 1 / 3,
    "problem_solving_ranked_middle": 1 / 3,
    "low_worry_ranked_lowest": 1 / 3,
    "full_order_correct": 1 / 6,
}

# PSWQ item-level constants
PSWQ_ITEM_RANGE = 4  # 1-5 scale => max raw difference is 4

PSWQ_ITEM_COLS = [f"pswq_item_{i + 1:02d}" for i in range(16)]

PSWQ_ITEM_LABELS = {
    "pswq_item_01": "If I don't have enough time to do everything, I don't worry about it.",
    "pswq_item_02": "My worries overwhelm me.",
    "pswq_item_03": "I do not tend to worry about things.",
    "pswq_item_04": "Many situations make me worry.",
    "pswq_item_05": "I know I shouldn't worry about things, but I just cannot help it.",
    "pswq_item_06": "When I am under pressure I worry a lot.",
    "pswq_item_07": "I am always worrying about something.",
    "pswq_item_08": "I find it easy to dismiss worrisome thoughts.",
    "pswq_item_09": "As soon as I finish one task, I start to worry about everything else I have to do.",
    "pswq_item_10": "I never worry about anything.",
    "pswq_item_11": "When there is nothing more I can do about a concern, I don't worry about it anymore.",
    "pswq_item_12": "I've been a worrier all my life.",
    "pswq_item_13": "I notice that I have been worrying about things.",
    "pswq_item_14": "Once I start worrying, I can't stop.",
    "pswq_item_15": "I worry all the time.",
    "pswq_item_16": "I worry about projects until they are done.",
}


def _section(title: str) -> None:
    console.rule(f"[bold cyan]{title}[/bold cyan]")


def _print_df(df: pd.DataFrame, *, include_index: bool = True) -> None:
    """Render a DataFrame as a compact rich table."""
    if df.empty:
        console.print("[dim](no rows)[/dim]")
        return

    def _pretty_col(col: object) -> str:
        text = str(col)
        return text.replace("_", "\n") if len(text) > 16 else text

    table = Table(
        show_header=True,
        header_style="bold magenta",
        expand=True,
        pad_edge=False,
    )
    if include_index:
        index_name = df.index.name or "index"
        table.add_column(_pretty_col(index_name), style="bold", overflow="fold")

    for col in df.columns:
        table.add_column(_pretty_col(col), overflow="fold")

    for idx, row in df.iterrows():
        cells = []
        if include_index:
            cells.append(str(idx))
        for value in row:
            if value is None:
                cells.append("")
            elif isinstance(value, (list, tuple, np.ndarray, pd.Series, pd.Index)):
                cells.append(str(value))
            else:
                try:
                    if pd.isna(value):
                        cells.append("nan")
                        continue
                except Exception:
                    pass

                if isinstance(value, (float, np.floating)):
                    cells.append(f"{float(value):.3f}")
                else:
                    cells.append(str(value))
        table.add_row(*cells)

    console.print(table)


def load_raw(data_dir: Path, study_id: str) -> list[dict]:
    """Load the anonymised raw data for one study.

    Both studies are always analysed, so a missing or empty data file stops
    the run with an error instead of skipping the study.

    Args:
        data_dir: Folder holding the anonymised data files.
        study_id: "study_1" or "study_2".

    Returns:
        One record per participant, as read from ``<study_id>_raw.json``.

    Raises:
        FileNotFoundError: If the data file does not exist.
        ValueError: If the data file contains no participant records.
    """
    path = data_dir / f"{study_id}_raw.json"
    # Skipping a study here would still let the run finish with "All analyses
    # complete", so a missing study would be easy to miss.
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Point --data at the folder that holds the "
            "study data files (data/ in this repository)."
        )
    with open(path) as f:
        records = json.load(f)
    if not records:
        raise ValueError(f"{path} contains no participant records.")
    return records


def apply_exclusions(
    df: pd.DataFrame, label: str, attention_rule: str = "pass_rate"
) -> tuple[pd.DataFrame, pd.Series]:
    """Apply the exclusion steps in order and print how many each one removes.

    The steps are: did not finish, missing required analysis data, bot or
    honeypot flag, then the chosen attention-check rule. Each participant is
    counted once, at the first step that excludes them. The rule uses the
    PSWQ, PTQ and RRQ rumination checks (one each per vignette in Study 1, so 9 checks;
    3 in Study 2), and a missing response counts as a failure.

    Args:
        df: Scored data, one row per participant (Study 2) or per vignette
            (Study 1).
        label: "Study 1" or "Study 2"; sets which scores must be present.
        attention_rule: "pass_rate" excludes participants who passed fewer
            than ``ATTENTION_MIN_PASS_RATE`` of their checks; "two_failures"
            excludes those who failed ``ATTENTION_FAILURE_LIMIT`` or more;
            "none" makes no attention-check exclusions.

    Returns:
        The rows of the retained participants, and for each participant the
        step that excluded them, or "retained" (a categorical Series whose
        categories list the steps in order).
    """
    required_cols = {
        "Study 1": [*QUESTIONNAIRE_COLS["study1"], *PSWQ_ITEM_COLS],
        "Study 2": QUESTIONNAIRE_COLS["study2"],
    }[label]
    by_pid = df.groupby("participant_id")
    _section(f"Exclusions - {label}")
    console.print(f"Total participants: {by_pid.ngroups}")

    # Attention-check failures (PSWQ, PTQ and RRQ rumination checks only)
    failed = df[ATTENTION_CHECK_COLS].ne(True)  # True where a check was failed
    n_failed = failed.groupby(df["participant_id"]).sum().sum(axis=1)
    n_checks = by_pid.size() * len(ATTENTION_CHECK_COLS)
    if attention_rule == "pass_rate":
        attention_excluded = 1 - n_failed / n_checks < ATTENTION_MIN_PASS_RATE
    elif attention_rule == "two_failures":
        attention_excluded = n_failed >= ATTENTION_FAILURE_LIMIT
    elif attention_rule == "none":
        attention_excluded = pd.Series(False, index=n_failed.index)
    else:
        raise ValueError(f"Unknown attention rule: {attention_rule}")

    excluded_by = {
        "incomplete": ~by_pid["completed"].all(),
        "missing required analysis data": ~by_pid[required_cols].apply(
            lambda x: x.notna().all().all()
        ),
        "bot or honeypot flag": by_pid[["bot_suspicious", "honeypot_triggered"]]
        .any()
        .any(axis=1),
        f"attention-check rule ({attention_rule})": attention_excluded,
    }
    step = pd.Series(
        pd.Categorical(["retained"] * by_pid.ngroups, [*excluded_by, "retained"]),
        index=by_pid.size().index,
    )
    for name, excluded in excluded_by.items():
        newly_excluded = excluded & (step == "retained")
        step[newly_excluded] = name
        console.print(f"Excluded, {name}: {newly_excluded.sum()}")

    retained = step.index[step == "retained"]
    console.print(f"Retained after exclusions: {len(retained)}")
    return df[df["participant_id"].isin(retained)].copy(), step


def save_sample_description(
    raw: list[dict], df: pd.DataFrame, step: pd.Series, label: str, output_dir: Path
) -> None:
    """Save the exclusion flow and the sample descriptives for the Methods.

    The exclusion flow counts each participant once, at the first step that
    excluded them, starting from the records in the raw file; in Study 2 it
    is also split by condition. The sample descriptives describe retained
    participants, except the attention-check failures, which are counted
    among participants who passed the completeness steps, before any
    bot or attention-check exclusion. Completion time is ``duration_s``,
    which runs from the start of the task (after the consent page) to the
    end.

    Args:
        raw: Raw records from the study's JSON file.
        df: Scored data for every participant with task data.
        step: For each participant, the step that excluded them, or
            "retained", as returned by ``apply_exclusions``.
        label: "Study 1" or "Study 2".
        output_dir: Folder to write ``study<N>_exclusion_flow.csv`` and
            ``study<N>_sample_descriptives.csv`` to.
    """
    prefix = label.lower().replace(" ", "")  # "study1" or "study2", for file names

    # One row per participant. Study 1 has one row per vignette, but the
    # columns used here (condition, completion time, comprehension attempts)
    # are the same on every row, so the first row is enough.
    people = df.groupby("participant_id").first()

    # Each participant's condition, used to split the counts. Study 1 has no
    # conditions, so everyone is in one group, "all". In Study 2, records with
    # no condition saved (two incomplete records) are labelled as such.
    condition = people["condition"] if label == "Study 2" else "all"
    condition = pd.Series(condition, index=people.index).fillna(
        "condition not recorded"
    )

    # ── Exclusion flow ──
    # Count participants at each exclusion step (rows), split by condition
    # (columns). Each participant appears once, at the step that excluded
    # them, or under "retained". Steps that excluded nobody are kept as 0, so
    # every step appears in the table in its usual order.
    by_step = pd.crosstab(step, condition).reindex(step.cat.categories, fill_value=0)
    # Add a total column, "n", across conditions.
    by_step.insert(0, "n", by_step.sum(axis=1))
    # Records in the raw file with no vignette or questionnaire data never get
    # a scored row, so they are counted here from the raw file, as a first
    # exclusion step. Their condition is unknown, so only the total is filled.
    no_task = pd.DataFrame(0, index=["no task data"], columns=by_step.columns)
    no_task["n"] = len(raw) - len(people)
    # The top row is the starting total: every record in the raw file, i.e.
    # the sum of all the rows below it.
    records = pd.concat([no_task, by_step]).sum().rename("records in raw file")
    flow = pd.concat([records.to_frame().T, no_task, by_step])
    # Study 1 has no conditions, so its single "all" column just repeats "n".
    if label == "Study 1":
        flow = flow.drop(columns="all")
    flow_path = output_dir / f"{prefix}_exclusion_flow.csv"
    flow.rename_axis("step").reset_index().to_csv(flow_path, index=False)

    # ── Sample descriptives ──
    # Results are collected in two lists and turned into one table at the end:
    # - counts: one entry per measure, as (measure name, group, counts for
    #   each level, total). The total is the denominator for the percentages.
    # - times: completion-time rows, which have a value rather than a count.
    sample_sizes = {
        "records in raw file": len(raw),
        "unique participant codes in raw file": len(
            {r["participant_id"] for r in raw}
        ),
        "participants with task data": len(people),
        "retained": (step == "retained").sum(),
    }
    # Sample sizes have no meaningful denominator, so no percentage (NaN).
    counts = [("sample", "all", pd.Series(sample_sizes), np.nan)]
    times = []
    # Attention-check failure rates are counted before the bot and attention
    # exclusions, i.e. among everyone who finished and has complete data.
    passed_completeness = ~step.isin(["incomplete", "missing required analysis data"])
    # Study 1 is described as one group. Study 2 is described for everyone
    # ("all") and then for each condition separately.
    for group in ["all"] if label == "Study 1" else ["all", *CONDITION_LABELS]:
        in_group = (condition == group) | (group == "all")
        kept = people.index[in_group & (step == "retained")]  # retained participants
        kept_rows = df[df["participant_id"].isin(kept)]  # their scored rows
        if label == "Study 1":
            # Vignette set: the number at the end of each vignette ID (e.g.
            # "hw2" is set 2). Every participant should see all three
            # vignettes from the same set; stop if not, as that would mean
            # the assignment or the data is wrong.
            vignette_set = kept_rows["vignette_id"].str.extract(r"(\d+)$")[0]
            sets = vignette_set.groupby(kept_rows["participant_id"])
            if (sets.nunique() != 1).any():
                raise ValueError("Each participant should see one vignette set")
            set_counts = sets.first().value_counts().sort_index()
            counts.append(("vignette set", group, set_counts, len(kept)))
            # For each vignette type: how many participants saw a female or
            # male character, and whether it was shown 1st, 2nd or 3rd
            # (vignette_index counts from 0, so 1 is added).
            for vtype in VIGNETTE_ORDER:
                shown = kept_rows[kept_rows["vignette_type"] == vtype]
                name = VIGNETTE_LABELS[vtype]
                genders = shown["vignette_gender"].value_counts().sort_index()
                positions = (shown["vignette_index"] + 1).value_counts().sort_index()
                counts.append((f"character gender: {name}", group, genders, len(kept)))
                counts.append(
                    (f"presentation position: {name}", group, positions, len(kept))
                )
        else:
            # Study 2: how many attempts each retained participant needed to
            # pass the comprehension check on the definition they read.
            attempts = people.loc[kept, "comprehension_attempts"]
            attempt_counts = attempts.value_counts().sort_index()
            counts.append(
                ("comprehension check attempts", group, attempt_counts, len(kept))
            )
        # Attention-check failures for each questionnaire (PSWQ, PTQ, RRQ
        # rumination; reported under its column name, RRS).
        # Each scored row holds one check per questionnaire (one row per
        # vignette in Study 1), so the number of rows is the number of checks
        # given, and the percentage is the share of those checks failed.
        checked = people.index[in_group & passed_completeness]
        checks = df.loc[df["participant_id"].isin(checked), ATTENTION_CHECK_COLS]
        failed = checks.ne(True).sum().rename(lambda col: col.split("_")[0].upper())
        measure = "attention checks failed (after completeness steps)"
        counts.append((measure, group, failed, len(checks)))
        # Completion time of retained participants, in minutes, as the median
        # and quartiles (for "median (IQR)" in the Methods).
        minutes = people.loc[kept, "duration_s"] / 60
        for level, q in [
            ("median", 0.5),
            ("lower quartile", 0.25),
            ("upper quartile", 0.75),
        ]:
            times.append(
                {
                    "measure": "completion time (minutes)",
                    "level": level,
                    "condition": group,
                    "n": minutes.count(),
                    "value": minutes.quantile(q),
                }
            )

    # Turn the counts into one row per level (e.g. one row per vignette set),
    # with the percentage of the measure's total, then add the time rows.
    descriptives = pd.DataFrame(
        [
            {
                "measure": measure,
                "level": level,
                "condition": group,
                "n": n,
                "percent": 100 * n / total,
            }
            for measure, group, table, total in counts
            for level, n in table.items()
        ]
        + times
    )
    # Study 1 has no conditions, so the condition column would always be "all".
    if label == "Study 1":
        descriptives = descriptives.drop(columns="condition")
    descriptives_path = output_dir / f"{prefix}_sample_descriptives.csv"
    descriptives.to_csv(descriptives_path, index=False)
    console.print(f"Saved exclusion flow: {flow_path}")
    console.print(f"Saved sample descriptives: {descriptives_path}")


def load_demographics(data_dir: Path, study_id: str) -> pd.DataFrame:
    """Load the age and sex of the people listed for one study.

    The file also lists returned and timed-out submissions, so use it only by
    joining it to the participants in the study data.

    Args:
        data_dir: Folder that holds the demographics file.
        study_id: Study name used in the file name, for example ``"study_1"``.

    Returns:
        A table with the columns ``participant_id``, ``age`` and ``sex``, with
        one row per participant.

    Raises:
        FileNotFoundError: If the demographics file does not exist.
        ValueError: If a required column is missing or a participant appears
            more than once.
    """
    path = data_dir / f"{study_id}_demographics.csv"
    if not path.exists():
        raise FileNotFoundError(f"Demographics file not found: {path}")

    demographics = pd.read_csv(path, dtype={"participant_id": str})
    missing_cols = {"participant_id", "age", "sex"} - set(demographics.columns)
    if missing_cols:
        raise ValueError(f"{path} is missing columns: {sorted(missing_cols)}")

    duplicated = demographics.loc[
        demographics["participant_id"].duplicated(), "participant_id"
    ].tolist()
    if duplicated:
        raise ValueError(f"{path} lists these participants more than once: {duplicated}")

    console.print(f"Loaded demographics for {study_id}: {len(demographics)} rows")
    return demographics[["participant_id", "age", "sex"]]


# ────────────────────────────────────────────────────────────
# Sample description (age and sex)
# ────────────────────────────────────────────────────────────

NO_DEMOGRAPHICS = "No demographics"


def _join_demographics(
    df: pd.DataFrame, demographics: pd.DataFrame, label: str, require_all: bool
) -> pd.DataFrame:
    """Give each participant one row of age and sex.

    Args:
        df: Study data, which may have several rows per participant.
        demographics: Table from ``load_demographics``.
        label: Sample name used in error messages.
        require_all: If True, stop when a participant has no demographics.
            If False, such participants keep a missing age and get the sex
            ``"No demographics"``.

    Returns:
        A table with one row per participant in ``df``, holding
        ``participant_id``, ``condition`` (if ``df`` has it), ``age`` and ``sex``.

    Raises:
        ValueError: If ``require_all`` is True and any participant has no
            demographics row.
    """
    keep_cols = ["participant_id"] + (["condition"] if "condition" in df.columns else [])
    participants = df[keep_cols].drop_duplicates(subset="participant_id")
    joined = participants.merge(demographics, on="participant_id", how="left", indicator=True)
    no_row = joined["_merge"] == "left_only"
    if require_all and no_row.any():
        raise ValueError(
            f"{label}: no demographics for analysed participants: "
            f"{sorted(joined.loc[no_row, 'participant_id'])}"
        )
    joined.loc[no_row, "sex"] = NO_DEMOGRAPHICS
    return joined.drop(columns="_merge").reset_index(drop=True)


def _sex_columns(participants: pd.DataFrame, sex_values: list[str]) -> dict:
    """Count each sex value among participants, as numbers and percentages.

    Args:
        participants: Table with one row per participant and a ``sex`` column.
        sex_values: Every sex value to report, so that samples share columns.

    Returns:
        A dictionary with ``sex_n_<value>`` and ``sex_percent_<value>`` entries.
    """
    counts = participants["sex"].value_counts()
    out: dict = {}
    for value in sex_values:
        count = int(counts.get(value, 0))
        out[f"sex_n_{value}"] = count
        out[f"sex_percent_{value}"] = round(100 * count / len(participants), 2)
    return out


def describe_demographics(
    df_all: pd.DataFrame,
    df_retained: pd.DataFrame,
    demographics: pd.DataFrame,
    study_id: str,
    output_dir: Path,
) -> pd.DataFrame:
    """Describe the age and sex of a study's sample before and after exclusions.

    Age and sex are counted once per participant, not once per data row.
    Every sex value that occurs is reported, including ``DATA_EXPIRED``,
    ``Prefer not to say`` and ``No demographics`` (excluded participants who
    have no demographics row). Age statistics use only participants with an age.

    Args:
        df_all: Scored data for all participants, before exclusions.
        df_retained: Data for the participants kept after exclusions.
        demographics: Table from ``load_demographics``.
        study_id: Study name, for example ``"study_1"``.
        output_dir: Folder for ``<study>_demographics_summary.csv``.

    Returns:
        The retained participants with one row each, holding their age and sex
        (and ``condition`` when the data has it).

    Raises:
        ValueError: If a retained participant has no demographics row.
    """
    label = study_id.replace("_", " ").capitalize()
    _section(f"Sample Description (Age and Sex) - {label}")

    all_participants = _join_demographics(df_all, demographics, label, require_all=False)
    retained = _join_demographics(df_retained, demographics, label, require_all=True)

    samples = {"all": all_participants, "retained": retained}
    sex_values = sorted(set(all_participants["sex"]) | set(retained["sex"]))
    rows = []
    for name, participants in samples.items():
        age = participants["age"].dropna()
        rows.append(
            {
                "sample": name,
                "n": len(participants),
                "n_with_age": len(age),
                "age_mean": round(float(age.mean()), 2),
                "age_sd": round(float(age.std(ddof=1)), 2),
                "age_min": age.min(),
                "age_max": age.max(),
                **_sex_columns(participants, sex_values),
            }
        )
    summary = pd.DataFrame(rows)
    _print_df(summary.set_index("sample"))

    summary_path = output_dir / f"{study_id.replace('_', '')}_demographics_summary.csv"
    summary.to_csv(summary_path, index=False)
    console.print(f"Saved sample description: {summary_path}")
    return retained


# ────────────────────────────────────────────────────────────
# Study 1 analyses
# ────────────────────────────────────────────────────────────


def descriptives_study1(df: pd.DataFrame):
    """Print descriptive statistics for Study 1."""
    _section("Descriptive Statistics - Study 1")

    for col in QUESTIONNAIRE_COLS["study1"]:
        console.print(f"\n[bold]{col} by vignette type[/bold]")
        table = df.groupby("vignette_type")[col].agg(["mean", "std", "count"])
        table = table.reindex(VIGNETTE_ORDER)
        _print_df(table.round(2))


def rm_anova_study1(df: pd.DataFrame, output_dir: Path) -> dict[str, pd.DataFrame]:
    """Run a one-way repeated-measures ANOVA for each questionnaire across vignette types.

    Each ANOVA reports partial eta squared (np2), Mauchly's test of sphericity
    and the Greenhouse-Geisser correction. Paired t-tests between the three
    vignette types are always run, whatever the ANOVA result, with FDR
    correction across the three tests for each questionnaire.

    Saves one row per questionnaire to ``study1_rm_anova.csv`` (n, F,
    uncorrected df and p, np2, Mauchly's W and p, Greenhouse-Geisser epsilon,
    corrected df and corrected p) and the paired t-tests for all questionnaires
    to ``study1_rm_anova_posthoc.csv``.

    Args:
        df: Study 1 data after exclusions, one row per participant per vignette.
        output_dir: Folder where the CSV files are saved.

    Returns:
        Dictionary mapping each questionnaire column to its pingouin ANOVA table.
    """
    _section("Repeated-Measures ANOVA - Study 1")

    results = {}
    anova_rows: list[pd.DataFrame] = []
    posthoc_rows: list[pd.DataFrame] = []
    for col in QUESTIONNAIRE_COLS["study1"]:
        console.print(f"\n[bold]{col}[/bold]")
        df_long = df[["participant_id", "vignette_type", col]].dropna()
        # Need all 3 conditions per participant
        valid_pids = (
            df_long.groupby("participant_id")
            .filter(lambda x: x["vignette_type"].nunique() == 3)["participant_id"]
            .unique()
        )
        df_anova = df_long[df_long["participant_id"].isin(valid_pids)]

        if len(valid_pids) < 3:
            raise ValueError(
                f"Too few complete participants for RM-ANOVA of {col}: {len(valid_pids)}"
            )

        # correction=True always runs Mauchly's test and the Greenhouse-Geisser
        # correction, rather than only when sphericity is violated
        aov = pg.rm_anova(
            data=df_anova,
            dv=col,
            within="vignette_type",
            subject="participant_id",
            correction=True,
            effsize="np2",
        )
        _print_df(aov.round(4), include_index=False)
        results[col] = aov

        anova_row = aov[
            ["F", "ddof1", "ddof2", "p_unc", "np2", "W_spher", "p_spher", "eps"]
        ].copy()
        anova_row.insert(0, "questionnaire", col)
        anova_row.insert(1, "n", len(valid_pids))
        anova_row["ddof1_GG_corr"] = anova_row["ddof1"] * anova_row["eps"]
        anova_row["ddof2_GG_corr"] = anova_row["ddof2"] * anova_row["eps"]
        anova_row["p_GG_corr"] = aov["p_GG_corr"]
        anova_rows.append(anova_row)

        # Post-hoc pairwise t-tests (always run, whatever the ANOVA result)
        posthoc = pg.pairwise_tests(
            data=df_anova,
            dv=col,
            within="vignette_type",
            subject="participant_id",
            padjust="fdr_bh",
        )
        posthoc = posthoc[["A", "B", "T", "dof", "p_unc", "p_corr", "hedges"]].copy()
        console.print("\n[bold]Post-hoc pairwise comparisons (FDR-corrected)[/bold]")
        _print_df(posthoc.round(4), include_index=False)
        posthoc.insert(0, "questionnaire", col)
        posthoc_rows.append(posthoc)

    pd.concat(anova_rows, ignore_index=True).to_csv(
        output_dir / "study1_rm_anova.csv", index=False
    )
    pd.concat(posthoc_rows, ignore_index=True).to_csv(
        output_dir / "study1_rm_anova_posthoc.csv", index=False
    )

    return results


def study1_pswq_cutoff_analysis(
    df: pd.DataFrame, cutoff: float = 45
) -> pd.DataFrame:
    """Compute PSWQ cutoff analysis for Study 1.

    For each vignette type, computes:
    - Mean-vs-cutoff one-sample t-test (two-sided, uncorrected)
    - Proportion at or above cutoff with Wilson confidence interval (descriptive only)

    Returns a single DataFrame with an *analysis_type* column
    (``"mean_vs_cutoff"`` or ``"cutoff_proportion"``).
    """
    rows: list[dict] = []

    for vt in VIGNETTE_ORDER:
        subset = df.loc[df["vignette_type"] == vt, "pswq_total"].dropna()
        n = len(subset)
        label = VIGNETTE_LABELS[vt]

        if n < 2:
            logger.warning(
                "Too few valid PSWQ scores for %s (%d), skipping cutoff analysis.", vt, n
            )
            continue

        mean_val = float(subset.mean())
        sd_val = float(subset.std(ddof=1))
        diff = mean_val - cutoff

        # ── One-sample t-test via pingouin ──
        ttest_result = pg.ttest(subset, cutoff, alternative="two-sided")
        t_stat = float(ttest_result["T"].iloc[0])
        dof = int(ttest_result["dof"].iloc[0])
        p_val = float(ttest_result["p_val"].iloc[0])
        cohen_d = float(ttest_result["cohen_d"].iloc[0])

        # ── Bayes factor (evidence for/against null) ──
        bf10 = pg.bayesfactor_ttest(
            t=t_stat, nx=n, alternative="two-sided"
        )
        bf01 = 1.0 / bf10 if bf10 != 0 else np.inf

        # ── Bayesian posterior for mu (reference prior p(μ, σ) ∝ 1/σ) ──
        # Under the reference prior p(mu, sigma) ∝ 1/sigma,
        # the posterior for mu is Student-t with:
        #   df = n - 1
        #   loc = sample mean
        #   scale = sample_sd / sqrt(n)
        posterior = t_dist(df=n - 1, loc=mean_val, scale=sd_val / np.sqrt(n))
        posterior_mean = mean_val
        posterior_ci_low = float(posterior.ppf(0.025))
        posterior_ci_high = float(posterior.ppf(0.975))
        p_mu_ge_cutoff = float(1 - posterior.cdf(cutoff))
        p_mu_lt_cutoff = float(posterior.cdf(cutoff))

        # ── Proportion at or above cutoff ──
        n_above = int((subset >= cutoff).sum())
        prop = n_above / n

        # Wilson score confidence interval for a proportion
        z = normal_dist.ppf(0.975)
        denominator = 1 + z**2 / n
        centre = (prop + z**2 / (2 * n)) / denominator
        margin = (
            z
            * np.sqrt((prop * (1 - prop) + z**2 / (4 * n)) / n)
            / denominator
        )
        ci_low = max(0.0, centre - margin)
        ci_high = min(1.0, centre + margin)

        # ── Assemble rows ──
        rows.append(
            {
                "analysis_type": "mean_vs_cutoff",
                "vignette_type": vt,
                "vignette_label": label,
                "n": n,
                "cutoff": cutoff,
                "mean_pswq_total": round(mean_val, 4),
                "sd_pswq_total": round(sd_val, 4),
                "mean_difference_from_cutoff": round(diff, 4),
                "t": round(t_stat, 4),
                "dof": dof,
                "p_unc": round(p_val, 4),
                "effect_size": round(cohen_d, 4),
                "bf10": round(bf10, 4),
                "bf01": round(bf01, 4),
                "posterior_mean": round(posterior_mean, 4),
                "posterior_ci_low": round(posterior_ci_low, 4),
                "posterior_ci_high": round(posterior_ci_high, 4),
                "p_mu_ge_cutoff": round(p_mu_ge_cutoff, 4),
                "p_mu_lt_cutoff": round(p_mu_lt_cutoff, 4),
                "n_at_or_above_cutoff": None,
                "proportion_at_or_above_cutoff": None,
                "ci_low": None,
                "ci_high": None,
            }
        )
        rows.append(
            {
                "analysis_type": "cutoff_proportion",
                "vignette_type": vt,
                "vignette_label": label,
                "n": n,
                "cutoff": cutoff,
                "mean_pswq_total": None,
                "sd_pswq_total": None,
                "mean_difference_from_cutoff": None,
                "t": None,
                "dof": None,
                "p_unc": None,
                "effect_size": None,
                "bf10": None,
                "bf01": None,
                "posterior_mean": None,
                "posterior_ci_low": None,
                "posterior_ci_high": None,
                "p_mu_ge_cutoff": None,
                "p_mu_lt_cutoff": None,
                "n_at_or_above_cutoff": n_above,
                "proportion_at_or_above_cutoff": round(prop, 4),
                "ci_low": round(ci_low, 4),
                "ci_high": round(ci_high, 4),
            }
        )

    return pd.DataFrame(rows)


def study1_questionnaire_pairwise_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Compute participant-level pairwise discrimination scores for Study 1.

    For each included questionnaire and participant, generates two rows:
    one for ``high_vs_low`` and one for ``high_vs_problem_solving``.

    Returns a long-format DataFrame with columns:
    ``participant_id``, ``questionnaire``, ``comparison_type``,
    ``target_score``, ``comparison_score``, ``raw_difference``,
    ``normalised_difference``, ``high_gt_comparison``.
    """
    rows: list[dict] = []
    for col in CONTRAST_QUESTIONNAIRES:
        wide = df.pivot_table(
            index="participant_id", columns="vignette_type", values=col, aggfunc="first"
        )
        if not all(v in wide.columns for v in VIGNETTE_ORDER):
            logger.warning("Missing vignette columns for %s, skipping.", col)
            continue
        wide = wide[VIGNETTE_ORDER].dropna()
        for pid, row in wide.iterrows():
            hw = float(row["high_worry"])
            lw = float(row["low_worry"])
            ps = float(row["problem_solving"])
            q_range = QUESTIONNAIRE_RANGES[col]

            # high_vs_low
            raw_diff_hl = hw - lw
            rows.append(
                {
                    "participant_id": pid,
                    "questionnaire": col,
                    "comparison_type": "high_vs_low",
                    "target_score": hw,
                    "comparison_score": lw,
                    "raw_difference": round(raw_diff_hl, 4),
                    "normalised_difference": round(raw_diff_hl / q_range, 4),
                    "high_gt_comparison": bool(hw > lw),
                }
            )
            # high_vs_problem_solving
            raw_diff_hp = hw - ps
            rows.append(
                {
                    "participant_id": pid,
                    "questionnaire": col,
                    "comparison_type": "high_vs_problem_solving",
                    "target_score": hw,
                    "comparison_score": ps,
                    "raw_difference": round(raw_diff_hp, 4),
                    "normalised_difference": round(raw_diff_hp / q_range, 4),
                    "high_gt_comparison": bool(hw > ps),
                }
            )
    return pd.DataFrame(rows)


def study1_questionnaire_discrimination(
    df: pd.DataFrame, output_dir: Path
) -> pd.DataFrame:
    """Run full pairwise questionnaire discrimination analysis for Study 1.

    Computes participant-level pairwise scores (high_vs_low and
    high_vs_problem_solving), per-questionnaire-per-comparison summaries,
    and a 2-factor RM-ANOVA (questionnaire x comparison_type).
    Prints results and saves CSVs.

    Args:
        df: Cleaned Study 1 data with one row per participant and vignette.
        output_dir: Folder for the CSV files.

    Returns:
        The per-questionnaire, per-comparison summary.

    Raises:
        ValueError: If no participant has complete data.
    """
    scores = study1_questionnaire_pairwise_scores(df)

    # With no complete participants there is nothing to analyse at all.
    if scores.empty:
        raise ValueError(
            "No participant has complete data for the Study 1 questionnaire "
            "discrimination analysis."
        )

    scores.to_csv(
        output_dir / "study1_questionnaire_pairwise_scores.csv", index=False
    )

    # ── Per-questionnaire × comparison_type summary ──
    summary_rows: list[dict] = []
    for col in CONTRAST_QUESTIONNAIRES:
        for ct in ("high_vs_low", "high_vs_problem_solving"):
            sub = scores[
                (scores["questionnaire"] == col)
                & (scores["comparison_type"] == ct)
            ]
            n = len(sub)
            nd = sub["normalised_difference"]
            mean_nd = float(nd.mean())
            sd_nd = float(nd.std(ddof=1)) if n >= 2 else 0.0
            se_nd = sd_nd / np.sqrt(n) if n >= 1 else 0.0
            ci95 = (
                se_nd * float(t_dist.ppf(0.975, n - 1))
                if n >= 2
                else float("nan")
            )
            ci_low = round(mean_nd - ci95, 4)
            ci_high = round(mean_nd + ci95, 4)

            ttest = pg.ttest(nd, 0, alternative="two-sided")
            t_stat = float(ttest["T"].iloc[0])
            p_val = float(ttest["p_val"].iloc[0])
            dz = float(ttest["cohen_d"].iloc[0])

            n_gt = int(sub["high_gt_comparison"].sum())
            n_equal = int((sub["raw_difference"] == 0).sum())
            n_lt = int((sub["raw_difference"] < 0).sum())
            mean_raw = float(sub["raw_difference"].mean())

            summary_rows.append(
                {
                    "questionnaire": col,
                    "comparison_type": ct,
                    "n": n,
                    "mean_raw_difference": round(mean_raw, 4),
                    "mean_normalised_difference": mean_nd,
                    "sd_normalised_difference": round(sd_nd, 4),
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "t": round(t_stat, 4),
                    "dof": int(ttest["dof"].iloc[0]),
                    "p_two_sided": round(p_val, 4),
                    "dz": round(dz, 4),
                    "n_high_gt_comparison": n_gt,
                    "prop_high_gt_comparison": round(n_gt / n, 4),
                    "prop_equal": round(n_equal / n, 4),
                    "prop_high_lt_comparison": round(n_lt / n, 4),
                }
            )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(
        output_dir / "study1_questionnaire_pairwise_summary.csv", index=False
    )

    # ── Console output ──
    _section("Questionnaire Discrimination - Study 1")

    for ct in ("high_vs_low", "high_vs_problem_solving"):
        label = (
            "Clinical worry vs Somatic symptoms"
            if ct == "high_vs_low"
            else "Clinical worry vs Problem solving"
        )
        console.print(f"\n[bold]{label}[/bold]")
        ct_table = summary[summary["comparison_type"] == ct].set_index("questionnaire")
        display_cols = [
            "n",
            "mean_normalised_difference",
            "sd_normalised_difference",
            "ci_low",
            "ci_high",
            "t",
            "p_two_sided",
            "dz",
            "n_high_gt_comparison",
            "prop_high_gt_comparison",
            "prop_equal",
            "prop_high_lt_comparison",
        ]
        _print_df(ct_table[display_cols].round(3))

    # ── 2-factor RM-ANOVA ──
    valid_qs = [
        q for q in CONTRAST_QUESTIONNAIRES if q in scores["questionnaire"].values
    ]
    if len(valid_qs) < 2:
        logger.warning(
            "Fewer than 2 questionnaires have discrimination scores (%s); "
            "skipping the questionnaire x comparison RM-ANOVA and its post-hoc tests.",
            valid_qs,
        )
        return summary

    anova_data = scores[scores["questionnaire"].isin(valid_qs)].copy()
    # Require all questionnaires × both comparison types per participant
    valid_pids = (
        anova_data.groupby("participant_id")
        .filter(
            lambda x: (
                x["questionnaire"].nunique() == len(valid_qs)
                and x["comparison_type"].nunique() == 2
            )
        )["participant_id"]
        .unique()
    )
    anova_data = anova_data[anova_data["participant_id"].isin(valid_pids)]

    if len(valid_pids) >= 3:
        aov = pg.rm_anova(
            data=anova_data,
            dv="normalised_difference",
            within=["questionnaire", "comparison_type"],
            subject="participant_id",
            effsize="np2",
        )
        # Greenhouse-Geisser corrected df. pingouin has no Mauchly test for
        # two-way designs, so only epsilon and the corrected p are reported.
        aov["ddof1_GG_corr"] = aov["ddof1"] * aov["eps"]
        aov["ddof2_GG_corr"] = aov["ddof2"] * aov["eps"]
        console.print(f"\n[bold]2-factor RM-ANOVA - normalised_difference (n={len(valid_pids)})[/bold]")
        _print_df(aov.round(4), include_index=False)
        aov.to_csv(
            output_dir / "study1_questionnaire_pairwise_anova.csv", index=False
        )

        # Post-hoc tests between questionnaires are always run and saved,
        # whatever the ANOVA p-values: collapsed (averaged) across comparison
        # types, and within each comparison type.
        posthoc_sets = {
            "collapsed": anova_data,
            "high_vs_low": anova_data[anova_data["comparison_type"] == "high_vs_low"],
            "high_vs_problem_solving": anova_data[
                anova_data["comparison_type"] == "high_vs_problem_solving"
            ],
        }
        for label, sub in posthoc_sets.items():
            ph = pg.pairwise_tests(
                data=sub,
                dv="normalised_difference",
                within="questionnaire",
                subject="participant_id",
                padjust="fdr_bh",
            )
            console.print(f"\n[bold]Post-hoc (FDR-corrected) - {label}[/bold]")
            _print_df(
                ph[["A", "B", "T", "dof", "p_unc", "p_corr", "hedges"]].round(4),
                include_index=False,
            )
            ph.to_csv(
                output_dir / f"study1_questionnaire_pairwise_posthoc_{label}.csv",
                index=False,
            )
    else:
        raise ValueError(
            "Too few complete participants for 2-factor RM-ANOVA across questionnaires: "
            f"{len(valid_pids)}"
        )

    return summary


def _check_within_subject_data(df: pd.DataFrame) -> None:
    """Stop with an error unless every participant has complete Study 1 data.

    Each participant must have exactly one row for each of the three vignettes
    and a score for each of the four questionnaires. Nobody is dropped.

    Args:
        df: Study 1 data with one row per participant and vignette.

    Raises:
        ValueError: If a questionnaire column is missing, a vignette type is
            unexpected, a participant lacks a vignette or has it more than
            once, or a score is missing. The message names the participant
            and, for a missing score, the questionnaire.
    """
    for col in CONTRAST_QUESTIONNAIRES:
        if col not in df.columns:
            raise ValueError(f"Questionnaire column '{col}' is missing from the data.")

    unexpected = sorted(set(df["vignette_type"].dropna()) - set(VIGNETTE_ORDER))
    if unexpected:
        raise ValueError(f"Unexpected vignette types in the data: {unexpected}.")

    counts = (
        df.groupby(["participant_id", "vignette_type"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=VIGNETTE_ORDER, fill_value=0)
    )
    bad = counts[(counts != 1).any(axis=1)]
    if not bad.empty:
        pid = bad.index[0]
        raise ValueError(
            f"Participant {pid} does not have exactly one row for each vignette "
            f"(rows per vignette: {bad.loc[pid].to_dict()}); "
            f"{len(bad)} participant(s) affected."
        )

    for col in CONTRAST_QUESTIONNAIRES:
        missing = df[df[col].isna()]
        if not missing.empty:
            pid = missing["participant_id"].iloc[0]
            raise ValueError(
                f"Participant {pid} has a missing {col} score "
                f"({len(missing)} missing score(s) in {col})."
            )


def study1_within_subject_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Score each participant on whether a questionnaire orders the vignettes correctly.

    The correct order is High Worry > Problem Solving > Low Worry. Ties are
    handled as follows:

    * Pairwise concordance is 1 if the expected-higher vignette scores higher,
      0.5 if the two scores are equal, and 0 otherwise (chance = 0.5).
    * Each vignette shares its rank with any vignettes it ties with. If ``t``
      vignettes tie and ``a`` vignettes score strictly higher, each tied
      vignette gets weight 1/t at each of ranks ``a + 1`` to ``a + t``. The
      three weights in each participant's rank table sum to 1 across ranks and
      across vignettes.
    * ``high_worry_ranked_highest`` is High Worry's weight at rank 1,
      ``problem_solving_ranked_middle`` is Problem Solving's weight at rank 2,
      and ``low_worry_ranked_lowest`` is Low Worry's weight at rank 3
      (chance = 1/3 for each).
    * ``full_order_correct`` is 1 only if High Worry > Problem Solving > Low
      Worry strictly, and 0 otherwise (chance = 1/6).

    Args:
        df: Study 1 data with one row per participant and vignette and one
            column for each questionnaire in ``CONTRAST_QUESTIONNAIRES``.

    Returns:
        One row per participant and questionnaire, ordered by questionnaire
        and then participant ID. Columns are ``participant_id``,
        ``questionnaire``, the metrics in ``WITHIN_SUBJECT_METRICS``, and nine
        rank weights named ``weight_<vignette_type>_rank_<1-3>``.

    Raises:
        ValueError: If the data are incomplete (see
            ``_check_within_subject_data``).
    """
    _check_within_subject_data(df)

    ranks = np.array([1, 2, 3])
    frames = []
    for col in CONTRAST_QUESTIONNAIRES:
        wide = df.pivot(index="participant_id", columns="vignette_type", values=col)
        wide = wide[WITHIN_SUBJECT_TRUE_ORDER].sort_index()
        s = wide.to_numpy(dtype=float)
        hw, ps, lw = s[:, 0], s[:, 1], s[:, 2]

        def concordance(higher: np.ndarray, lower: np.ndarray) -> np.ndarray:
            return (higher > lower) + 0.5 * (higher == lower)

        # For vignette i: number scoring strictly higher, and number tied (incl. i)
        n_higher = (s[:, None, :] > s[:, :, None]).sum(axis=2)
        n_tied = (s[:, None, :] == s[:, :, None]).sum(axis=2)
        weights = (
            (ranks[None, None, :] > n_higher[:, :, None])
            & (ranks[None, None, :] <= (n_higher + n_tied)[:, :, None])
        ) / n_tied[:, :, None]

        out = pd.DataFrame(
            {
                "participant_id": wide.index,
                "questionnaire": col,
                "concordance_high_vs_low": concordance(hw, lw),
                "concordance_high_vs_problem_solving": concordance(hw, ps),
                "concordance_problem_solving_vs_low": concordance(ps, lw),
                "high_worry_ranked_highest": weights[:, 0, 0],
                "problem_solving_ranked_middle": weights[:, 1, 1],
                "low_worry_ranked_lowest": weights[:, 2, 2],
                "full_order_correct": ((hw > ps) & (ps > lw)).astype(float),
            }
        )
        for i, vignette in enumerate(WITHIN_SUBJECT_TRUE_ORDER):
            for j, rank in enumerate(ranks):
                out[f"weight_{vignette}_rank_{rank}"] = weights[:, i, j]
        frames.append(out)

    return pd.concat(frames, ignore_index=True)


def study1_within_subject_discrimination(df: pd.DataFrame, output_dir: Path) -> None:
    """Test whether each questionnaire puts the vignettes in the right order within person.

    Uses the participant-level scores from ``study1_within_subject_scores``
    (see that function for the tie rules). Each metric's estimate is the mean
    over participants. The 95% confidence interval is the 2.5th to 97.5th
    percentile of the means from ``WITHIN_SUBJECT_N_BOOTSTRAP`` resamples of
    participants (with replacement). One set of resamples, from a fixed seed,
    is used for every questionnaire and metric, so the comparisons with PSWQ
    are paired: each difference is the questionnaire minus PSWQ, with its
    interval taken from the differences between the resampled means. Intervals
    are not corrected for multiple comparisons and are descriptive.

    Also reports a rank table for each questionnaire: the average share of
    participants for whom each true vignette was placed at rank 1, 2 and 3
    (each row sums to 1). Sensitivity is the share at the vignette's true
    rank. Specificity is 1 minus half the other two vignettes' share at that
    rank. Because every rank is used exactly once per participant,
    specificity always equals (1 + sensitivity) / 2, so it is not separate
    evidence.

    Saves three CSVs to ``output_dir`` and prints them.

    Args:
        df: Cleaned Study 1 data with one row per participant and vignette.
        output_dir: Folder for the CSV files.

    Raises:
        ValueError: If the data are incomplete (see
            ``_check_within_subject_data``).
    """
    scores = study1_within_subject_scores(df)
    n = scores["participant_id"].nunique()

    rng = np.random.default_rng(WITHIN_SUBJECT_SEED)
    resamples = rng.integers(0, n, size=(WITHIN_SUBJECT_N_BOOTSTRAP, n))

    estimates: dict[tuple[str, str], float] = {}
    boot_means: dict[tuple[str, str], np.ndarray] = {}
    summary_rows = []
    for q in CONTRAST_QUESTIONNAIRES:
        q_scores = scores[scores["questionnaire"] == q]
        for metric, chance in WITHIN_SUBJECT_METRICS.items():
            values = q_scores[metric].to_numpy()
            boot = values[resamples].mean(axis=1)
            ci_low, ci_high = np.percentile(boot, [2.5, 97.5])
            estimates[(q, metric)] = values.mean()
            boot_means[(q, metric)] = boot
            summary_rows.append(
                {
                    "questionnaire": q,
                    "metric": metric,
                    "n": len(values),
                    "estimate": values.mean(),
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "chance": chance,
                    "ci_low_above_chance": bool(ci_low > chance),
                    "n_bootstrap": WITHIN_SUBJECT_N_BOOTSTRAP,
                    "seed": WITHIN_SUBJECT_SEED,
                }
            )
    summary = pd.DataFrame(summary_rows)

    comparison_rows = []
    for metric in WITHIN_SUBJECT_METRICS:
        for q in CONTRAST_QUESTIONNAIRES:
            if q == WITHIN_SUBJECT_REFERENCE:
                continue
            diff_boot = (
                boot_means[(q, metric)] - boot_means[(WITHIN_SUBJECT_REFERENCE, metric)]
            )
            ci_low, ci_high = np.percentile(diff_boot, [2.5, 97.5])
            comparison_rows.append(
                {
                    "metric": metric,
                    "questionnaire": q,
                    "reference_questionnaire": WITHIN_SUBJECT_REFERENCE,
                    "difference": estimates[(q, metric)]
                    - estimates[(WITHIN_SUBJECT_REFERENCE, metric)],
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "ci_excludes_zero": bool(ci_low > 0 or ci_high < 0),
                }
            )
    comparisons = pd.DataFrame(comparison_rows)

    confusion_rows = []
    for q in CONTRAST_QUESTIONNAIRES:
        q_scores = scores[scores["questionnaire"] == q]
        # share[vignette][rank]: mean rank weight over participants
        share = {
            v: [q_scores[f"weight_{v}_rank_{r}"].mean() for r in (1, 2, 3)]
            for v in WITHIN_SUBJECT_TRUE_ORDER
        }
        for true_rank, v in enumerate(WITHIN_SUBJECT_TRUE_ORDER, start=1):
            sensitivity = share[v][true_rank - 1]
            others = sum(
                share[o][true_rank - 1] for o in WITHIN_SUBJECT_TRUE_ORDER if o != v
            )
            confusion_rows.append(
                {
                    "questionnaire": q,
                    "vignette_type": v,
                    "vignette_label": VIGNETTE_LABELS[v],
                    "true_rank": true_rank,
                    "share_rank_1": share[v][0],
                    "share_rank_2": share[v][1],
                    "share_rank_3": share[v][2],
                    "sensitivity": sensitivity,
                    "specificity": 1 - others / 2,
                }
            )
    confusion = pd.DataFrame(confusion_rows)

    _section("Within-Subject Discrimination - Study 1")
    console.print(
        f"[dim]{WITHIN_SUBJECT_N_BOOTSTRAP} participant resamples, seed "
        f"{WITHIN_SUBJECT_SEED}. Ties: pairs count 0.5; tied vignettes share their "
        "ranks equally; full order needs strict Clinical worry > Problem solving > "
        "Somatic symptoms.[/dim]"
    )
    summary_path = output_dir / "study1_within_subject_discrimination.csv"
    summary.to_csv(summary_path, index=False)
    _print_df(summary, include_index=False)
    console.print(f"Saved within-subject discrimination: {summary_path}")

    console.print(
        f"\n[bold]Difference from {WITHIN_SUBJECT_REFERENCE} (paired bootstrap, "
        "uncorrected, descriptive)[/bold]"
    )
    comparisons_path = output_dir / "study1_within_subject_questionnaire_comparisons.csv"
    comparisons.to_csv(comparisons_path, index=False)
    _print_df(comparisons, include_index=False)
    console.print(f"Saved questionnaire comparisons: {comparisons_path}")

    console.print(
        "\n[bold]Rank confusion (share of participants at each rank)[/bold]\n"
        "[dim]Specificity always equals (1 + sensitivity) / 2, so it is not "
        "separate evidence.[/dim]"
    )
    confusion_path = output_dir / "study1_within_subject_rank_confusion.csv"
    confusion.to_csv(confusion_path, index=False)
    _print_df(confusion, include_index=False)
    console.print(f"Saved rank confusion: {confusion_path}")


def study1_pswq_item_pairwise_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Compute participant-level pairwise discrimination scores for each PSWQ item.

    Returns a long-format DataFrame with columns:
    participant_id, item, comparison_type, target_score, comparison_score,
    raw_difference, normalised_difference, high_gt_comparison.
    """
    rows: list[dict] = []
    for col in PSWQ_ITEM_COLS:
        if col not in df.columns:
            continue
        wide = df.pivot_table(
            index="participant_id", columns="vignette_type", values=col, aggfunc="first"
        )
        if not all(v in wide.columns for v in VIGNETTE_ORDER):
            logger.warning("Missing vignette columns for %s, skipping.", col)
            continue
        wide = wide[VIGNETTE_ORDER].dropna()
        for pid, row in wide.iterrows():
            hw = float(row["high_worry"])
            lw = float(row["low_worry"])
            ps = float(row["problem_solving"])

            # high_vs_somatic (low_worry vignette represents somatic symptoms)
            raw_diff_hs = hw - lw
            rows.append(
                {
                    "participant_id": pid,
                    "item": col,
                    "comparison_type": "high_vs_somatic",
                    "target_score": hw,
                    "comparison_score": lw,
                    "raw_difference": round(raw_diff_hs, 4),
                    "normalised_difference": round(raw_diff_hs / PSWQ_ITEM_RANGE, 4),
                    "high_gt_comparison": bool(hw > lw),
                }
            )
            # high_vs_problem_solving
            raw_diff_hp = hw - ps
            rows.append(
                {
                    "participant_id": pid,
                    "item": col,
                    "comparison_type": "high_vs_problem_solving",
                    "target_score": hw,
                    "comparison_score": ps,
                    "raw_difference": round(raw_diff_hp, 4),
                    "normalised_difference": round(raw_diff_hp / PSWQ_ITEM_RANGE, 4),
                    "high_gt_comparison": bool(hw > ps),
                }
            )
    return pd.DataFrame(rows)


def study1_pswq_item_discrimination(
    df: pd.DataFrame, output_dir: Path, separate_panels: bool = False
) -> pd.DataFrame:
    """Run PSWQ item-level pairwise discrimination analysis for Study 1.

    Computes participant-level pairwise scores, the mean and SD of each
    PSWQ item for each vignette type, per-item summaries with rankings,
    and saves CSVs and the item-level plot.

    Args:
        df: Cleaned Study 1 data with one row per participant and vignette
            type, and reverse-scored ``pswq_item_XX`` columns.
        output_dir: Folder for the CSV and plot files.
        separate_panels: Also save each comparison as its own plot.

    Returns:
        The per-item, per-comparison summary.

    Raises:
        ValueError: If no participant has complete data.
    """
    scores = study1_pswq_item_pairwise_scores(df)

    # With no complete participants there is nothing to analyse at all.
    if scores.empty:
        raise ValueError(
            "No participant has complete data for the Study 1 PSWQ item "
            "discrimination analysis."
        )

    scores.to_csv(
        output_dir / "study1_pswq_item_pairwise_scores.csv", index=False
    )

    # ── Mean (SD) of each PSWQ item per vignette type ──
    # The pswq_item_XX columns are already reverse-scored.
    item_means = (
        df.melt(id_vars="vignette_type", value_vars=PSWQ_ITEM_COLS, var_name="item")
        .groupby(["item", "vignette_type"])["value"]
        .agg(n="count", mean="mean", sd="std")
        .round(4)
        .reset_index()
    )
    item_means.insert(1, "item_text", item_means["item"].map(PSWQ_ITEM_LABELS))
    item_means.to_csv(output_dir / "study1_pswq_item_means.csv", index=False)

    # ── Per-item × comparison_type summary ──
    summary_rows: list[dict] = []
    for col in PSWQ_ITEM_COLS:
        for ct in ("high_vs_somatic", "high_vs_problem_solving"):
            sub = scores[
                (scores["item"] == col)
                & (scores["comparison_type"] == ct)
            ]
            n = len(sub)
            if n == 0:
                continue
            nd = sub["normalised_difference"]
            mean_nd = float(nd.mean())
            sd_nd = float(nd.std(ddof=1)) if n >= 2 else 0.0
            se_nd = sd_nd / np.sqrt(n) if n >= 1 else 0.0
            ci95 = (
                se_nd * float(t_dist.ppf(0.975, n - 1))
                if n >= 2
                else float("nan")
            )
            ci_low = round(mean_nd - ci95, 4)
            ci_high = round(mean_nd + ci95, 4)

            ttest = pg.ttest(nd, 0, alternative="two-sided")
            t_stat = float(ttest["T"].iloc[0])
            p_val = float(ttest["p_val"].iloc[0])
            dz = float(ttest["cohen_d"].iloc[0])

            n_gt = int(sub["high_gt_comparison"].sum())
            n_equal = int((sub["raw_difference"] == 0).sum())
            n_lt = int((sub["raw_difference"] < 0).sum())
            mean_raw = float(sub["raw_difference"].mean())

            summary_rows.append(
                {
                    "item": col,
                    "item_text": PSWQ_ITEM_LABELS.get(col, ""),
                    "comparison_type": ct,
                    "n": n,
                    "mean_raw_difference": round(mean_raw, 4),
                    "mean_normalised_difference": mean_nd,
                    "sd_normalised_difference": round(sd_nd, 4),
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "t": round(t_stat, 4),
                    "dof": int(ttest["dof"].iloc[0]),
                    "p_two_sided": round(p_val, 4),
                    "dz": round(dz, 4),
                    "n_high_gt_comparison": n_gt,
                    "prop_high_gt_comparison": round(n_gt / n, 4),
                    "prop_equal": round(n_equal / n, 4),
                    "prop_high_lt_comparison": round(n_lt / n, 4),
                }
            )

    summary = pd.DataFrame(summary_rows)

    # Apply FDR correction to item-level p-values
    if not summary.empty:
        summary["p_fdr"] = false_discovery_control(summary["p_two_sided"].values, method="bh")
        summary["p_fdr"] = summary["p_fdr"].round(4)

    # Add ranking columns per comparison_type
    summary["rank_by_dz"] = np.nan
    summary["rank_by_mean_norm_diff"] = np.nan
    for ct in ("high_vs_somatic", "high_vs_problem_solving"):
        mask = summary["comparison_type"] == ct
        summary.loc[mask, "rank_by_dz"] = (
            summary.loc[mask, "dz"].rank(ascending=False, method="min").astype(int)
        )
        summary.loc[mask, "rank_by_mean_norm_diff"] = (
            summary.loc[mask, "mean_normalised_difference"]
            .rank(ascending=False, method="min")
            .astype(int)
        )

    summary.to_csv(
        output_dir / "study1_pswq_item_pairwise_summary.csv", index=False
    )
    plot_study1_pswq_item_discrimination(summary, output_dir, separate_panels=separate_panels)

    # ── Console output ──
    _section("PSWQ Item Discrimination - Study 1")

    for ct in ("high_vs_somatic", "high_vs_problem_solving"):
        label = (
            "Clinical worry vs Somatic symptoms"
            if ct == "high_vs_somatic"
            else "Clinical worry vs Problem solving"
        )
        console.print(f"\n[bold]{label}[/bold]")
        ct_table = summary[summary["comparison_type"] == ct].set_index("item")
        display_cols = [
            "n",
            "mean_normalised_difference",
            "sd_normalised_difference",
            "ci_low",
            "ci_high",
            "t",
            "p_two_sided",
            "p_fdr",
            "dz",
            "rank_by_dz",
            "rank_by_mean_norm_diff",
        ]
        _print_df(ct_table[display_cols].round(3))

    console.print("\n[bold]Top 5 items by dz[/bold]")
    for ct in ("high_vs_somatic", "high_vs_problem_solving"):
        label = (
            "Clinical worry vs Somatic symptoms"
            if ct == "high_vs_somatic"
            else "Clinical worry vs Problem solving"
        )
        top5 = summary[summary["comparison_type"] == ct].nsmallest(5, "rank_by_dz")
        console.print(f"\n[bold]{label}[/bold]")
        for _, row in top5.iterrows():
            console.print(f"{row['item']}: dz={row['dz']:.3f}, mean_norm_diff={row['mean_normalised_difference']:.3f}")

    return summary


def _plot_item_discrimination_panel(
    ax: plt.Axes, sub: pd.DataFrame, title: str, color: str, label_width: int = 44
) -> None:
    """Draw PSWQ item effects for one comparison, largest effect at the top.

    Args:
        ax: Axes to draw on.
        sub: Item summary rows for one comparison type.
        title: Panel title.
        color: Colour of the points.
        label_width: Maximum characters of item text in each label; longer
            text is cut and ends in "...".
    """
    sub = sub.sort_values(
        ["mean_normalised_difference", "dz", "item"],
        ascending=[False, False, True],
    )
    labels = [
        f"{int(item[-2:])}. {shorten(PSWQ_ITEM_LABELS[item], width=label_width, placeholder='...')}"
        for item in sub["item"]
    ]
    _plot_effect_panel(ax, sub, labels, title, color)


def _plot_effect_panel(
    ax: plt.Axes, sub: pd.DataFrame, labels: list[str], title: str, color: str
) -> None:
    """Draw mean normalised differences with 95% CIs, one row per effect.

    Rows are drawn top to bottom in the order of ``sub``.

    Args:
        ax: Axes to draw on.
        sub: Summary rows with ``mean_normalised_difference``, ``ci_low``
            and ``ci_high``.
        labels: Row labels, in the same order as ``sub``.
        title: Panel title.
        color: Colour of the points.
    """
    sub = sub.reset_index(drop=True)
    y_pos = np.arange(len(sub))
    lower = (sub["mean_normalised_difference"] - sub["ci_low"]).fillna(0)
    upper = (sub["ci_high"] - sub["mean_normalised_difference"]).fillna(0)

    ax.axvline(0, color="0.35", linestyle=":", linewidth=1)
    ax.errorbar(
        sub["mean_normalised_difference"],
        y_pos,
        xerr=[lower.to_numpy(), upper.to_numpy()],
        fmt="o",
        color=color,
        ecolor="0.45",
        elinewidth=1,
        capsize=2,
        markersize=4,
        zorder=3,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_title(title)
    ax.set_xlabel("Mean normalised difference")
    ax.grid(axis="x", color="0.9", linewidth=0.8)
    ax.set_axisbelow(True)
    sns.despine(ax=ax, left=False)


def plot_study1_pswq_item_discrimination(
    summary: pd.DataFrame, output_dir: Path, separate_panels: bool = False
) -> None:
    """Plot Study 1 PSWQ item discrimination results as ranked effect plots."""
    if summary.empty:
        return

    _init_font()
    fig, axes = plt.subplots(1, 2, figsize=(10, 6), sharex=True)
    comparison_specs = [
        ("high_vs_somatic", "Clinical worry vs Somatic symptoms", "#E05D5D"),
        ("high_vs_problem_solving", "Clinical worry vs Problem solving", "#F5A623"),
    ]

    for ax, (comparison_type, title, color) in zip(axes, comparison_specs):
        sub = summary[summary["comparison_type"] == comparison_type].copy()
        _plot_item_discrimination_panel(ax, sub, title, color)

    axes[0].set_ylabel("PSWQ item")
    plt.suptitle("Study 1: PSWQ Item Discrimination", fontsize=12, y=1.01)
    plt.tight_layout()
    for ext in ("png", "svg"):
        kwargs = {"dpi": 150} if ext == "png" else {}
        fig.savefig(
            output_dir / f"study1_pswq_item_discrimination.{ext}",
            bbox_inches="tight",
            **kwargs,
        )
    console.print(f"Saved plot: {output_dir / 'study1_pswq_item_discrimination.png'}")
    plt.close()

    if separate_panels:
        for comparison_type, title, color in comparison_specs:
            fig_single, ax_single = plt.subplots(1, 1, figsize=(5, 6))
            sub = summary[summary["comparison_type"] == comparison_type].copy()
            _plot_item_discrimination_panel(ax_single, sub, title, color)
            ax_single.set_ylabel("PSWQ item")
            plt.suptitle("Study 1: PSWQ Item Discrimination", fontsize=12, y=1.01)
            plt.tight_layout()
            stem = f"study1_pswq_item_discrimination_{comparison_type}"
            for ext in ("png", "svg"):
                kwargs = {"dpi": 150} if ext == "png" else {}
                fig_single.savefig(
                    output_dir / f"{stem}.{ext}",
                    bbox_inches="tight",
                    **kwargs,
                )
            console.print(f"Saved plot: {output_dir / f'{stem}.png'}")
            plt.close(fig_single)


def study1_pswq_reverse_vs_forward_items(df: pd.DataFrame, output_dir: Path) -> None:
    """Test whether the reverse-scored PSWQ items separate the vignettes less well.

    Exploratory, not pre-specified. Compares the 5 reverse-scored
    items (1, 3, 8, 10, 11; ``PSWQ_REVERSE``) with the 11 forward items. For
    each participant and comparison, the item normalised differences from
    ``study1_pswq_item_pairwise_scores`` are averaged within each item type
    and analysed with a 2 (item type) x 2 (comparison) repeated-measures ANOVA
    (partial eta squared). Within each comparison, forward minus reverse is
    tested against 0 with a one-sample t-test (dz = mean difference / SD of
    differences, positive when the forward items separate the vignettes
    more), then again with item 1 left out of the reverse set. Descriptives
    are the mean and SD across participants of each participant's average
    rating (after reverse scoring) for each item type and vignette
    (``low_worry`` is the somatic symptoms vignette). Item type is confounded
    with content: all reverse items describe the absence of worry.

    Args:
        df: Cleaned Study 1 data with one row per participant and vignette.
        output_dir: Folder for the CSV files.

    Returns:
        None. Saves ``study1_pswq_reverse_vs_forward_{anova,tests,means}.csv``
        to ``output_dir`` and prints them.

    Raises:
        ValueError: If a participant lacks a vignette or a PSWQ item score.
    """
    reverse_items = [PSWQ_ITEM_COLS[i] for i in PSWQ_REVERSE]
    forward_items = [c for c in PSWQ_ITEM_COLS if c not in reverse_items]
    reverse_sets = {
        "all_5_items": reverse_items,
        "without_item_1": [c for c in reverse_items if c != "pswq_item_01"],
    }

    _check_within_subject_data(df)
    scores = study1_pswq_item_pairwise_scores(df)
    n = df["participant_id"].nunique()
    if len(scores) != n * len(PSWQ_ITEM_COLS) * 2:
        raise ValueError(
            f"PSWQ item scores are incomplete: expected {n * len(PSWQ_ITEM_COLS) * 2} "
            f"participant x item x comparison rows for {n} participants, got {len(scores)}."
        )
    diffs = scores.pivot(
        index=["participant_id", "comparison_type"], columns="item", values="normalised_difference"
    )

    # Mean normalised difference for each participant, comparison and item type
    type_means = pd.DataFrame(
        {"forward": diffs[forward_items].mean(axis=1), "reverse": diffs[reverse_items].mean(axis=1)}
    )
    anova_data = type_means.melt(
        ignore_index=False, var_name="item_type", value_name="normalised_difference"
    ).reset_index()
    aov = pg.rm_anova(
        data=anova_data,
        dv="normalised_difference",
        within=["item_type", "comparison_type"],
        subject="participant_id",
        effsize="np2",
    )

    test_rows = []
    for ct in ("high_vs_somatic", "high_vs_problem_solving"):
        ct_diffs = diffs.xs(ct, level="comparison_type")
        forward = ct_diffs[forward_items].mean(axis=1)
        for set_name, items in reverse_sets.items():
            reverse = ct_diffs[items].mean(axis=1)
            diff = forward - reverse
            ttest = pg.ttest(diff, 0, alternative="two-sided")
            test_rows.append(
                {
                    "comparison_type": ct,
                    "reverse_item_set": set_name,
                    "n": len(diff),
                    "mean_forward": forward.mean(),
                    "mean_reverse": reverse.mean(),
                    "mean_difference": diff.mean(),
                    "t": float(ttest["T"].iloc[0]),
                    "dof": int(ttest["dof"].iloc[0]),
                    "p_two_sided": float(ttest["p_val"].iloc[0]),
                    "dz": diff.mean() / diff.std(ddof=1),
                    "bf10": float(ttest["BF10"].iloc[0]),
                }
            )
    tests = pd.DataFrame(test_rows)

    ratings = df[["participant_id", "vignette_type"]].assign(
        forward=df[forward_items].mean(axis=1), reverse=df[reverse_items].mean(axis=1)
    )
    means = (
        ratings.melt(id_vars=["participant_id", "vignette_type"], var_name="item_type", value_name="rating")
        .groupby(["vignette_type", "item_type"])["rating"]
        .agg(n="count", mean_rating="mean", sd_rating="std")
        .reset_index()
    )

    _section("PSWQ Reverse vs Forward Items - Study 1 (exploratory, not pre-specified)")
    console.print("[dim]Item type is confounded with content: all reverse items describe the absence of worry.[/dim]")
    for name, table, title in (
        ("anova", aov, f"2 (item type) x 2 (comparison) RM-ANOVA - normalised difference (n={n})"),
        ("tests", tests, "Forward minus reverse items, one-sample t-test against 0"),
        ("means", means, "Mean rating by item type and vignette (after reverse scoring)"),
    ):
        path = output_dir / f"study1_pswq_reverse_vs_forward_{name}.csv"
        table.to_csv(path, index=False)
        console.print(f"\n[bold]{title}[/bold]")
        _print_df(table, include_index=False)
        console.print(f"Saved: {path}")


def _add_panel_letters(fig: plt.Figure, axes: np.ndarray) -> None:
    """Label each panel with a bold lowercase letter at its top-left.

    Letters run left to right, then top to bottom. Each letter sits level
    with the top of its plot area, left of the panel's axis labels, and
    lines up with the other letters in the same column. The figure is drawn
    first so that the layout is final.

    Args:
        fig: Figure holding the panels.
        axes: Panels as a rows-by-columns array.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_figure = fig.transFigure.inverted()
    n_cols = axes.shape[1]
    column_left = [
        min(ax.get_tightbbox(renderer).transformed(to_figure).x0 for ax in axes[:, col])
        for col in range(n_cols)
    ]
    for i, ax in enumerate(axes.flat):
        fig.text(
            column_left[i % n_cols],
            ax.get_position().y1,
            chr(ord("a") + i),
            fontsize=12,
            fontweight="bold",
            ha="left",
            va="bottom",
        )


def _save_document_figure(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    """Save a main figure as a 300 dpi PNG and an SVG at its exact drawn size.

    The figure is not cropped, so every main figure keeps the width
    ``FIGURE_WIDTH_INCHES``.

    Args:
        fig: Figure to save.
        output_dir: Folder for the files.
        stem: File name without extension.
    """
    for ext in ("png", "svg"):
        kwargs = {"dpi": 300} if ext == "png" else {}
        fig.savefig(output_dir / f"{stem}.{ext}", **kwargs)
    console.print(f"Saved plot: {output_dir / f'{stem}.png'}")


def plot_study1_discrimination(
    questionnaire_summary: pd.DataFrame | None,
    item_summary: pd.DataFrame | None,
    output_dir: Path,
) -> None:
    """Plot Study 1 questionnaire-level and PSWQ item-level discrimination together.

    Each column is one comparison with the Clinical worry vignette. The top
    row shows the four questionnaire totals in a fixed order; the bottom row
    shows the 16 PSWQ items ranked by effect. Both rows show the mean
    normalised difference with its 95% CI on a shared x-axis. The PSWQ total
    range is 16 times the item range, so the PSWQ total effect equals the
    mean of the item effects; a dashed line marks it in the item panels.

    Args:
        questionnaire_summary: Summary from
            ``study1_questionnaire_discrimination``.
        item_summary: Summary from ``study1_pswq_item_discrimination``.
        output_dir: Folder for the PNG and SVG files.

    Raises:
        ValueError: If either summary is missing.
        KeyError: If a questionnaire is missing from the questionnaire summary.
    """
    if questionnaire_summary is None or item_summary is None:
        raise ValueError(
            "Both the questionnaire and PSWQ item discrimination summaries are "
            "needed for the Study 1 discrimination figure."
        )

    _init_font()
    # (questionnaire comparison, item comparison, title, colour of comparison vignette)
    comparison_specs = [
        ("high_vs_low", "high_vs_somatic", "Clinical worry vs\nSomatic symptoms", "#E05D5D"),
        (
            "high_vs_problem_solving",
            "high_vs_problem_solving",
            "Clinical worry vs\nProblem solving",
            "#F5A623",
        ),
    ]
    # Extra gap between the questionnaire row and the item row (about 6 mm);
    # the figure is taller by the same amount so the panels keep their size.
    row_gap_inches = 0.25
    fig_height = 6.2 + row_gap_inches
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(FIGURE_WIDTH_INCHES, fig_height),
        sharex=True,
        layout="constrained",
        gridspec_kw={"height_ratios": [len(CONTRAST_QUESTIONNAIRES), len(PSWQ_ITEM_COLS)]},
    )
    fig.get_layout_engine().set(
        hspace=plt.rcParams["figure.constrained_layout.hspace"] + row_gap_inches / fig_height
    )

    for col, (q_type, item_type, title, color) in enumerate(comparison_specs):
        q_sub = (
            questionnaire_summary[questionnaire_summary["comparison_type"] == q_type]
            .set_index("questionnaire")
            .loc[CONTRAST_QUESTIONNAIRES]
        )
        labels = [QUESTIONNAIRE_TITLES[q] for q in q_sub.index]
        _plot_effect_panel(axes[0, col], q_sub, labels, title, color)
        axes[0, col].set_xlabel("")

        item_sub = item_summary[item_summary["comparison_type"] == item_type]
        _plot_item_discrimination_panel(axes[1, col], item_sub, "", color, label_width=32)
        axes[1, col].set_xlabel("")
        axes[1, col].axvline(
            q_sub.loc["pswq_total", "mean_normalised_difference"],
            color=color,
            linestyle="--",
            linewidth=1,
            zorder=1,
        )
        axes[1, col].set_title("Dashed line: PSWQ total", loc="right", fontsize=7, color="0.35")

    axes[0, 0].set_ylabel("Questionnaire")
    axes[1, 0].set_ylabel("PSWQ item")
    fig.supxlabel("Mean normalised difference")
    _add_panel_letters(fig, axes)
    _save_document_figure(fig, output_dir, "study1_discrimination")
    plt.close(fig)


def _raincloud(
    ax: plt.Axes,
    plot_df: pd.DataFrame,
    category_col: str,
    value_col: str,
    order: list[str],
    palette: dict[str, str],
) -> None:
    """Draw a compact raincloud plot with a half violin, boxplot, and raw points."""
    x_positions = np.arange(len(order), dtype=float)

    for idx, label in enumerate(order):
        values = (
            plot_df.loc[plot_df[category_col] == label, value_col].dropna().astype(float).to_numpy()
        )
        if len(values) == 0:
            continue

        color = palette[label]

        if len(values) >= 2 and not np.allclose(values, values[0]):
            value_sd = float(np.std(values, ddof=1))
            padding = max(value_sd * 0.6, 0.5)
            y_grid = np.linspace(values.min() - padding, values.max() + padding, 256)
            density = gaussian_kde(values)(y_grid)
            if np.max(density) > 0:
                density = 0.28 * density / np.max(density)
                ax.fill_betweenx(
                    y_grid,
                    idx,
                    idx - density,
                    facecolor=color,
                    edgecolor="0.25",
                    linewidth=1,
                    alpha=0.4,
                    zorder=1,
                )
                ax.plot(idx - density, y_grid, color="0.25", linewidth=1, zorder=2)

        box = ax.boxplot(
            values,
            positions=[idx],
            widths=0.14,
            patch_artist=True,
            showfliers=False,
            whis=(0, 100),
            zorder=3,
        )
        for patch in box["boxes"]:
            patch.set(facecolor="white", edgecolor="0.25", linewidth=1)
        for median in box["medians"]:
            median.set(color="0.25", linewidth=1.2)
        for whisker in box["whiskers"]:
            whisker.set(color="0.25", linewidth=1)
        for cap in box["caps"]:
            cap.set(color="0.25", linewidth=1)

        rng = np.random.default_rng(1000 + idx)
        jitter = rng.uniform(0.08, 0.26, size=len(values))
        ax.scatter(
            np.full(len(values), idx) + jitter,
            values,
            s=10,
            color=color,
            alpha=0.55,
            edgecolors="white",
            linewidths=0.35,
            zorder=4,
        )

    ax.set_xlim(-0.45, len(order) - 0.45 + 0.35)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(order)
    ax.set_axisbelow(True)


def _plot_raincloud_panel(
    ax: plt.Axes,
    plot_df: pd.DataFrame,
    category_col: str,
    value_col: str,
    order: list[str],
    palette: dict[str, str],
) -> None:
    """Draw a single raincloud panel with common styling."""
    _raincloud(ax, plot_df, category_col, value_col, order, palette)
    title = QUESTIONNAIRE_TITLES.get(value_col, value_col.replace("_", " ").title())
    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel("Score")
    sns.despine()


def plot_study1(
    df: pd.DataFrame, output_dir: Path, separate_panels: bool = False
):
    """Create raincloud plots of questionnaire scores by vignette type."""
    _init_font()
    fig, axes = plt.subplots(2, 3, figsize=(FIGURE_WIDTH_INCHES, 4.4), layout="constrained")
    axes = axes.flatten()

    palette = {
        VIGNETTE_LABELS["high_worry"]: "#4A90D9",
        VIGNETTE_LABELS["low_worry"]: "#E05D5D",
        VIGNETTE_LABELS["problem_solving"]: "#F5A623",
    }

    for i, col in enumerate(QUESTIONNAIRE_COLS["study1"]):
        ax = axes[i]
        plot_df = df[["vignette_type", col]].copy()
        plot_df["vignette_label"] = plot_df["vignette_type"].map(VIGNETTE_LABELS)
        order = [VIGNETTE_LABELS[v] for v in VIGNETTE_ORDER]
        _plot_raincloud_panel(ax, plot_df, "vignette_label", col, order, palette)
        # Two-line labels so the three vignettes fit under a narrow panel
        ax.set_xticklabels([label.replace(" ", "\n") for label in order])

        # Keep the PSWQ cutoffs visible but visually quiet.
        if col == "pswq_total":
            cutoff_label_x = ax.get_xlim()[1] - 0.03
            for cutoff in PSWQ_CUTOFFS:
                ax.axhline(
                    y=cutoff,
                    color="0.35",
                    linestyle=":",
                    linewidth=0.8,
                    alpha=0.9,
                    zorder=4,
                )
                ax.text(
                    cutoff_label_x,
                    cutoff,
                    str(cutoff),
                    ha="right",
                    # The lowest label goes below its line so it clears the next one
                    va="top" if cutoff == min(PSWQ_CUTOFFS) else "bottom",
                    fontsize=7,
                    color="0.35",
                )

    _add_panel_letters(fig, axes.reshape(2, 3))
    _save_document_figure(fig, output_dir, "study1_scores_by_vignette")
    plt.close(fig)

    if separate_panels:
        for col in QUESTIONNAIRE_COLS["study1"]:
            fig_single, ax_single = plt.subplots(1, 1, figsize=(5, 4))
            plot_df = df[["vignette_type", col]].copy()
            plot_df["vignette_label"] = plot_df["vignette_type"].map(VIGNETTE_LABELS)
            order = [VIGNETTE_LABELS[v] for v in VIGNETTE_ORDER]
            _plot_raincloud_panel(
                ax_single, plot_df, "vignette_label", col, order, palette
            )

            if col == "pswq_total":
                cutoff_label_x = ax_single.get_xlim()[1] - 0.03
                for cutoff in PSWQ_CUTOFFS:
                    ax_single.axhline(
                        y=cutoff,
                        color="0.35",
                        linestyle=":",
                        linewidth=0.8,
                        alpha=0.9,
                        zorder=4,
                    )
                    ax_single.text(
                        cutoff_label_x,
                        cutoff,
                        str(cutoff),
                        ha="right",
                        va="bottom",
                        fontsize=7,
                        color="0.35",
                    )

            plt.tight_layout()
            stem = f"study1_scores_by_vignette_{col}"
            for ext in ("png", "svg"):
                kwargs = {"dpi": 150} if ext == "png" else {}
                fig_single.savefig(
                    output_dir / f"{stem}.{ext}",
                    bbox_inches="tight",
                    **kwargs,
                )
            console.print(f"Saved plot: {output_dir / f'{stem}.png'}")
            plt.close(fig_single)


# ────────────────────────────────────────────────────────────
# Study 2 analyses
# ────────────────────────────────────────────────────────────


def descriptives_study2(df: pd.DataFrame):
    """Print descriptive statistics for Study 2."""
    _section("Descriptive Statistics - Study 2")

    for col in QUESTIONNAIRE_COLS["study2"]:
        console.print(f"\n[bold]{col} by condition[/bold]")
        table = df.groupby("condition")[col].agg(["mean", "std", "count"])
        _print_df(table.round(2))


def ttests_study2(df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    """Compare the worry and anhedonia conditions on each questionnaire score.

    Runs a Welch t-test (which does not assume equal variances) for each of
    the six scores. The six p-values are treated as one family and corrected
    with the Benjamini-Hochberg false discovery rate, the main correction, as
    in Study 1. Holm-corrected p-values are added for reference. The mean
    difference, its 95% confidence interval and Cohen's d are all worry minus
    anhedonia, so a positive value means higher scores in the worry
    condition. Pingouin reports d without a sign, so the sign of the mean
    difference is added to it.

    Args:
        df: Study 2 data after exclusions, one row per participant, with a
            ``condition`` column and the questionnaire score columns.
        output_dir: Folder where ``study2_ttests.csv`` is saved.

    Returns:
        One row per questionnaire with the group sizes and means, the mean
        difference, the Welch t-test (t, degrees of freedom, uncorrected
        p-value), the FDR- and Holm-corrected p-values, Cohen's d, the 95%
        confidence interval of the mean difference and the Bayes factor BF10.

    Raises:
        ValueError: If either condition has fewer than two scores for a
            questionnaire, because the correction needs all six tests.
    """
    _section("Independent T-Tests - Study 2 (worry vs anhedonia)")

    rows = []
    for col in QUESTIONNAIRE_COLS["study2"]:
        worry = df.loc[df["condition"] == "worry", col].dropna()
        anhedonia = df.loc[df["condition"] == "anhedonia", col].dropna()

        if len(worry) < 2 or len(anhedonia) < 2:
            raise ValueError(
                f"Too few participants for the {col} t-test "
                f"(worry {len(worry)}, anhedonia {len(anhedonia)})."
            )

        ttest = pg.ttest(worry, anhedonia, paired=False, correction=True).iloc[0]
        mean_difference = worry.mean() - anhedonia.mean()
        rows.append(
            {
                "questionnaire": col,
                "n_worry": len(worry),
                "n_anhedonia": len(anhedonia),
                "mean_worry": worry.mean(),
                "mean_anhedonia": anhedonia.mean(),
                "mean_difference": mean_difference,
                "t": ttest["T"],
                "dof": ttest["dof"],
                "p_unc": ttest["p_val"],
                "p_fdr": np.nan,  # filled in below, across all six tests
                "p_holm": np.nan,
                "cohen_d": np.sign(mean_difference) * ttest["cohen_d"],
                "ci95_low": ttest["CI95"][0],
                "ci95_high": ttest["CI95"][1],
                "bf10": ttest["BF10"],
            }
        )

    results = pd.DataFrame(rows)
    results["p_fdr"] = false_discovery_control(results["p_unc"].to_numpy(), method="bh")
    results["p_holm"] = pg.multicomp(results["p_unc"].to_numpy(), method="holm")[1]

    _print_df(results.set_index("questionnaire"))
    results.to_csv(output_dir / "study2_ttests.csv", index=False)
    console.print(f"\nSaved t-tests: {output_dir / 'study2_ttests.csv'}")

    return results


def study2_pswq_cutoff_proportions(df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    """Find the share of each Study 2 condition at or above each PSWQ cut-off.

    For each cut-off in ``PSWQ_CUTOFFS`` and each condition, counts the
    participants whose PSWQ total is at or above the cut-off and gives a
    Wilson 95% confidence interval for that proportion. This is descriptive
    only, as in Study 1: the condition difference in PSWQ is already tested
    by the t-test, and a test at each cut-off would add three more
    uncorrected p-values.

    Args:
        df: Study 2 data after exclusions, one row per participant, with
            ``condition`` and ``pswq_total`` columns.
        output_dir: Folder where ``study2_pswq_cutoff_proportions.csv`` is
            saved.

    Returns:
        One row per cut-off and condition with the number of participants,
        the number at or above the cut-off, that proportion and its 95%
        confidence interval.
    """
    _section("PSWQ Cut-off Proportions - Study 2")

    rows = []
    for cutoff in PSWQ_CUTOFFS:
        for condition in CONDITION_LABELS:
            scores = df.loc[df["condition"] == condition, "pswq_total"].dropna()
            n = len(scores)
            n_above = int((scores >= cutoff).sum())
            ci = binomtest(n_above, n).proportion_ci(confidence_level=0.95, method="wilson")
            rows.append(
                {
                    "cutoff": cutoff,
                    "condition": condition,
                    "n": n,
                    "n_at_or_above_cutoff": n_above,
                    "proportion_at_or_above_cutoff": n_above / n,
                    "ci_low": ci.low,
                    "ci_high": ci.high,
                }
            )

    results = pd.DataFrame(rows)
    _print_df(results, include_index=False)
    results.to_csv(output_dir / "study2_pswq_cutoff_proportions.csv", index=False)
    console.print(
        f"\nSaved cut-off proportions: {output_dir / 'study2_pswq_cutoff_proportions.csv'}"
    )

    return results


def sticsa_subscale_comparison_study2(df: pd.DataFrame):
    """Compare STICSA cognitive vs somatic anxiety across conditions."""
    _section("STICSA Subscale Comparison - Study 2")

    long_df = pd.concat(
        [
            df[["participant_id", "condition", "sticsa_cognitive"]]
            .rename(columns={"sticsa_cognitive": "score"})
            .assign(subscale="cognitive", score=lambda x: x["score"] / 10),
            df[["participant_id", "condition", "sticsa_somatic"]]
            .rename(columns={"sticsa_somatic": "score"})
            .assign(subscale="somatic", score=lambda x: x["score"] / 11),
        ],
        ignore_index=True,
    )

    console.print("\n[bold]Subscale means by condition[/bold]")
    summary = long_df.groupby(["condition", "subscale"])["score"].agg(
        ["mean", "std", "count"]
    )
    _print_df(summary.round(3))

    if long_df["participant_id"].nunique() < 2:
        console.print("[yellow]Too few participants for mixed ANOVA[/yellow]")
        return None

    anova = pg.mixed_anova(
        data=long_df,
        dv="score",
        within="subscale",
        between="condition",
        subject="participant_id",
    )

    console.print("\n[bold]Mixed ANOVA: condition x subscale[/bold]")
    _print_df(anova.round(4), include_index=False)

    diff = long_df.pivot(index="participant_id", columns="subscale", values="score")
    diff["cognitive_minus_somatic"] = diff["cognitive"] - diff["somatic"]
    diff = diff.join(df[["participant_id", "condition"]].drop_duplicates().set_index("participant_id"))

    console.print("\n[bold]Cognitive minus somatic difference by condition[/bold]")
    diff_summary = diff.groupby("condition")["cognitive_minus_somatic"].agg(
        ["mean", "std", "count"]
    )
    _print_df(diff_summary.round(3))

    if diff["condition"].nunique() == 2:
        worry = diff.loc[diff["condition"] == "worry", "cognitive_minus_somatic"].dropna()
        anhedonia = diff.loc[
            diff["condition"] == "anhedonia", "cognitive_minus_somatic"
        ].dropna()
        if len(worry) >= 2 and len(anhedonia) >= 2:
            ttest = pg.ttest(worry, anhedonia, paired=False)
            console.print("\n[bold]Difference-score t-test[/bold]")
            _print_df(ttest.round(4), include_index=False)
        else:
            logger.warning(
                "Too few difference scores (worry %d, anhedonia %d); skipping the "
                "STICSA cognitive minus somatic t-test.",
                len(worry),
                len(anhedonia),
            )
    else:
        logger.warning(
            "Only one condition present; skipping the STICSA cognitive minus "
            "somatic t-test."
        )

    return anova


def describe_conditions_study2(participants: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    """Describe age and sex in the worry and anhedonia groups.

    This is descriptive only: no significance tests are run. Every sex value
    that occurs is counted, including ``Prefer not to say``.

    Args:
        participants: Retained participants, one row each, with ``condition``,
            ``age`` and ``sex`` (the result of ``describe_demographics``).
        output_dir: Folder for ``study2_demographics_by_condition.csv``.

    Returns:
        The saved table, with one row per condition.

    Raises:
        ValueError: If either condition has no participants.
    """
    _section("Age and Sex by Condition - Study 2")

    groups = {c: participants[participants["condition"] == c] for c in ("worry", "anhedonia")}
    for condition, group in groups.items():
        if group.empty:
            raise ValueError(f"No retained participants in the {condition} condition")

    # ── Summary for each condition ──
    sex_values = sorted(participants["sex"].unique())
    summary_rows = []
    for condition, group in groups.items():
        age = group["age"]
        summary_rows.append(
            {
                "condition": condition,
                "n": len(group),
                "age_mean": round(float(age.mean()), 2),
                "age_sd": round(float(age.std(ddof=1)), 2),
                **_sex_columns(group, sex_values),
            }
        )
    summary = pd.DataFrame(summary_rows)
    console.print("\n[bold]Age and sex by condition[/bold]")
    _print_df(summary.set_index("condition"))

    summary_path = output_dir / "study2_demographics_by_condition.csv"
    summary.to_csv(summary_path, index=False)
    console.print(f"Saved age and sex by condition: {summary_path}")
    return summary


def study2_mixed_anova(df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    """Test whether the condition difference varies across questionnaires in Study 2.

    Runs a 2 (condition, between participants) x 5 (questionnaire, within
    participants) mixed ANOVA on STICSA cognitive, STICSA somatic, PSWQ, PTQ
    and RRQ rumination scores. STICSA total is left out because it is the sum of the two
    subscales. The main analysis uses POMP scores (percent of maximum
    possible: (score - minimum) / range x 100), so every questionnaire runs
    from 0 to 100. As a robustness check, the same ANOVA is run on z-scores,
    with each questionnaire standardised across all retained participants.

    Pingouin gives the Greenhouse-Geisser epsilon only for the questionnaire
    row. The same epsilon applies to the interaction, which shares its error
    term, so both rows get corrected degrees of freedom (``DF1_GG``,
    ``DF2_GG``) and a corrected p-value (``p_GG``) from their own F.
    Pingouin's ``p_GG_corr`` is dropped: it comes from a one-way
    repeated-measures ANOVA that ignores condition, so it does not match the
    F in this table.

    Args:
        df: Study 2 data after exclusions, one row per participant, with
            ``participant_id``, ``condition`` and the questionnaire score
            columns.
        output_dir: Folder where ``study2_mixed_anova.csv`` is saved.

    Returns:
        The ANOVA tables for both score types, stacked, with a ``score_type``
        column (``"pomp"`` or ``"z"``).

    Raises:
        ValueError: If any POMP score is missing or outside 0-100, which
            means a score or its assumed minimum or range is wrong.
    """
    _section("Mixed ANOVA - Study 2 (condition x questionnaire)")

    questionnaires = list(QUESTIONNAIRE_MINIMUMS)
    scores = df[questionnaires]
    minimums = pd.Series(QUESTIONNAIRE_MINIMUMS)
    ranges = pd.Series(QUESTIONNAIRE_RANGES)[questionnaires]
    pomp = (scores - minimums) / ranges * 100
    if not ((pomp >= 0) & (pomp <= 100)).all().all():
        raise ValueError("Study 2 POMP scores are missing or outside 0-100.")
    z_scores = (scores - scores.mean()) / scores.std()

    tables = []
    for score_type, converted in (("pomp", pomp), ("z", z_scores)):
        long_df = pd.concat([df[["participant_id", "condition"]], converted], axis=1).melt(
            id_vars=["participant_id", "condition"],
            var_name="questionnaire",
            value_name="score",
        )
        aov = pg.mixed_anova(
            data=long_df,
            dv="score",
            within="questionnaire",
            between="condition",
            subject="participant_id",
            effsize="np2",
            correction=True,
        ).drop(columns="p_GG_corr")

        # Condition row keeps eps missing, so its corrected values stay missing.
        within_rows = aov["Source"].isin(["questionnaire", "Interaction"])
        aov.loc[within_rows, "eps"] = aov.loc[aov["Source"] == "questionnaire", "eps"].iloc[0]
        aov["DF1_GG"] = aov["DF1"] * aov["eps"]
        aov["DF2_GG"] = aov["DF2"] * aov["eps"]
        aov["p_GG"] = f_dist.sf(aov["F"], aov["DF1_GG"], aov["DF2_GG"])
        aov.insert(0, "score_type", score_type)

        label = "POMP scores" if score_type == "pomp" else "z-scores"
        console.print(f"\n[bold]{label}[/bold]")
        _print_df(
            aov[["Source", "DF1", "DF2", "F", "p_unc", "np2", "eps", "p_GG", "W_spher"]],
            include_index=False,
        )
        tables.append(aov)

    results = pd.concat(tables, ignore_index=True)
    results.to_csv(output_dir / "study2_mixed_anova.csv", index=False)
    console.print(f"\nSaved mixed ANOVA: {output_dir / 'study2_mixed_anova.csv'}")

    return results


def plot_study2(
    df: pd.DataFrame, output_dir: Path, separate_panels: bool = False
):
    """Create raincloud plots of questionnaire scores by condition."""
    _init_font()
    fig, axes = plt.subplots(2, 3, figsize=(FIGURE_WIDTH_INCHES, 4.4), layout="constrained")
    axes = axes.flatten()

    palette = {"Worry": "#4A90D9", "Anhedonia": "#E05D5D"}

    for i, col in enumerate(QUESTIONNAIRE_COLS["study2"]):
        ax = axes[i]
        plot_df = df[["condition", col]].copy()
        plot_df["condition_label"] = plot_df["condition"].map(CONDITION_LABELS)
        order = ["Worry", "Anhedonia"]
        _plot_raincloud_panel(ax, plot_df, "condition_label", col, order, palette)

    _add_panel_letters(fig, axes.reshape(2, 3))
    _save_document_figure(fig, output_dir, "study2_scores_by_condition")
    plt.close(fig)

    if separate_panels:
        for col in QUESTIONNAIRE_COLS["study2"]:
            fig_single, ax_single = plt.subplots(1, 1, figsize=(5, 4))
            plot_df = df[["condition", col]].copy()
            plot_df["condition_label"] = plot_df["condition"].map(CONDITION_LABELS)
            order = ["Worry", "Anhedonia"]
            _plot_raincloud_panel(
                ax_single, plot_df, "condition_label", col, order, palette
            )

            plt.tight_layout()
            stem = f"study2_scores_by_condition_{col}"
            for ext in ("png", "svg"):
                kwargs = {"dpi": 150} if ext == "png" else {}
                fig_single.savefig(
                    output_dir / f"{stem}.{ext}",
                    bbox_inches="tight",
                    **kwargs,
                )
            console.print(f"Saved plot: {output_dir / f'{stem}.png'}")
            plt.close(fig_single)


# ────────────────────────────────────────────────────────────
# Main
# ────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Analyse PSWQ study data")
    parser.add_argument(
        "--data", default="data", help="Directory containing raw JSON files"
    )
    parser.add_argument(
        "--output", default="results", help="Output directory for plots and CSVs"
    )
    parser.add_argument(
        "--separate-panels",
        action="store_true",
        help="Save each sub-panel as a standalone figure in addition to the combined figure",
    )
    parser.add_argument(
        "--attention-rule",
        choices=ATTENTION_RULES,
        default="pass_rate",
        help=(
            "Attention-check exclusion rule for both studies: 'pass_rate' "
            "excludes if fewer than 80%% of checks were passed (default), "
            "'two_failures' if 2 or more were failed, 'none' makes no "
            "attention-check exclusions"
        ),
    )
    args = parser.parse_args()

    data_dir = Path(args.data)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    separate_panels = args.separate_panels

    # ── Study 1 ──
    raw1 = load_raw(data_dir, "study_1")
    df1 = process_study1(raw1)
    df1.to_csv(output_dir / "study1_scored.csv", index=False)
    console.print(f"Saved scored data: {output_dir / 'study1_scored.csv'}")

    df1_clean, step1 = apply_exclusions(df1, "Study 1", args.attention_rule)
    df1_clean.to_csv(output_dir / "study1_clean.csv", index=False)
    save_sample_description(raw1, df1, step1, "Study 1", output_dir)

    describe_demographics(
        df1, df1_clean, load_demographics(data_dir, "study_1"), "study_1", output_dir
    )

    descriptives_study1(df1_clean)

    # ── PSWQ cutoff analyses ──
    cutoff_df = pd.concat(
        [
            study1_pswq_cutoff_analysis(df1_clean, cutoff=cutoff)
            for cutoff in PSWQ_CUTOFFS
        ],
        ignore_index=True,
    )
    _section("PSWQ Cutoff Analyses - Study 1")
    for cutoff in PSWQ_CUTOFFS:
        cutoff_subset = cutoff_df[cutoff_df["cutoff"] == cutoff]

        console.print(f"\n[bold]Mean vs cutoff ({cutoff})[/bold]")
        mean_table = cutoff_subset[
            cutoff_subset["analysis_type"] == "mean_vs_cutoff"
        ][
            [
                "vignette_label",
                "n",
                "mean_pswq_total",
                "sd_pswq_total",
                "mean_difference_from_cutoff",
                "t",
                "dof",
                "p_unc",
                "effect_size",
                "bf10",
                "bf01",
                "posterior_ci_low",
                "posterior_ci_high",
                "p_mu_ge_cutoff",
            ]
        ].set_index("vignette_label")
        _print_df(mean_table.round(3))

        console.print(f"\n[bold]Proportion at or above cutoff (>= {cutoff})[/bold]")
        prop_table = cutoff_subset[
            cutoff_subset["analysis_type"] == "cutoff_proportion"
        ][
            [
                "vignette_label",
                "n",
                "n_at_or_above_cutoff",
                "proportion_at_or_above_cutoff",
                "ci_low",
                "ci_high",
            ]
        ].set_index("vignette_label")
        _print_df(prop_table.round(3))

    cutoff_path = output_dir / "study1_pswq_cutoff_analysis.csv"
    cutoff_df.to_csv(cutoff_path, index=False)
    console.print(f"\nSaved cutoff analysis: {cutoff_path}")

    # ── Questionnaire discrimination analysis ──
    questionnaire_summary = study1_questionnaire_discrimination(df1_clean, output_dir)

    # ── Within-subject discrimination analysis ──
    study1_within_subject_discrimination(df1_clean, output_dir)

    # ── PSWQ item-level discrimination analysis ──
    item_summary = study1_pswq_item_discrimination(
        df1_clean, output_dir, separate_panels=separate_panels
    )
    plot_study1_discrimination(questionnaire_summary, item_summary, output_dir)

    rm_anova_study1(df1_clean, output_dir)
    plot_study1(df1_clean, output_dir, separate_panels=separate_panels)

    # ── PSWQ reverse vs forward items (exploratory) ──
    study1_pswq_reverse_vs_forward_items(df1_clean, output_dir)

    # ── Study 2 ──
    raw2 = load_raw(data_dir, "study_2")
    df2 = process_study2(raw2)
    df2.to_csv(output_dir / "study2_scored.csv", index=False)
    console.print(f"Saved scored data: {output_dir / 'study2_scored.csv'}")

    df2_clean, step2 = apply_exclusions(df2, "Study 2", args.attention_rule)
    df2_clean.to_csv(output_dir / "study2_clean.csv", index=False)
    save_sample_description(raw2, df2, step2, "Study 2", output_dir)

    participants2 = describe_demographics(
        df2, df2_clean, load_demographics(data_dir, "study_2"), "study_2", output_dir
    )
    describe_conditions_study2(participants2, output_dir)

    descriptives_study2(df2_clean)
    ttests_study2(df2_clean, output_dir)
    study2_pswq_cutoff_proportions(df2_clean, output_dir)
    sticsa_subscale_comparison_study2(df2_clean)
    study2_mixed_anova(df2_clean, output_dir)
    plot_study2(df2_clean, output_dir, separate_panels=separate_panels)

    _section("All analyses complete")


if __name__ == "__main__":
    main()
