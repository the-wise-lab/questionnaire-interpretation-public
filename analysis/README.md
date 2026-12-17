# Analysis reference

How to run the analysis is in the [main README](../README.md): `uv sync --locked`, then `uv run analyse`. This page explains the exclusions and the scoring, and lists every output file.

| File | What it does |
|---|---|
| `analyse.py` | The whole pipeline, run by `uv run analyse` |
| `scoring.py` | Questionnaire scoring and attention-check pass/fail |

## Options

| Option | Default | What it does |
|---|---|---|
| `--data` | `data` | Folder with the data files |
| `--output` | `results` | Folder for the tables and figures |
| `--attention-rule` | `pass_rate` | Attention-check exclusion rule: `pass_rate` (pre-registered), `two_failures` or `none` |
| `--separate-panels` | off | Also save each figure panel as its own file |

The two other attention-check rules are sensitivity analyses that were not pre-registered:

```bash
uv run analyse --attention-rule two_failures --output results/sensitivity_attention_two_failures
uv run analyse --attention-rule none --output results/sensitivity_attention_none
```

## Exclusion Criteria

Participants are excluded in this order (records with no task data at all are dropped before these steps):
1. **Incomplete**: did not finish the study.
2. **Missing required analysis data**: a questionnaire with no responses, or (Study 1) any missing PSWQ item.
3. **Bot/honeypot**: flagged by automated detection.
4. **Attention checks**: the PSWQ, PTQ and RRQ Rumination Subscale each contain one attention check, so there are 9 checks in Study 1 (one set per vignette) and 3 in Study 2. As pre-registered (https://osf.io/7yzw2), a check is passed only by the most correct or second most correct response; any other response, or a missing one, is a failure. The rule, set with `--attention-rule` for both studies, is one of:
   - `pass_rate` (default, pre-registered): exclude if fewer than 80% of checks were passed (2 or more failures in Study 1, 1 or more in Study 2).
   - `two_failures`: exclude if 2 or more checks were failed, in both studies.
   - `none`: no attention-check exclusions.

The STICSA check ("My hands have five fingers each") is not used, which is a deviation from the pre-registration: the instructions ask how often each statement is true, but the answers run from "Not at all" to "Very much so", so "Not at all" is an ambiguous answer rather than a clear failure.

Pass or fail for each check is in `study1_scored.csv` (one row per vignette) and `study2_scored.csv`, in the `*_attention_passed` columns. [Options](#options) gives the commands for rerunning everything under the other two rules.

## Questionnaires and scoring

Items are scored from 1, so the lowest possible total equals the number of items. Totals are sums of item scores, after reverse-scoring where noted. Reverse-scored items are transformed as (number of options + 1) − response.

| Questionnaire | Items | Options | Scores | Reverse-scored items |
|---|---|---|---|---|
| STICSA: State-Trait Inventory for Cognitive and Somatic Anxiety | 21 | 4 | total; cognitive (10 items); somatic (11 items) | none |
| PSWQ: Penn State Worry Questionnaire | 16 | 5 | total, and each item | 1, 3, 8, 10, 11 |
| PTQ: Perseverative Thinking Questionnaire | 15 | 5 | total | none |
| RRQ Rumination Subscale: the 12 rumination items of the Rumination-Reflection Questionnaire (Trapnell & Campbell, 1999) | 12 | 5 | total | 6, 9, 10 |

**RRQ naming.** In the code and the output files, the RRQ Rumination Subscale is called `rrs` (for example `rrs_total` and `rrs_attention_passed`). The task showed participants the title "Ruminative Response Style Questionnaire", which is also the name in the pre-registration. It is not the 22-item Ruminative Responses Scale (Nolen-Hoeksema).

## Output files

All files are written to `results/`, or to the folder given with `--output`. Figures are saved as both PNG and SVG; git ignores them, so only the CSV files are tracked.

### Both studies

| File | Contents |
|---|---|
| `study{1,2}_scored.csv` | Every participant with task data: scores, attention-check pass/fail, bot flags and completion time. Study 1 has one row per vignette |
| `study{1,2}_clean.csv` | The same, for retained participants only |
| `study{1,2}_exclusion_flow.csv` | Number excluded at each step, counting each participant once, at the first step that excludes them. Study 2 is also split by condition |
| `study{1,2}_sample_descriptives.csv` | For the Methods: records vs participants, attention-check failure rates (before the bot and attention exclusions), and median completion time (from after the consent page to the end of the study). Study 1 also has vignette sets, character gender and presentation order; Study 2 has comprehension-check attempts |
| `study{1,2}_demographics_summary.csv` | Age and sex, for all participants and for retained ones |

### Study 1

| File | Contents |
|---|---|
| `study1_rm_anova.csv` | One-way repeated-measures ANOVA for each questionnaire across the three vignettes: *F*, df, *p*, ηp², Mauchly's test, and Greenhouse–Geisser ε, corrected df and *p* |
| `study1_rm_anova_posthoc.csv` | Paired t-tests between vignettes, FDR-corrected within each questionnaire |
| `study1_pswq_cutoff_analysis.csv` | PSWQ total against the cut-offs 45, 50 and 62 for each vignette: one-sample t-test, Bayes factors and posterior interval for the mean, and the proportion at or above each cut-off with a Wilson 95% CI |
| `study1_questionnaire_pairwise_scores.csv` | Each participant's high-worry minus comparison-vignette difference for each questionnaire, raw and normalised by the score range |
| `study1_questionnaire_pairwise_summary.csv` | Mean normalised difference for each questionnaire and comparison, with 95% CI, t-test against 0, *d*z, and the shares of participants who rated the high-worry vignette higher, the same, or lower |
| `study1_questionnaire_pairwise_anova.csv` | 4 (questionnaire) × 2 (comparison) RM-ANOVA on the normalised differences, with ηp² and Greenhouse–Geisser corrections |
| `study1_questionnaire_pairwise_posthoc_collapsed.csv` | Pairwise tests between questionnaires, averaged over the two comparisons (FDR-corrected) |
| `study1_questionnaire_pairwise_posthoc_high_vs_low.csv`, `..._high_vs_problem_solving.csv` | The same, within each comparison |
| `study1_within_subject_discrimination.csv` | For each questionnaire: how often a participant's scores put each pair of vignettes, and all three, in the intended order. Bootstrap 95% CIs |
| `study1_within_subject_questionnaire_comparisons.csv` | Differences between each questionnaire and the PSWQ on those measures |
| `study1_within_subject_rank_confusion.csv` | Which rank (highest, middle, lowest) each vignette received |
| `study1_pswq_item_pairwise_scores.csv` | Each participant's high-worry minus comparison difference for each PSWQ item |
| `study1_pswq_item_pairwise_summary.csv` | The same summary as for the questionnaires, for each PSWQ item, with FDR-corrected *p* and rankings |
| `study1_pswq_item_means.csv` | Mean and SD of each PSWQ item (after reverse scoring) for each vignette |
| `study1_pswq_reverse_vs_forward_anova.csv`, `..._tests.csv`, `..._means.csv` | Exploratory, not pre-registered: whether the reverse-scored PSWQ items separate the vignettes less well than the forward items |
| `study1_scores_by_vignette.png` | Raincloud plots of each questionnaire score by vignette, with the PSWQ cut-offs |
| `study1_discrimination.png` | Mean normalised difference with 95% CI for each questionnaire and each PSWQ item |
| `study1_pswq_item_discrimination.png` | PSWQ items ranked by how well they separate the vignettes |

In the file names, `low_worry` is the somatic-symptoms vignette.

### Study 2

| File | Contents |
|---|---|
| `study2_demographics_by_condition.csv` | Age and sex in each condition (descriptive only) |
| `study2_ttests.csv` | Worry vs anhedonia Welch t-test for each score: mean difference, *t*, df, *p*, FDR- and Holm-corrected *p*, Cohen's *d*, 95% CI and BF₁₀ |
| `study2_pswq_cutoff_proportions.csv` | Proportion of each condition at or above each PSWQ cut-off, with Wilson 95% CIs |
| `study2_mixed_anova.csv` | 2 (condition) × 5 (questionnaire) mixed ANOVA on percent-of-maximum scores, plus the same on z-scores, with Greenhouse–Geisser corrections |
| `study2_scores_by_condition.png` | Raincloud plots of each questionnaire score by condition |

With `--separate-panels`, each panel of the raincloud and PSWQ item figures is also saved on its own (`..._{score}.png` or `..._{comparison}.png`).

The console also prints the main tables while the pipeline runs, but the CSV files are the full record.
