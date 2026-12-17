# Data

Anonymised participant data. Each study has two files:

- `study_{1,2}_demographics.csv`: one row per participant, with `participant_id`, `age` and `sex`.
- `study_{1,2}_raw.json`: one record per participant, as saved by the online task.

Each record in the JSON files contains:

| Field | Contents |
|---|---|
| `participant_id` | Random participant code. People who took part in both studies have the same code in each |
| `study` | Study number |
| `consent`, `completed` | Whether the participant consented and finished the study |
| `study_date`, `duration_s` | Date of taking part, and time taken in seconds |
| `bot_check` | Automated checks for bots: a hidden honeypot question, browser flags, and time spent on each page |
| `vignette_assignments` | Study 1: the three vignettes in the order shown (type, version, and the character's name and gender) |
| `vignette_{0,1,2}_{questionnaire}` | Study 1: answers to each questionnaire for the first, second and third vignette shown |
| `vignette_results` | Study 1: the same answers again, as a list in the order shown |
| `condition`, `comprehension_check`, `comprehension_attempts` | Study 2: the definition read (`worry` or `anhedonia`), and the check that the participant understood it |
| `questionnaire_{questionnaire}` | Study 2: answers to each questionnaire |
| `questionnaire_results` | Study 2: the same answers again, grouped together |

Questionnaire answers have two parts. `items` maps item number to response, both counted from 0: for example, `"0": 2` means the third response option was chosen for item 1. Scoring adds 1 to each response. `attentionCheck` gives the position of the attention-check question among the items, and the response to it.

Some records are incomplete, for example from participants who stopped early. The analysis excludes them and reports how many at each step.

## Names used in the data

| In the data and results | In the paper |
|---|---|
| `high_worry` | Clinical worry vignette |
| `low_worry` | Somatic anxiety vignette |
| `problem_solving` | Problem solving vignette |
| `rrs` | Rumination subscale of the Rumination-Reflection Questionnaire (RRQ) |
