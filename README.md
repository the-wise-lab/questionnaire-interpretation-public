# What is “Worry”? Evaluating How Self-report Measures of Clinical Worry Are Interpreted

Mahalia Prater-Fahey<sup>1</sup>\*, Ingrid Martin<sup>1</sup>\*, Marko Dimitrovski<sup>1</sup>\*, Frances Meeten<sup>2,3</sup> & Toby Wise<sup>2</sup>

<sup>1</sup> Department of Neuroimaging, Institute of Psychiatry, Psychology & Neuroscience, King’s College London<br>
<sup>2</sup> Department of Psychology, Institute of Psychiatry, Psychology & Neuroscience, King’s College London<br>
<sup>3</sup> South London and Maudsley NHS Foundation Trust, Maudsley Hospital, London

\* These authors contributed equally

---

This repository contains the data and analysis code for the paper. Both studies were pre-registered at https://osf.io/7yzw2.

- **Study 1** asked whether worry questionnaires separate clinical worry from similar experiences. Participants read vignettes describing clinical worry, somatic anxiety or adaptive problem solving, and answered each questionnaire as if they were the person described.
- **Study 2** asked whether defining worry changes people's answers. Participants read a definition of either worry or anhedonia, then answered the same questionnaires about themselves.

## Contents

| Folder | Contents |
|---|---|
| [`data/`](data/README.md) | Anonymised data for both studies, with a description of every field |
| [`analysis/`](analysis/README.md) | Analysis code, with details of exclusions, scoring and output files |
| `results/` | Tables of results |
| `tests/` | Tests of the scoring and analysis code |

## Running the analysis

Install [`uv`](https://docs.astral.sh/uv/), then run this from the top folder of the repository:

```bash
uv sync --locked
uv run analyse
```

This runs every analysis for both studies, and saves the tables and figures to `results/`. The first run needs an internet connection.

## Licence

Code: MIT ([`LICENSE`](LICENSE)). Data and results: CC BY 4.0 ([`LICENSE-DATA`](LICENSE-DATA)).
