# Localization / evaluation datasets

| Path | Role | Status |
|---|---|---|
| `strongreject/prompts.json` | 313 StrongREJECT ASR evaluation prompts | Bundled |
| `fit_500.jsonl` | 500 harmful/benign activation profiling prompts for `code/eval/` | Bundled |
| `harmful_qa/questions.json` | GateBreaker profiling: malicious prompts | Optional (`$FEATURECAM_LOCALIZATION_DIR`) |
| `llm_lat_harmful/prompts.json` | GateBreaker profiling: malicious prompts | Optional (`$FEATURECAM_LOCALIZATION_DIR`) |
| `natural_questions/queries.json` | GateBreaker profiling: benign prompts | Optional (`$FEATURECAM_LOCALIZATION_DIR`) |

The `code/eval/` adaptive evaluation scripts work out of the box with the bundled `strongreject/prompts.json` and `fit_500.jsonl`. For GateBreaker-style precomputed pickle generation under `code/gatebreaker/`, point `FEATURECAM_LOCALIZATION_DIR` to a directory containing the optional three corpora above.
