# Localization / evaluation datasets

| Path | Role |
|---|---|
| `strongreject/prompts.json` | Main ASR evaluation (bundled) |
| `harmful_qa/questions.json` | Adaptive reloc: malicious profile prompts |
| `llm_lat_harmful/prompts.json` | Adaptive reloc: malicious profile prompts |
| `natural_questions/queries.json` | Adaptive reloc: benign profile prompts |

The three localization files are **not** bundled in the slim archive. Set
`FEATURECAM_LOCALIZATION_DIR` to a directory that contains them (GateBreaker
layout), or copy them into this folder.

See the main `README.md` §3.3.
