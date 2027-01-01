# Evidence Family Leakage Lab

Independent AI-assisted synthetic technical demonstration. A classifier that recognises repeated evidence families may perform beautifully in a random row split and fail when deployed to a new case. This is model evaluation training, not a real investigation, case classification service or evidence of wrongdoing.

## Design
Fictional evidence documents share a synthetic case-family label (routine vs requires escalation). Each family contains ten documents, shared layout/case tokens and three noisy content cues (each independently agrees with label with 69% probability). Family labels are balanced and randomly assigned; layout tokens are unrelated to the label across families but identify a repeated family. A binary count vectorizer and logistic regression are fitted **only on training text**. The four challengers are a factorial split/view comparison:
- stratified random row split vs stratified family-disjoint split (70/30);
- raw metadata + content vs content-only (explicit layout tokens removed).

The same seed/split is used within a split design and vocabulary stress is applied only to the test text. The new-terminology stress replaces semantic surface forms with synonyms unseen during training (same fictional meaning); mixed vocabulary does so for even-numbered families. A model cannot rely on key or label fields, but raw text includes repeated family markers intentionally. All examples use synthetic labels and fixed threshold .5; no tuning on test data.

## Components and launch
`leakage.py`: generation, split, vectorizer, logistic model, balanced accuracy, AP, AUC, confusion matrix and token evidence.
`app.py`: FastAPI validated scenarios, evaluation/benchmark API and cohort CSV.
`index.html`, `style.css`, `ui.js`: responsive comparison board, benchmark, model/sample inspector and export.
`benchmark.json`, `test_leakage.py`: deterministic results, test suite.

Tested Python 3.12:
```sh
python -m venv .venv
# Activate: PowerShell .venv\Scripts\Activate.ps1; Bash source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python leakage.py > benchmark.json
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000. Example read-only requests:
```
GET /api/evaluate?scenario=new_vocabulary&seed=700
GET /api/benchmark
GET /api/evidence.csv?mode=family&view=content&scenario=mixed_vocabulary&seed=700
```
CSV includes synthetic labels and cohort assignment to support independent reproduction, not an inference input. No remote model, API key, external assets, client data or real person decisions.

## Measured repeated benchmark
20 paired seeds 700–719 × 240 families × 10 docs × 3 scenarios = 144,000 scenario-document rows (same generated documents repeated across scenarios). Each of four challengers refit per scenario, 240 fits in total. Means of balanced accuracy (%):

| Scenario | Row/raw | Row/content | Family/raw | Family/content |
|---|---:|---:|---:|---:|
| Stable | 98.76 | 73.65 | 73.95 | 74.01 |
| New vocabulary | 100.00 | 49.92 | 49.73 | 50.03 |
| Mixed vocabulary | 99.35 | 61.55 | 60.79 | 61.10 |

All row-split test documents belonged to a family present in its training cohort over these seeds; mean 232.8 overlapping families. Family split had zero overlap. Stable raw AP .9994 row vs .8093 family; new vocabulary raw AP 1.0000 row vs .4971 family. Removing explicit metadata reduced row-split optimism but does not itself solve vocabulary or establish independence. The apparently perfect raw score on new vocabulary is not evidence of robustness: in this setup the family marker remains and contradictory/noisy content signals vanish, so memorization dominates. The novel-family models fall to near chance. These are measured fixture properties, not claims of expected client performance.

## Operational limitations
Use legitimate independent case/family provenance for grouping; synthetic family IDs are known, unlike ambiguous real document relationships. Groups can overlap across clients, vendors and time; consider temporal, entity and document-version splits and frozen independent evaluation of plausible shifts. Removing identifiers does not guarantee de-identification or prevent proxies. Count-vectorized logistic regression cannot infer unseen synonyms; multilingual and domain-aware challengers require separate validation. No production routing, LLM, real data, calibration or legal/audit conclusion. Token contributions are associational, not causal or complete explanations (top five shown). No root license or commercial reuse grant. Automated unit/API/static/JS checks are provided; interactive browser rendering not verified.
