# Well Log Correlation with a Two-Scale Transformer

I built a compact deep learning model to align geological layers between two wells. For each sampled depth in well B, the model selects a matching depth in well A or predicts that no match exists. I focused on combining the structure of the measurements with a small attention model, rather than treating the task as ordinary row-by-row regression.

I developed this project using the [Well Correlation dataset](https://www.kaggle.com/competitions/math482-well-correlation-2026).

## Approach

- **Data exploration:** I examined missing LAS readings, shared log curves, sampling intervals, depth shifts, logging companies and drilling mud types. I preserved valid negative gamma-ray measurements and treated the LAS NULL marker separately from the no-match target.
- **Physical features:** I used neighbourhoods and slopes measured in metres, log-scaled resistivity, observation masks and borehole diameter corrected for drill-bit size.
- **Mud-aware inputs:** I used raw and mud-centred log10(RESS/RES), shared resistivity level and ordered A/B mud types to represent changes between oil- and water-based mud.
- **Compact architecture:** My final model has 80,062 trainable parameters. It combines attention over 1 m and 2 m regions, scores candidate depths and makes a separate overlap/no-match decision.
- **Training augmentation:** I shifted measurement levels using ranges estimated from training data. A shared log-resistivity offset preserves log10(RESS/RES).

## Validation and what I learned

I split the 300 labelled well pairs into 240 training and 60 validation pairs. I also evaluated a GR/RES/RESS-only view because many test pairs share only those three curves. Preprocessing statistics were fitted on training pairs.

The recorded architecture comparison reduced validation error from 2.11787 m with a single scale to 2.02756 m with two scales at the same seed and dropout. The notebook contains further feature and augmentation comparisons, error breakdowns and paired seed results. These are historical experimental records: the default run trains the selected model, while `RERUN_CONTROLLED = True` reruns the controlled comparisons. The recorded comparison tables are not newly executed experiments on every Run All.

Repeated model selection used the same 60 validation pairs. Multiple seeds measure training variability on that split; they do not replace evaluation on independent held-out wells. Measurement-shift augmentation had a small average effect, so I describe it as a tested design choice rather than a universal improvement. I kept ranks and leaderboard scores out of the project headline to focus on the method.

## Repository guide

| File | Purpose |
| --- | --- |
| `well_log_correlation.ipynb` | Main notebook with cleared outputs for a clean read and a fresh run |
| `well_log_correlation_executed.ipynb` | Submitted notebook code with its saved training outputs and figures |
| `src/` | Exact Python modules extracted from the notebook's embedded implementation |
| `well_log_model.pt` | Final packaged seed-482 checkpoint, selected at epoch 39 |
| `requirements.txt` | Versions recorded in the submitted environment |
| `submission_provenance.json` | SHA-256 fingerprints retained from the source artifacts, with anonymized file labels |

The notebook embeds the source modules and stages them in a temporary directory, so it does not need to import the separate `src/` copies. I include those copies to make the model easier to inspect.

## Running the notebook

1. Obtain the original competition ZIP from Kaggle under its access and data terms. I do not redistribute the competition data or assignment PDF here.
2. Use Python 3.12 and a compatible PyTorch environment. `requirements.txt` records the original CUDA 12.6 environment; choose the appropriate PyTorch build for your hardware if necessary.
3. Open the main notebook from the repository root. Set `DATA_PATH` to the original competition ZIP and leave the packaged weights beside the notebook.
4. To reproduce the packaged prediction file, set `MODE = 'inference'`. Set `DEVICE = 'cpu'` if you do not have CUDA. This loads the saved checkpoint and checks the generated CSV against its recorded fingerprint.
5. To retrain, use `MODE = 'train'` and `DEVICE = 'cuda'`. The configured run uses 40 epochs. Enable `RERUN_CONTROLLED` only when you also want to retrain the comparison models.

The final CSV export reads `sample_submission.csv` from the original ZIP, so use the ZIP for the complete end-to-end notebook even though some earlier data-loading helpers also accept extracted folders. A fresh training run can produce different numerical results across hardware and software versions; inference with the packaged checkpoint is the path intended for submission reproduction.

## Development and verification

I used OpenAI Codex to assist with exploratory analysis, implementation, experiment reporting and editing. I directed the modelling choices, approved the comparisons and selected the final candidate. The portfolio packaging preserves all notebook code cells; it adds documentation and readable module copies. Syntax and artifact fingerprints were checked during packaging. Full training and inference were not rerun as part of the GitHub preparation.
