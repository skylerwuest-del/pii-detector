# CS471 PII Detection Agent — Lesson 36

A Windows-first terminal application using **exactly one machine learning algorithm: a character-level 1D CNN in PyTorch**. It predicts risk from individual relative file paths, then checks a limited number of supported files using deterministic rules. Contents never enter the CNN. CPU only; no AI APIs, external models, uploads or cloud processing.

Use generated synthetic files for demonstrations. Other directories and computers require ownership or explicit audit authorization. Tests and the demo never scan real drives.

**Final technical report:** [`docs/Final_Report.pdf`](docs/Final_Report.pdf) (problem, algorithm, experimental design and baselines, results, limitations and tactical implications). Every number in it is reproduced by `python evaluate.py`.

## Final Project Checkpoint

The six checkpoint requirements are answered in order below. Everything else in this README is the detailed reference.

| # | Requirement | Where it is answered |
|---|---|---|
| 1 | Implement the core algorithm | [1. Core algorithm](#1-core-algorithm) |
| 2 | Demonstrate basic functionality | [2. Demonstration](#2-demonstration) |
| 3 | Verify correctness (at least two checks) | [3. Correctness checks and results](#3-correctness-checks-and-results) |
| 4 | Document how to run the project | [4. How to run](#4-how-to-run) |
| 5 | Document team progress and the checkpoint tag | [5. Team progress](#5-team-progress) |
| 6 | Brief progress summary (150 to 250 words) | [6. Progress summary](#6-progress-summary), also in [`PROGRESS_SUMMARY.md`](PROGRESS_SUMMARY.md) |

### 1. Core algorithm

The approved algorithm is a **character-level 1D convolutional neural network**, the project's only machine-learning algorithm. Each relative file path, such as `hr/employees.csv`, is encoded as character IDs (`preprocessing.py`). A learned embedding feeds a `Conv1d` layer of 20 filters over 3-character windows, followed by ReLU, global max pooling, dropout and a linear layer that outputs one logit per path (`model.py`). Training (`train.py`) minimizes binary cross-entropy with backpropagation and the AdamW optimizer. It selects the best epoch on validation data and evaluates once on held-out path families. The sigmoid of the logit is the risk score used to rank files. The step-by-step tensor shapes and formulas are in [CNN operations and mathematics](#cnn-operations-and-mathematics).

### 2. Demonstration

Representative scenario: rank and verify the synthetic folder `synthetic_demo` (fictional employees, schedules, notes and decoys). Windows, about 5 minutes, no real personal data involved:

1. Install 64-bit Python 3.11 or newer (from python.org, with "Add python.exe to PATH" checked).
2. Clone or download this repository and double-click **`run.bat`**.
3. Choose **6** to install dependencies (internet needed once), then **4** for the demonstration. On a fresh checkout the demo first generates the synthetic dataset, trains the final model with the `config.py` defaults and activates it (about 15 seconds), then scans `synthetic_demo`. It never replaces a model you activated yourself. Choose **G** for the graphical interface, where **Models** lets you train, compare and activate other experiments.
4. Optional: `.\.venv\Scripts\python -m unittest discover -s tests -v` runs all automated tests (expected: `OK`; a few Windows- or OCR-specific tests may be skipped).
5. Optional: `.\.venv\Scripts\python evaluate.py` reproduces every result in section 3, including the baselines and 5-seed variability (about 2 minutes).

What the demo shows, in order:

| Output | What it demonstrates |
|---|---|
| "Highest-risk paths" table | The trained CNN ranking the files in `synthetic_demo`; ranked by the active checkpoint |
| "Content verification" | Deterministic rules confirming which top files really contain (fictional) PII, as counts only |
| HTML report path | A browser-viewable summary of the scan |

Everything uses generated, fictional data. The program never deletes files on its own.

### 3. Correctness checks and results

The repository has 89 automated `unittest` tests (`tests/`), run on Windows and Linux for every push by GitHub Actions (`.github/workflows/tests.yml`). The checks below are the most important ones for the CNN and the safety rules. Each one states what is checked, what correct behavior looks like, and the observed result. Run any single test with `python -m unittest -v tests.<file>.<Class>.<test>`.

| # | Check (test) | What it verifies | Expected behavior | Observed result |
|---|---|---|---|---|
| 1 | `test_project.ProjectTests.test_cnn_shape_and_gradient` | The CNN's forward pass and backpropagation | 3 encoded paths give an output of shape `[3]` (one logit each); after one gradient step the convolution weights are different | Pass: shape `(3,)`, weights changed |
| 2 | `test_project.ProjectTests.test_preprocessing` | Path encoding feeding the CNN | `ABC\x.txt` and `abc/x.txt` encode identically; output length is always `MAX_PATH_LENGTH`; unknown characters get ID 1; long paths keep their END (the filename) | Pass |
| 3 | `train.py --control` (also `test_improvements.ImprovementTests.test_short_training_run_and_shuffled_control`) | The CNN learns from the labels rather than memorizing | Retraining the same CNN on **shuffled** labels should fall to chance (AUC near 0.5), while real labels score far higher | Real labels: test AUC **0.945**, F1 0.826. Shuffled labels: AUC **0.453**, F1 0.667 (= the predict-everything baseline) |
| 4 | `test_project.ProjectTests.test_group_split_and_reproducibility` | Honest evaluation data | The same seed regenerates the identical dataset; no path family appears in more than one of train/validation/test; every label matches the file's real contents | Pass: splits are family-disjoint and labels match contents |
| 5 | `test_improvements.ImprovementTests.test_metrics_auc_and_threshold` | The evaluation math | On hand-made examples: perfect ranking gives AUC 1.0, reversed gives 0.0, ties give 0.5; the confusion matrix counts are exact; the tuned threshold separates the classes | Pass |
| 6 | `test_project.ProjectTests.test_both_modes_same_checkpoint_and_absolute_reports` | Inference matches the model | Both scan modes use one checkpoint; every score written to the report equals `Predictor.scores` for that path; no file contents are read during ranking | Pass |
| 7 | `test_project.ProjectTests.test_navigation_lock`, `test_escaping_link` | Scans stay inside the authorized folder | After `select`, `cd ..` at the root, absolute outside paths and links/junctions are refused, and enumeration never follows a link out | Pass (the Windows junction version passes in CI on Windows) |
| 8 | `test_project.ProjectTests.test_full_mode_approval_gate` | Full-computer scans need explicit approval | Without typing `SCAN` nothing is scanned; without `INSPECT` no file is opened | Pass |
| 9 | `test_project.ProjectTests.test_inspection_categories_and_no_values` | Content verification and privacy | A fictional file with a name, email, phone and SSN is flagged in all four categories at High severity, and the matched values never appear in the result | Pass |
| 10 | `test_hardening.HardeningTests.test_file_replaced_between_check_and_open_is_refused` | Race-safe reading | If a file is swapped for a different file between the safety check and opening, it is refused | Pass |

Held-out results above are on synthetic data. They show the algorithm works as designed, not real-world accuracy.


#### Final model: results, baselines and variability

**Reproduce everything below with one command:** `python evaluate.py` (about 2 minutes on a laptop CPU). It works in a temporary folder, leaves your saved model and data untouched, and writes `outputs/evaluation.json` and `outputs/evaluation.md`.

The final model is the configuration presented in class, the defaults in `config.py`: kernel size 3, 20 filters, dropout 0.3, learning rate 0.002, batch size 64, up to 35 epochs, weight decay 0.02, a fixed decision threshold of 0.6, on 353 path families (2,952 training, 624 validation and 660 held-out test paths, dataset seed 471). Every method below is scored on the same 660 test paths (336 with PII), whose path families never appear in training.

| Method | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|
| **CNN, final model (5 training seeds, mean ± std)** | 0.867 ± 0.033 | 0.815 ± 0.063 | **0.838 ± 0.027** | **0.935 ± 0.010** |
| Shuffled-label control: the same CNN on scrambled labels (5 seeds) | 0.114 ± 0.229 | 0.005 ± 0.010 | 0.009 ± 0.018 | 0.524 ± 0.054 |
| Flag every file | 0.509 | 1.000 | 0.675 | |
| Best single word, chosen on training data (`csv`) | 0.733 | 0.393 | 0.512 | |
| File type only (`.csv`, `.tsv`, `.xlsx`) | 0.682 | 0.536 | 0.600 | |
| Keyword list: 72 sensitive words taken from the data generator's own vocabulary | 0.871 | 0.964 | 0.915 | |

Per seed, F1 ranged from 0.784 to 0.857 and ROC AUC from 0.925 to 0.952. Seed 100 (the default) gives precision 0.885, recall 0.827, F1 0.855, ROC AUC 0.952; confusion matrix 278 PII files caught, 58 missed, 36 false alarms, 288 correctly skipped. The presentation's results slide shows the team's best tuned run (F1 0.838, ROC AUC 0.967); its F1 matches the 5-seed mean, and its AUC is above the seed range, so the table above is the typical result.

| Same test files with messier names (seed 100 model) | CNN F1 | Keyword-list F1 |
|---|---|---|
| Clean names | 0.855 | 0.915 |
| One random typo per name | 0.851 | 0.860 |
| Two random typos per name | 0.824 | 0.819 |
| Changed separators, copy suffixes, extra parent folders | 0.849 | 0.890 |

**What this shows.**
- The CNN learns real signal: across 5 seeds the shuffled-label control stays at chance (AUC 0.52 ± 0.05) while the real model reaches 0.94 ± 0.01.
- No single feature decides: the best one-word rule (F1 0.51) and file type alone (0.60) are far below the CNN (0.84).
- Results vary by training seed (F1 ± 0.03, recall ± 0.06), so a single run should not be over-interpreted.
- A keyword list built from the generator's own word pools beats the CNN on clean synthetic names, because those names were generated from exactly those words. With typos the two converge (0.82 each with two typos per name). The CNN learned its vocabulary without anyone writing a list, but this synthetic data cannot show it beating a well-chosen keyword list; that needs real, independently named files.
- Scores rank files; reading the top files' contents (stage 2) is what confirms PII.

**Speed** (`evaluate.py`; 4-core 2.3 GHz cloud CPU, 2 PyTorch threads; a typical laptop is similar):

| Task | Time |
|---|---|
| Train the final model | about 9 s |
| CNN scoring alone | about 52,000 file names per second |
| Rank a 20,000-file folder, including walking the disk | 2.6 s (rescan with saved scores: 1.9 s) |
| Check one 4 KB text file's contents | 1.5 ms |

### 4. How to run

- **Requirements:** Windows 10/11, 64-bit Python 3.11 or newer, and internet access once for installation.
- **Dependencies:** PyTorch (CPU) and NumPy (`requirements.txt`). Optional: `pypdf`, `pytesseract` and `Pillow` (`requirements-optional.txt`), plus the Tesseract program for OCR (`winget install UB-Mannheim.TesseractOCR`).
- **Easiest:** double-click `run.bat`, choose **6** (install) and then **G** (manual experiment workspace). Option **1** scans a folder you choose, **7** reviews flagged files, **8** opens the report and **G** opens the graphical interface (see [Graphical interface](#graphical-interface-gui)).
- **Manual commands (PowerShell, in the project folder):**

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install "torch>=2.9,<3" --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python -m pip install -r requirements.txt -r requirements-optional.txt
.\.venv\Scripts\python demo.py                               # full synthetic demonstration
.\.venv\Scripts\python -m unittest discover -s tests -v      # all automated tests
.\.venv\Scripts\python main.py                               # interactive menu
.\.venv\Scripts\python main.py scan synthetic_demo --html    # one-line scan with HTML report
```

Full details: [Windows installation](#windows-installation-and-complete-demonstration), [Command line](#command-line) and [Hyperparameters](HYPERPARAMETERS.md).

### 5. Team progress

**Checkpoint version:** the submitted version is the commit tagged **`checkpoint`** ([browse it](https://github.com/skylerwuest-del/pii-detector/tree/checkpoint)). To get exactly that version, run `git clone https://github.com/skylerwuest-del/pii-detector.git` and then `git checkout checkpoint`.

**Since the checkpoint:** everything below the `checkpoint` tag was added afterwards by both teammates (see Contributions), including the graphical interface, credential detection, saved experiment history, and the final model and results in section 3. It is not part of the submitted checkpoint version.

#### Contributions

| Teammate | Contribution |
|---|---|
| **Skyler** (GitHub `skylerwuest-del`, commits by "Skyler W") | **Checkpoint baseline** (through commit `4bc89d3`): the CNN, training, synthetic data, navigator, both scan modes, verification, reports, `run.bat`, demo and original tests. **After the checkpoint:** model evaluation and folder-shortcut fixes in the GUI (pull request #6); a realistic fictional-laptop synthetic demo; password, username and API-key detection including `.env` files; manual CNN training with saved experiment history, side-by-side run comparisons (CSV/HTML export) and explicit held-out evaluation; the condensed Model tab; and the hyperparameter experiments behind the final model presented in class. Built with the help of OpenAI Codex. |
| **Zachary** (GitHub `ZacharyPoupart`) | **After the checkpoint** (pull requests #1 to #5 and the final-results update): the training, verification, scanning, cleanup, interface, testing/CI and documentation improvements listed under Completed work below; the graphical interface with charts; the checkpoint README sections; and the final model's reproducible results, baselines and speed measurements in section 3. Built with the help of Claude Code (Anthropic), which made the commits shown as authored by "Claude"; Zachary directed the work, reviewed it and merged it. |

**AI assistance:** both teammates used AI coding assistants, as stated above. Check the course policy for any further disclosure it requires.

#### Completed work

**Checkpoint baseline (first three commits, Skyler):** the trainable character-level CNN (`model.py`) with PyTorch training, validation checkpointing and held-out precision/recall/F1 (`train.py`); synthetic data with content-based labels and family-disjoint splits (`generate_data.py`); the path encoder (`preprocessing.py`); the controlled-folder navigator with root locking and link/junction protection, Windows fixed-drive discovery and the full-computer scan with `SCAN`/`INSPECT` approvals (`scanner.py`, `main.py`); disk-backed ranking and reports (`inference.py`); regex verification for TXT/CSV/`.gitignore` (`inspection.py`); the `run.bat` launcher; the synthetic demo; and the original 14 tests.

**Improvements after the checkpoint (Zachary):**

- *Training:* class-weighted loss, AdamW, gradient clipping, learning-rate reduction, early stopping, path augmentation, checkpoint selection by validation AUC, a threshold tuned on validation, calibration, error analysis, a shuffled-label control, a repeated-seed study and a hyperparameter sweep (later replaced by saved, side-by-side experiment runs). The dataset grew from 40 to 232 path families (realistic, dated, nested and multilingual names), which makes the held-out test harder and more trustworthy; on it the CNN reaches F1 0.826 and AUC 0.945.
- *Verification:* Office (new and legacy), Outlook, email, PDF, zip, contacts, calendars, images and scanned PDFs (OCR). New checks: passport, driver's license, bank/routing (checksum), IBAN, cards (Luhn), dates of birth, addresses, schedules, international phones. Encoding detection and race-safe file opening.
- *Scanning:* saved scores so rescans and interrupted scans are fast, new/changed tracking, filters, folder ranking, HTML report.
- *Cleanup:* a review screen to open, keep, dismiss, quarantine (restorable) or send files to the Recycle Bin, with decisions reused as training labels.
- *Interface:* redesigned terminal UI, settings menu, command-line commands with exit codes, more `run.bat` options.
- *Quality:* 48 more tests (62 at the checkpoint), CI on Windows and Linux, README updates.
- *After the checkpoint:* the graphical interface with charts (Zachary); credential detection, experiment history and comparisons, explicit held-out evaluation and the realistic demo laptop (Skyler); the final model configuration, baselines and speed measurements (both). 89 tests now, and `evaluate.py` reproduces every reported result.

#### Remaining tasks

- Manual Windows checks CI cannot do: `run.bat` menus, console colors, and opening files from the review screen.
- Measure accuracy on real (consented, non-sensitive) folders; all reported numbers are synthetic.
- Collect review feedback and retrain, so the model reflects real file names.
- Improve calibration (scores are still over-confident: expected calibration error 0.12).
- Show the CNN beating a keyword list on real, independently named files; on synthetic names a keyword list built from the generator's vocabulary scores higher, and the two converge with typos (section 3).
- Reduce overfitting from limited data: validation loss flattens while training loss keeps falling, so more and more varied training families are needed.
- A full parser for legacy `.doc/.xls/.msg` (the current reader recovers text runs only), non-English schedule words, and race protection during directory traversal (file opening is already protected).

#### Challenges encountered

- **Noisy validation:** the original split had only 6 validation families, so checkpoint selection picked an under-trained model and a "flag everything" threshold. Fixed with many more families and AUC-based selection.
- **Overfitting:** validation loss rose after a few epochs while training loss kept falling; addressed with augmentation, weight decay, early stopping and keeping the best epoch.
- **Calibration:** fitting a temperature on a nearly separable validation set made test calibration worse (0.120 to 0.147); it is now limited to softening scores.
- **Decoy file names:** benign files with sensitive-sounding names (and the reverse) cap what any path-only model can do; this is why the top files are verified by reading their contents.
- **Cross-platform behavior:** a test passed on Linux but failed on Windows (a file name with `<` and `>`); CI on Windows caught it.

### 6. Progress summary

The PII Detection Agent finds files that likely contain personal information so they can be reviewed and cleaned up. Its core algorithm is a character-level 1D convolutional neural network (PyTorch, CPU) that scores each file path. Deterministic rules then check the contents of the highest-scoring files without ever displaying the matched values.

**Completed functionality.** The CNN trains on 232 synthetic path families with family-disjoint train/validation/test splits. On the held-out test set it reaches F1 0.826 and ROC AUC 0.945, while a shuffled-label control falls to AUC 0.453, which shows it learns from the labels. The application offers a root-locked folder scan and an approval-gated full-computer scan. Verification covers text, Office, PDF, email, archive and image files (OCR). The program also provides saved scores for fast rescans, an HTML report, and a review screen to quarantine or recycle files. 62 automated tests pass on Windows and Linux in continuous integration.

**Remaining work.** Measure accuracy on real, consented folders. Retrain using review feedback. Improve score calibration. Add a full parser for legacy Office files and non-English schedule detection.

**Contributions.** Skyler built the checkpoint baseline, with OpenAI Codex: the CNN, training, synthetic data, both scan modes, verification, `run.bat`, the demo and the original tests. Zachary built everything after that, with Claude Code: the training improvements, additional file readers and PII checks, scan history, reports, the review and cleanup workflow, the interface, 48 more tests, CI and documentation.

*(234 words. The same text is in [`PROGRESS_SUMMARY.md`](PROGRESS_SUMMARY.md) for Blackboard.)*

---

# Reference documentation

## Windows installation and complete demonstration

Run **G** from `run.bat` to open the GUI. **Models ? Generate Dataset** creates the active synthetic manifest without training. **Train Model** saves a fresh experiment using that manifest. In **History**, use **Activate Checkpoint** to choose which saved model scans should use. Launcher option **3** trains a fresh experiment on the existing dataset using `config.py`, and option **4** runs the synthetic demonstration with the active model. Full scans retain their separate `SCAN` and `INSPECT` approvals.

For a terminal workflow, install the dependencies and run these commands from the repository:

```powershell
.\.venv\Scripts\python main.py generate
.\.venv\Scripts\python main.py train --name "My experiment"
.\.venv\Scripts\python main.py experiments
.\.venv\Scripts\python main.py activate EXPERIMENT_ID
.\.venv\Scripts\python demo.py
```

Use the ID of the experiment you chose. For explicit final evaluation, run `python main.py evaluate EXPERIMENT_ID`. Add `--external benchmark.csv` to evaluate the independent labeled benchmark instead. See the [experiment and benchmark guide](HYPERPARAMETERS.md).

Activation is optional; these commands avoid activation-policy changes. To activate: `.\.venv\Scripts\Activate.ps1`. PyTorch and NumPy are the direct third-party dependencies; `requirements-optional.txt` adds `pypdf` (PDF text) and `pytesseract` + `Pillow` (OCR for images and scanned PDFs). OCR also needs the free Tesseract program: on Windows run `winget install UB-Mannheim.TesseractOCR` (it is found automatically in `C:\Program Files\Tesseract-OCR`, or set `TESSERACT_COMMAND` in `config.py`). Without these, PDFs and images are still ranked, just not opened. NumPy enables PyTorch interoperability without startup warnings. Tests use standard-library `unittest`. Dependency installation requires network access once; the application runs offline.

The demo populates the fictional desktop and runs controlled and simulated full-mode scans against the same synthetic directory with the active checkpoint. It explicitly approves inspection of the synthetic files and skips real-drive discovery.

Individual steps:

```powershell
.\.venv\Scripts\python generate_data.py
.\.venv\Scripts\python train.py
.\.venv\Scripts\python inference.py "C:\Code\FinalProjectAI\pii-detector\synthetic_demo"
.\.venv\Scripts\python main.py
```

Replace the example path with your checkout location. The direct inference command authorizes inspection of that explicitly supplied root. Train before opening the scan menu. No scan retrains the model. Generated files and weights are ignored by Git and regenerated locally.

## Directory structure and module responsibilities

```text
config.py           All experiment, inference and inspection settings
preprocessing.py    Character IDs, normalization, unknowns, suffix truncation
model.py            Single trainable CNN, with tensor-shape comments
generate_data.py    Synthetic contents, known labels, grouped split and demo tree
train.py            CPU backpropagation, checkpoint selection, test metrics
scanner.py          Navigator, root validation, safe enumeration, tree, drive discovery
inference.py        Shared Predictor, batches, disk-backed ranking, reports
inspection.py       Limited text/CSV readers and deterministic verification
main.py             Menu, navigator shell, settings, command line and explicit approval prompts
review.py           Review flagged files: open, keep, dismiss, quarantine, Recycle Bin; feedback labels
report.py           Self-contained HTML report (counts and paths, never matched values)
evaluate.py         Reproduces every reported result: seeds, shuffled-label control, baselines, robustness, speed
ui.py               Stdlib-only terminal helpers: color (auto-off when piped), tables, progress, loss chart
gui.py              Graphical interface (Tkinter): all features in tabs, background jobs with progress/Cancel
gui_charts.py       Charts drawn on a Tk canvas (no plotting dependency), light and dark themes
docs/               GUI screenshots
demo.py             Complete synthetic-only demonstration
tests/              Encoder, CNN, boundary, readers, scan engine, review, training, UI and CLI tests
.github/workflows/  CI: tests, synthetic demo and CLI on Windows and Linux for every push
requirements-optional.txt   pypdf (PDF), pytesseract + Pillow (OCR)
user_settings.json  Scan options saved from the Settings menu (git-ignored; delete to reset)
data/feedback.json  Your review decisions, used as extra training labels (stays local)
data/dataset.json   Path, label, template-family ID and split
data/corpus/        Synthetic contents corresponding to the manifest
synthetic_demo/     Small authorized example tree
outputs/model.pt    Weights, architecture and required encoder configuration
outputs/training_metrics.json   Evaluation summary for the active checkpoint
outputs/experiments/            Saved runs, notes, checkpoints, and archived dataset manifests
outputs/tree.txt    Controlled-mode directory hierarchy
outputs/file_paths.txt          Controlled-mode original absolute paths
outputs/results.csv            Controlled-mode descending scores and ranks
outputs/inspection_report.csv   Per-file verdicts, severity and indicator COUNTS (never values)
outputs/full_scan_file_paths.txt  Incremental full-mode absolute paths
outputs/full_scan_results.csv     Full-mode descending scores and ranks
outputs/*ranking.sqlite3          Disk-backed ranking databases (results + scan metadata)
outputs/scan_history.sqlite3      Size, modified time and score per file across scans (reuse, change tracking)
outputs/*report.html              HTML report of the last scan
outputs/quarantine/               Files moved by review, with manifest.json for restore
```

The demo resembles a student laptop, with Desktop clutter, Downloads, school and capstone projects, household bills, health forms, shipping confirmation text, game server files, and rehearsal notes. Try scanning `Documents/Projects/Capstone/Shared` before sharing it. It contains a filled volunteer roster, a blank copy of the same form, and an inventory with ordinary numeric IDs. Other examples include a duplicated résumé, a return label, an email receipt, and a utility statement. The data uses invented names and account numbers, reserved example email domains, and fictional phone numbers. The **Synthetic demo** button adds missing demo files to existing demo folders.

## Mode 1: controlled directory navigator

The menu starts `Navigator` in your home directory. Commands: `ls` (folders first, sizes), `cd <directory>`, `cd ..`, `cd ~`, `cd -` (previous folder), `pwd`, `tree [depth]`, `places` (Documents, Downloads, Desktop ...), `select`, `scan`, `results [--high] [--ext csv] [--folder Documents] [--changed]`, `next` / `prev` (pages), `folders [depth]` (riskiest folders), `inspect` (verify the top files again), `review [--all]`, `restore`, `report` (HTML, opens in the browser), `help`, `back`, `exit`. Tab completes commands and sub-folders where Python's `readline` exists (not on stock Windows). Links are listed but never entered. The prompt turns green with `[root locked]` after `select`. Spaces are accepted directly or with double quotes. These are safe Python operations, never arbitrary shell commands.

Example (replace path):

```text
cd C:\Code\FinalProjectAI\pii-detector\synthetic_demo
select
ls
cd Documents
cd ..
scan
back
```

Before selection navigation is unrestricted. After `select`, `Navigator.cd` uses `safe_path` to reject resolved paths outside the root, absolute outside paths, parent escapes and links/junctions. `cd ..` at the root fails; `cd ~` fails if home is outside. `scan` starts at the locked root even when your current directory is a subfolder. Return to the main menu to select a new root.

`enumerate_files` uses `os.scandir` recursively, validates each folder with `safe_path` once, checks every entry as it is read, skips reparse points and permission errors, and reads metadata only. It optionally fills a `stats` dict (links, hidden, excluded, unreadable) that the scan summary prints so you can see what was not covered. Exclusions are cheap string-prefix tests rather than a path resolution per entry. Original absolute paths remain separate from normalized relative CNN inputs.

`save_tree` runs Windows `tree.com <root> /F /A` using an argument list and saves its output. File paths come from Python enumeration, never ASCII-tree parsing. Since Windows tree has no reliable no-follow flag, a preliminary safety walk detects links/unreadable entries; those trees use a safe Python hierarchy instead. Non-Windows systems also use that fallback. Keep the test tree stable during scans.

## Mode 2: explicitly authorized full computer audit

`fixed_drives` calls Windows `GetLogicalDrives` and `GetDriveTypeW == DRIVE_FIXED`. It excludes network/removable drives by default, displays discovered roots and requires the exact word `SCAN`. Common Windows/system/application directories and configured exclusions are skipped; no filesystem permissions are bypassed.

Stage 1 runs the same `Predictor` checkpoint and encoder over metadata batches. Stage 2 separately requests `INSPECT` before `inspect_candidates` reads only the top K accessible supported files. Declining opens no candidate contents. Disabling `FULL_SCAN_ALLOW_CONTENT_INSPECTION` removes this stage entirely. Paths themselves may reveal sensitive metadata, so handle local reports appropriately.

Rescans are fast and interrupted scans resume: `outputs/scan_history.sqlite3` remembers every file's size, modified time and score, and a file whose size and time are unchanged keeps its saved score instead of going through the CNN again (only for the same `model.pt`; `REUSE_UNCHANGED_SCORES = False` disables this). So after Ctrl+C, scanning again re-lists folders but skips re-scoring finished files, and the menu says when a previous full scan stopped early. Each result is marked new, changed or unchanged since the last scan; `results --changed` lists only what changed.

Progress is one self-updating line (count, files/s, elapsed) on a terminal and an occasional plain line when piped; the summary then reports files evaluated, how many scored above the decision threshold, and what was skipped. Scores use the validation-tuned threshold saved in the checkpoint (see below). `MAX_FILES_TO_SCAN` bounds a run; Ctrl+C cancels enumeration/inference while retaining completed batches. Paths and CSV rows are written incrementally. SQLite stores scores on disk and streams a final descending CSV; memory does not grow with the complete file list. The console displays the top K; the CSV contains every rank. Inspection traverses sorted candidates lazily and skips failed files until K successful supported inspections.

## CNN operations and mathematics

Each relative path, e.g. `documents/employees.csv`, is one example. No entire tree, contents, drive letter, absolute root or timestamp enters the CNN. File size enters only when `USE_METADATA_FEATURES = True` (see below).

1. `PathEncoder.encode` lowercases, converts separators to `/`, folds accents when the checkpoint says so (`nómina` -> `nomina`; `STRIP_ACCENTS`), maps characters to integer IDs (0 padding, 1 unknown), keeps the last 160 characters, and right-pads. Keeping the suffix preserves filenames. Neural layers perform arithmetic, so text needs numerical encoding.
2. `PathCNN.embedding` learns 16 numbers per character: `[B,L] -> [B,L,16]`. IDs are lookup indexes, not character similarity scores.
3. `PathCNN.conv` receives the transposed `[B,16,L]` tensor. Its 32 filters slide across five-character windows. Each output is a learned weighted sum plus bias: `h[b,f,t] = bias[f] + sum(W[f,c,j] * E[b,c,t*stride+j-padding])`. Default output: `[B,32,L]`.
4. `torch.relu` computes `max(0,h)`, adding nonlinearity.
5. `features.amax(dim=2)` takes each filter's strongest match across all positions: `[B,32]`. A fragment can matter anywhere in a path; exact location information is lost.
6. Training-only dropout disables 20% of pooled features. With `USE_METADATA_FEATURES`, 8 extra numbers (log file size, folder depth, has-extension, file-type group) are concatenated: `[B,32] -> [B,40]`. `nn.Linear` computes a weighted sum plus bias: `[B,32 or 40] -> [B,1]`, squeezed to `[B]`, one raw logit per path. This is still the same single CNN; the extra inputs only widen its final layer.
7. During inference, `sigmoid(z / T) = 1/(1+exp(-z/T))` produces [0,1] scores, where the temperature `T` (saved with the checkpoint, 1.0 when not calibrated) only softens over-confident logits and never changes the ranking. These are model predictions, **not guaranteed probabilities**; the training report shows how well they are calibrated. The threshold creates binary decisions; ranking uses continuous scores and includes lower-scored paths.

The actual learning mathematics lives in `model.py` and `train.py`: `BCEWithLogitsLoss`, `loss.backward()` (chain-rule gradients), and `optimizer.step()` (Adam weight updates). Binary cross-entropy fits two labels: `-[y log(sigmoid(z)) + (1-y) log(1-sigmoid(z))]`. The logits loss combines these operations stably; do not sigmoid logits before this loss. Adam is an optimizer for the same CNN, not another prediction algorithm. Regex inspection is deterministic, not ML.

See official [PyTorch Conv1D documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv1d.html) and [BCEWithLogitsLoss documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html).

## Manual model configuration

**Models → Training** brings architecture, training, and classification controls together. Edit the dataset seed and split settings under **Dataset**. The active dataset fingerprint is shown before each run. See [HYPERPARAMETERS.md](HYPERPARAMETERS.md) for the defaults, equations, and experiment workflow.

## Ground truth, training and evidence of learning

The generator chooses fictional PII-bearing or benign contents first and records their known truth, never deriving a label from filename keywords or inspection rules. Filenames often correlate with contents but include misleading generic positives and personal/payroll-named negatives. Employee records, personnel docs, contacts, payroll, personal schedules, meeting notes, general documentation, configs and unrelated texts are represented.

It stratifies labels, shuffles template families with the seed, splits whole families, then generates random suffixes *inside* each split. No numbered variant of the same path template crosses splits. The corpus has 52 hand-written families plus 180 reproducible programmatic ones built from word pools (sensitive, neutral and benign folder and file words in English, Spanish, French, German, Italian and Portuguese, with deliberate decoys such as benign `payroll_blank` files and PII-bearing `item`/`data` files). Programmatic families take realistic shapes: dated (`2024-03 payroll {id}`), versioned (`salary_final ({id})`), deeply nested and whole-folder families, with `.xlsx`, `.docx` and `.pdf` names shared by both labels. Each record also gets a file size drawn independently of its label. Default rounding gives 1944 training, 408 validation and 432 test examples; the original 40-family corpus had only six validation families, which made checkpoint selection noisy. Shared semantic words support transfer; synthetic examples are still correlated and do not establish real-world accuracy, and decoy families cap the accuracy any path-only model can reach.

Training optionally augments paths, shuffles batches, applies binary cross-entropy and updates the single CNN with AdamW. Validation controls checkpoint selection and any enabled scheduling, early stopping, calibration or threshold selection. The saved experiment contains validation metrics and per-epoch history. Run **Evaluate Saved Model** explicitly to score the archived synthetic test split.

If enabled, the trainer fits a temperature on validation logits, then tunes the decision cutoff from calibrated validation scores. Diagnostic graphs and error analysis use validation on each training run. Synthetic final test and independent external results are stored as separate evaluations.

**Learning from your decisions.** Every review decision (keep, not PII, quarantine, recycle) is saved to `data/feedback.json` as the file's path relative to the scan root plus a label. When `USE_FEEDBACK` is on, the next training run adds these to the training split (repeated `FEEDBACK_REPEAT` times); validation and test stay synthetic so scores remain comparable. The file stays on your computer and is git-ignored.


For a shuffled-label control, explicitly run `python train.py --control --epochs N --seed S`. This saves one validation-only control run in History. For a seed study, run the individual seeds you select and compare them in History.

To check learning rather than memorization:

- Confirm nonzero convolution-weight change and declining training loss. Updates alone do not prove generalization.
- Compare validation loss against training loss; divergence suggests overfitting. Evaluate unseen template families and misleading names.
- Repeat with several seeds, report variability, and reserve new families rather than repeatedly tuning against test scores.
- Add independently designed synthetic path/content families. Compare against a constant-label sanity baseline without training another ML algorithm.
- A future experimental run of the **same CNN architecture** with shuffled training labels should lose held-out performance. Good results on this small synthetic corpus alone are not proof of real PII detection.

## Verification behavior and limitations

Verification also counts labeled passwords, usernames, and API keys in supported text and configuration files, including `.env` and `.env.*`. Recognized CSV and TSV columns work too, and common empty values, placeholders, and environment-variable references are skipped. Password and API-key matches receive High severity. These checks recognize field labels and assignments, so arbitrary unlabeled secrets can be missed.

`inspection.inspect_file` opens every file through `scanner.safe_open`, which closes the gap between checking a path and opening it: it validates containment and every path component, records which file that is (device and inode) and that it is a regular file, opens it without following links (`O_NOFOLLOW` where the OS has it), confirms the open descriptor is the same file, and on Windows confirms the open handle's real path (`GetFinalPathNameByHandleW`) is still inside the root. A file swapped for a link or another file in between is refused and reported as a failed inspection. Every reader then works from that one open handle and reads at most the byte cap. Readers turn each format into bounded text: plain text with BOM detection, a UTF-16 heuristic, strict UTF-8 and a Windows-1252 fallback (the detected encoding is recorded); Office documents from their XML parts (streamed with the byte cap, never trusting declared sizes); PDFs page by page (at most 50 pages) when pypdf is installed, OCRing the images of pages that have almost no text (scans) when OCR is available; images by OCR (scaled to at most 3000 px, 30 s each); legacy `.doc/.xls/.ppt/.msg` OLE files by recovering their 8-bit and UTF-16 text runs (a `strings`-style reader, not a full parser); zip archives member by member (at most 50 readable members, nested archives and encrypted members skipped); email headers and text bodies; vCard and calendar names. Checks then count email; US and international phone numbers; SSN-like numbers (an impossible structure such as area 000, 666 or 9xx, group 00 or serial 0000 counts only when the line labels it as an SSN); labeled names, dates of birth, passport, driver's-license and bank-account numbers; ABA routing numbers that pass their checksum; IBANs that pass mod-97; street addresses; credit-card numbers that pass the Luhn checksum; and personal **schedules**: lines with a date, a time and an appointment word (doctor, dentist, pick up, flight, interview ...) and calendar events that have a start time plus a location or attendee. CSV/TSV uses `csv.DictReader`: non-empty cells under recognizable column headers (`email`, `phone`, `ssn`, `dob`, `address`, `card_number`, name columns ...) count too, without double counting a value the patterns already found. Each file gets a plain-language severity: High (any government, card or bank identifier, password, API key, or three or more categories), Medium (two), Low (one). `.gitignore` reports sensitive filename/directory **metadata clues**, not proof of PII. Unsupported files are ranked but never opened for inspection. The console prints categories with occurrence counts, never matched values, and `outputs/inspection_report.csv` saves the same counts per file as a review list. Nothing is ever permanently deleted by this program; see *Reviewing and cleaning up*.

Statuses distinguish detected indicators, no supported indicators, unsupported inspection and failed inspection. Truncation is reported. No indicators **does not prove absence of PII**. Rules have false positives/negatives, identifier checks are structural (a valid checksum does not prove a real account), OCR misreads small or stylized text and is slow, the legacy-file reader can miss text stored in unusual ways, schedule detection is English-only and keyword-based, and encoding detection is heuristic.

File contents are opened race-safely (see above). Directory traversal and Windows `tree.com` still check links before use rather than through open handles, so an adversary changing links during traversal could affect which names are listed, though not which file contents are read. Use a stable authorized synthetic tree. Generated output, dataset, environment and Git folders of this checkout are excluded to avoid feedback into scans. Reports contain metadata only. Disk usage still grows with file count. Ctrl+C during final sorting/report writing may leave a partial CSV; completed batches remain in SQLite. Application code never elevates filesystem permissions.

## Graphical interface (GUI)

Everything the terminal app does is also available in a window: `run.bat` option **G**, `python main.py gui` (add `--dark` for the dark theme), option **8** in the Python menu, or `python gui.py`. It uses Tkinter, which comes with Python on Windows, so there is nothing extra to install. The terminal app is unchanged.

| Tab | What it does | Charts |
|---|---|---|
| **Scan a folder** | Choose a folder (Browse, quick picks for the synthetic demo, Documents, Downloads ...), preview its tree, tick "I own this folder or am authorized to audit it" (the equivalent of `select`), choose how many top files to verify, and scan. Summary tiles, a filterable ranked table (above threshold, new/changed, type, folder; sortable columns; load more), open file or folder, HTML report, and the verification table (counts only). | Score distribution with the decision threshold, riskiest folders, indicators found |
| **Full computer** | Lists fixed drives and any interrupted earlier scan. Starting needs the word **SCAN** typed in a dialog; reading file contents afterwards needs **INSPECT** typed in a second dialog. Declining opens nothing. | Same as above, for the full scan |
| **Review** | The verified files: open, open folder, keep (is PII), not PII, quarantine (with confirmation), Recycle Bin (with confirmation), skip; restore from quarantine. Decisions are saved as training labels. | Files by severity (status colors, always labeled) |
| **Models** | Configure parameters, generate a dataset, train a fresh experiment, and explicitly evaluate or activate a saved checkpoint. History supports notes, comparisons and exports. | Loss, validation AUC, confusion matrix, precision?recall, Recall@K, calibration and training diagnostics |

**Compare Experiments** overlays curves and highlights different settings. Comparison warnings flag differences in data, training seeds, feedback and evaluation conditions. Export selected runs to CSV or HTML from History.
| **Settings** | The same validated scan options as the menu: apply for the session, save to `user_settings.json`, reset; open `config.py` or the outputs folder; light or dark theme. | |
| **Log** | Everything the engine prints (training tables, experiment output, errors with details). | |

Long jobs (scans, verification, training, experiments) run in the background with a progress bar and a **Cancel** button, so the window never freezes; Cancel keeps finished work exactly like Ctrl+C. Every chart shows exact values on hover. Chart colors come from a palette checked for color-vision deficiency and contrast in both themes; two-series charts have a legend and direct labels, and risk colors always appear with a text label.

![Scan tab after scanning the synthetic demo](docs/gui-scan.png)

![Model tab with training charts](docs/gui-model.png)

![Review tab](docs/gui-review.png)

![Model tab, dark theme](docs/gui-model-dark.png)

## Reviewing and cleaning up flagged files

After a scan, `review` (navigator), menu option 5, `run.bat` option 7 or `python main.py review` steps through every inspected file that has PII indicators (`--all` includes the rest). For each file you see its severity, indicator counts, CNN score and size, then choose:

- **o** open it in its default application (to look before deciding);
- **k** keep: it is PII, leave it where it is;
- **n** not PII: a false alarm;
- **q** quarantine: after a y/N confirmation, move it to `outputs/quarantine/<id>/` and record where it came from; `restore` (or menu option 6) puts it back and refuses to overwrite anything;
- **r** recycle: after a y/N confirmation, send it to the Windows Recycle Bin (or the macOS/Linux Trash), where it can be restored by the operating system;
- **s** skip, **x** stop.

Nothing is permanently deleted. Every decision except skip is also saved as a training label (see *Learning from your decisions*). Files that no longer exist are left out, and actions refuse links and missing files.

## Reports, results and folders

`results` pages through the ranked list of the last scan with filters that combine: `--high` (above the threshold), `--ext csv`, `--folder Documents` (any folder of that name below the root), `--changed` (new or changed since the previous scan). `next` and `prev` move between pages. `folders [depth]` ranks folders by how many files score above the threshold, then by their highest and mean score, which shows where PII clusters. `report` writes a self-contained HTML page (summary cards, verified files with indicator counts, riskiest folders, top 50 paths; light and dark mode) and opens it. The report contains paths from your computer, so keep it private.

## Settings menu

Menu option 7 lists the scan options people change most (`TOP_K_FILES`, `MAX_FILES_TO_SCAN`, `INCLUDE_HIDDEN_FILES`, `SHOW_SCAN_PROGRESS`, `PREDICTION_THRESHOLD`, `AUTO_TUNE_THRESHOLD`, `MAX_INSPECTION_BYTES`, `REUSE_UNCHANGED_SCORES`). Changes are checked (for example a threshold must lie between 0 and 1) and apply to the session; **s** saves only values that differ from `config.py` into `user_settings.json`, which overrides `config.py` on the next start, and **r** resets everything to `config.py`. Model and training settings stay in `config.py` because they require retraining.

## Command line

`python main.py` with no arguments opens the menu. Commands for scripts and quick use:

```powershell
python main.py scan "C:\Users\me\Documents" --top 20 --html   # rank, verify the top 20, write and open the report
python main.py scan "C:\Users\me\Documents" --no-inspect        # rank names only; opens no file contents
python main.py scan "D:\Shared" --fail-on-pii                     # exit code 3 when any verified file has indicators
python main.py results --high --ext xlsx --limit 100
python main.py report --no-open
python main.py review
python main.py restore
python main.py full                                               # still asks for SCAN and INSPECT
python main.py train --epochs 30
```

Passing a folder to `scan` is the authorization for that folder (like selecting it in the navigator); links and junctions are refused as roots. `full` keeps both approvals unless `--yes` (metadata scan) and `--inspect` (content check) are given explicitly for authorized automation. Exit codes: 0 success, 1 failure or cancelled, 2 bad arguments, 3 PII found with `--fail-on-pii`.

## Continuous integration

`.github/workflows/tests.yml` runs on every push and pull request on **Windows and Linux** with Python 3.11 and 3.13: it installs CPU PyTorch and the optional PDF reader, runs all unit tests (on Windows this includes the junction-boundary and fixed-drive tests that are skipped elsewhere; on Linux the GUI tests run on a virtual display), runs the synthetic demo, and exercises the command line. Check the Actions tab on GitHub for results.

## Lesson 36 and Lesson 41

Lesson 36 delivers the real trainable CPU CNN, reproducible content-ground-truth data, family-disjoint evaluation, model persistence, shared two-mode inference, root-locked navigation, drive discovery, incremental ranked reports, explicit broad-scan approvals, limited deterministic verification, tests and synthetic demo.

Lesson 41 extensions now implemented (confirm against your course rubric): a larger dataset with realistic and multilingual families, repeated-seed experiments, a shuffled-label control, error analysis, calibration evaluation, saved and compared hyperparameter experiments of the same CNN, baseline comparisons, resumable scans with change tracking, additional parsers (Office, PDF, zip, email, contacts, calendars), address and identifier verification, and learning from your own review decisions. Also implemented since: race-safe file opening, schedule verification, legacy Office/Outlook files, and OCR for images and scanned PDFs. Remaining ideas: a full OLE parser, non-English schedule words, and directory-level race protection during traversal (files are protected at open time). This checkpoint prioritizes likely PII; it does not certify file safety.

## Verification in the development environment

The original synthetic demo was run on Windows, Python 3.14 and PyTorch 2.15.0+cpu. The later changes were developed on Linux (Python 3.13, PyTorch 2.15.0 from PyPI, pypdf 7.1.1): all 89 `unittest` tests pass with four Windows-only tests skipped (junction boundary, fixed-drive discovery, Recycle Bin and the open-handle path check), OCR was tested with Tesseract 5.3, and the suite also passes with no optional packages installed, the menu, navigator, review, settings and command line were driven with scripted input and in a real terminal, and the HTML report was rendered in a browser at desktop and phone widths. **They have not been run on Windows here**: the CI workflow runs the whole suite, including the Windows-only tests, on Windows for every push, and `run.bat`, `tree.com`, the Recycle Bin and console colors still deserve a quick manual check.

Final-model results are in section 3. Historical default-seed results on the checkpoint synthetic corpus (held-out test, 432 paths): precision 0.797, recall 0.857, F1 0.826, ROC AUC 0.945; the all-positive baseline F1 is 0.667. Five consecutive seeds gave F1 0.851 +/- 0.016 (range 0.826-0.873) and AUC 0.931 +/- 0.017. The shuffled-label control scored AUC 0.45 against 0.95 for real labels, so the CNN learns from the labels rather than memorizing. The sweep confirmed the default architecture (32 filters, kernel 5, dropout 0.2) as best on validation. Calibration: expected calibration error is 0.12; validation is nearly separable, so the fitted temperature stays at 1.0; the remaining over-confidence most likely comes from decoy families that happen to be rarer in validation than in test. The error analysis attributes most mistakes to those decoys (for example benign `reports/weather` files and PII-bearing files named only `records` or in other languages), which no path-only model can separate; this is why verification reads the contents of the top files. Scores here are on synthetic data and do not establish real-world accuracy. No broad real-drive traversal or real personal-file inspection was performed. NumPy is included in the dependencies to prevent PyTorch missing-NumPy startup warnings.

