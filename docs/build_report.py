"""Build docs/Final_Report.pdf from the reproducible results.

    python evaluate.py                    # writes outputs/evaluation.json
    python docs/build_report.py           # writes docs/Final_Report.html (open it and "Print to PDF")

The PDF in the repository was printed from that HTML with headless Chromium. Numbers come from
outputs/evaluation.json; the training-curve figure uses docs/report_history.json (the per-epoch
history of the seed-100 final model).
"""
import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

BLUE, ORANGE, GRAY, INK, MUTED, GRID = "#257de0", "#f47230", "#b9b3a8", "#191919", "#5a5a5a", "#e4e4e4"


def f3(x):
    return f"{x:.3f}"


def bar_chart(items, highlight, errors=None, width=700, row=24):
    """Horizontal F1 bars; the CNN bar is blue with a ±1 std whisker, others gray. Values labeled."""
    left, right, top = 250, 70, 10
    height = top + row * len(items) + 30
    scale = (width - left - right)
    out = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="F1 by method">']
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        x = left + scale * t
        out.append(f'<line x1="{x}" y1="{top - 4}" x2="{x}" y2="{height - 26}" stroke="{GRID}"/>')
        out.append(f'<text x="{x}" y="{height - 10}" font-size="11" fill="{MUTED}" text-anchor="middle">{t:g}</text>')
    for i, (name, value) in enumerate(items):
        y = top + row * i
        color = BLUE if name == highlight else GRAY
        out.append(f'<text x="{left - 8}" y="{y + 17}" font-size="12" fill="{INK}" text-anchor="end">{html.escape(name)}</text>')
        out.append(f'<rect x="{left}" y="{y + 5}" width="{max(2, scale * value)}" height="{row - 10}" fill="{color}" rx="2"/>')
        label_x = left + scale * value + 6
        if errors and name in errors:
            lo, hi = value - errors[name], value + errors[name]
            out.append(f'<line x1="{left + scale * lo}" y1="{y + 15}" x2="{left + scale * hi}" y2="{y + 15}" stroke="{INK}" stroke-width="1.5"/>')
            for v in (lo, hi):
                out.append(f'<line x1="{left + scale * v}" y1="{y + 10}" x2="{left + scale * v}" y2="{y + 20}" stroke="{INK}" stroke-width="1.5"/>')
            label_x = left + scale * hi + 6
        out.append(f'<text x="{label_x}" y="{y + 19}" font-size="12" fill="{INK}">{value:.2f}</text>')
    out.append("</svg>")
    return "".join(out)


def loss_chart(history, best_epoch, width=700, height=190):
    left, right, top, bottom = 46, 90, 12, 34
    train = [h["train"] for h in history]
    valid = [h["validation"] for h in history]
    hi = max(train + valid) * 1.05
    n = len(history)
    x = lambda i: left + (width - left - right) * i / max(1, n - 1)
    y = lambda v: top + (height - top - bottom) * (1 - v / hi)
    out = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="Training and validation loss">']
    for t in (0, 0.2, 0.4, 0.6):
        if t <= hi:
            out.append(f'<line x1="{left}" y1="{y(t)}" x2="{width - right}" y2="{y(t)}" stroke="{GRID}"/>')
            out.append(f'<text x="{left - 6}" y="{y(t) + 4}" font-size="11" fill="{MUTED}" text-anchor="end">{t:.1f}</text>')
    for e in range(0, n, 4):
        out.append(f'<text x="{x(e)}" y="{height - 16}" font-size="11" fill="{MUTED}" text-anchor="middle">{e + 1}</text>')
    out.append(f'<text x="{(left + width - right) / 2}" y="{height - 2}" font-size="11" fill="{MUTED}" text-anchor="middle">epoch</text>')
    bx = x(best_epoch - 1)
    out.append(f'<line x1="{bx}" y1="{top}" x2="{bx}" y2="{height - bottom}" stroke="{MUTED}" stroke-dasharray="4 3"/>')
    out.append(f'<text x="{bx - 4}" y="{top + 10}" font-size="11" fill="{MUTED}" text-anchor="end">kept: epoch {best_epoch}</text>')
    for values, color, name in ((train, BLUE, "training"), (valid, ORANGE, "validation")):
        points = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(values))
        out.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>')
        out.append(f'<circle cx="{x(n - 1)}" cy="{y(values[-1])}" r="4" fill="{color}" stroke="#fff" stroke-width="2"/>')
        out.append(f'<text x="{x(n - 1) + 8}" y="{y(values[-1]) + 4}" font-size="12" fill="{INK}">{name}</text>')
    out.append("</svg>")
    return "".join(out)


def build():
    r = json.loads((ROOT / "outputs" / "evaluation.json").read_text(encoding="utf-8"))
    hist = json.loads((ROOT / "docs" / "report_history.json").read_text(encoding="utf-8"))
    s, c, b, rob = r["cnn_summary"], r["control_summary"], r["baselines"], r["robustness"]
    seed100 = r["cnn_runs"][0]
    cm = seed100["confusion"]
    sp = r.get("speed", {})
    keys = list(b)
    best_word, file_type, keyword = keys[1], keys[2], keys[3]
    f1_min = min(x["f1"] for x in r["cnn_runs"]); f1_max = max(x["f1"] for x in r["cnn_runs"])
    auc_min = min(x["auc"] for x in r["cnn_runs"]); auc_max = max(x["auc"] for x in r["cnn_runs"])
    from model import PathCNN, model_settings
    params = sum(p.numel() for p in PathCNN(**model_settings()).parameters())
    items = [("Keyword list (generator words)", b[keyword]["f1"]), ("CNN, final model (5 seeds)", s["f1"]["mean"]),
             ("Flag every file", b["Flag every file"]["f1"]), ("File type only", b[file_type]["f1"]),
             ("Best single word (\"csv\")", b[best_word]["f1"]), ("Shuffled-label control", c["f1"]["mean"])]
    fig1 = bar_chart(items, "CNN, final model (5 seeds)", {"CNN, final model (5 seeds)": s["f1"]["std"]})
    fig2 = loss_chart(hist["history"], hist["best_epoch"])
    pm = lambda d: f"{d['mean']:.3f} ± {d['std']:.3f}"
    rows = "".join(f"<tr><td>{html.escape(name)}</td><td>{f3(v['cnn_f1'])}</td><td>{f3(v['keyword_f1'])}</td></tr>" for name, v in rob.items())
    speed_line = (f"Training the final model takes about {r['train_seconds_mean']:.0f} s on a 4-core CPU; the CNN scores about "
                  f"{sp.get('cnn_paths_per_second', 0):,.0f} file names per second, a 20,000-file folder is ranked in "
                  f"{sp.get('rank_20000_files_seconds', 0):.1f} s including the disk walk, and checking one file's contents takes "
                  f"{sp.get('check_one_file_ms', 0):.1f} ms.") if sp else ""

    body = f"""
<header>
  <h1>PII Detection Agent: Final Technical Report</h1>
  <p class="meta">CS471 Artificial Intelligence, Final Project Capstone &middot; C1C Zachary Poupart and C1C Skyler Wuest<br>
  Repository: github.com/skylerwuest-del/pii-detector (submitted version: tag <code>final</code>)</p>
</header>

<h2>1. Operational problem and objectives</h2>
<p>Personally identifiable information (PII) ends up scattered across ordinary computers: surveys report that 80% of organizations
have PII saved on employee machines against policy, and 41% of users keep copies of passports or IDs on their devices. An auditor or
a user cleaning a machine before turn-in cannot open every file, and the files that matter are often named in ways that only hint at
their contents.</p>
<p><b>Objective.</b> Build an agent that, on a computer the user owns or is authorized to audit, (1) ranks every file by the
probability that it contains PII using only its name and path, (2) verifies the highest-ranked files by reading their contents with
deterministic rules, and (3) lets a person review and clean up the confirmed files. Our original expectations were that a neural
network could prioritize sensitive files from metadata alone well enough to put most PII-bearing files at the top of the list, that
content checks of the top files would validate those predictions, and that the learned model would do better than simple filename rules.</p>

<h2>2. AI algorithm and implementation</h2>
<p><b>Problem type.</b> Supervised binary classification of file paths (contains PII or not); the classifier's score is used to rank
files. <b>Algorithm.</b> A character-level one-dimensional convolutional neural network (CNN) in PyTorch, the project's only
machine-learning algorithm. Each relative path (for example <code>hr/employees.csv</code>) is lowercased, accent-folded, truncated to its
last {config.MAX_PATH_LENGTH} characters and mapped to integer IDs. A learned embedding turns each character into a {config.EMBEDDING_DIM}-number
vector; a convolution with {config.NUM_FILTERS} filters slides a {config.KERNEL_SIZE}-character window along the path,
h[f,t] = b<sub>f</sub> + &Sigma;<sub>c,j</sub> W<sub>f,c,j</sub>&middot;E<sub>c,t+j</sub>, followed by ReLU and global max pooling (each filter keeps
its strongest match anywhere in the path), dropout ({config.DROPOUT_RATE}) and a linear layer giving one logit z. The score is
&sigma;(z) = 1/(1+e<sup>&minus;z</sup>); a file is flagged when the score is at least {config.PREDICTION_THRESHOLD}. The model has {params:,} trainable
weights. Training minimizes class-weighted binary cross-entropy, &minus;[y log &sigma;(z) + (1&minus;y) log(1&minus;&sigma;(z))], with
backpropagation and AdamW (learning rate {config.LEARNING_RATE}, weight decay {config.WEIGHT_DECAY}, batch size {config.BATCH_SIZE}, up to
{config.EPOCHS} epochs). Path augmentation (separator swaps, copy suffixes, extra folders, typos) varies the training names each epoch,
and the epoch with the best validation ROC-AUC is kept (early stopping after {config.EARLY_STOPPING_PATIENCE} epochs without improvement).</p>
<p><b>Features: chosen or learned?</b> We deliberately chose the input: names and paths only, because they can be read for every file on a
drive without opening anything (fast and private). The features that matter inside that input are learned: the convolution filters
discover which character fragments (for example &ldquo;pay&rdquo;, &ldquo;ssn&rdquo;, &ldquo;emp&rdquo;) indicate PII. Hyperparameters were chosen
by repeated manual experiments on validation data (each setting was edited and retrained many times): a kernel of 3 overfit less than
larger kernels, learning rate 0.002 was stable where 0.005 thrashed, and a threshold of 0.6 balanced missed PII against false alarms.</p>
<p><b>Agent implementation.</b> Stage 1 enumerates files without following links and ranks them with the CNN (scores are cached so rescans
are fast). Stage 2 opens only the top K readable files (text, Office, PDF, email, archives, OCR of images) through a race-safe open and
counts PII indicators with regular expressions and checksums (Luhn, ABA, IBAN mod-97); matched values are never displayed. Stage 3 is a
review workflow: open, keep, mark not-PII, quarantine (reversible) or Recycle Bin; decisions are saved as training labels. A full-computer
scan requires typing SCAN, and reading contents requires typing INSPECT. The agent runs from a menu, a command line or a GUI.</p>

<h2>3. Experimental design and baseline</h2>
<p><b>Data.</b> Real labeled PII cannot be used, so the data is synthetic and seeded: {config.PATH_FAMILIES} path templates with
{config.EXAMPLES_PER_FAMILY} variations each (4,236 paths, half with PII). Each file's label is decided by its generated <i>contents</i>, and
names are then chosen with realistic overlap, including decoys (benign files with sensitive-sounding names and PII files with generic
names), so a keyword does not settle the label. Whole templates are split 70/15/15 into training, validation and test, so the
{r['test_files']} test paths ({r['test_pii_files']} with PII) use name patterns never seen in training.</p>
<p><b>Metrics.</b> Precision (flagged files that really contain PII), recall (PII files found), F1 (their harmonic mean) and ROC-AUC
(probability that a random PII file scores above a random clean file; 0.5 is chance), all on the held-out test set.
<b>Variability:</b> the CNN is retrained with {r['seeds']} seeds and reported as mean &plusmn; standard deviation.</p>
<p><b>Controls and baselines</b>, all on the same test files: (a) a <i>shuffled-label control</i>, the same CNN trained on scrambled labels,
which shows whether it learns anything real; (b) <i>flag every file</i>; (c) the <i>best single word</i>, chosen on the training data only;
(d) <i>file type only</i> (spreadsheet-like extensions); and (e) a <i>keyword list</i> of {keyword.split('(')[1].split()[0]} sensitive words taken from the data
generator's own vocabulary, deliberately the strongest simple rule we could write. A robustness test repeats the comparison after adding
typos, changed separators, copy suffixes and extra folders to the test names. Everything is reproduced by <code>python evaluate.py</code>.</p>

<h2>4. Quantitative results and analysis</h2>
<table>
<tr><th>Method (660 held-out test paths)</th><th>Precision</th><th>Recall</th><th>F1</th><th>ROC-AUC</th></tr>
<tr class="hl"><td>CNN, final model ({r['seeds']} seeds, mean &plusmn; std)</td><td>{pm(s['precision'])}</td><td>{pm(s['recall'])}</td><td>{pm(s['f1'])}</td><td>{pm(s['auc'])}</td></tr>
<tr><td>Shuffled-label control ({r['seeds']} seeds)</td><td>{pm(c['precision'])}</td><td>{pm(c['recall'])}</td><td>{pm(c['f1'])}</td><td>{pm(c['auc'])}</td></tr>
<tr><td>Flag every file</td><td>{f3(b['Flag every file']['precision'])}</td><td>1.000</td><td>{f3(b['Flag every file']['f1'])}</td><td>0.5</td></tr>
<tr><td>Best single word (&ldquo;csv&rdquo;)</td><td>{f3(b[best_word]['precision'])}</td><td>{f3(b[best_word]['recall'])}</td><td>{f3(b[best_word]['f1'])}</td><td></td></tr>
<tr><td>File type only</td><td>{f3(b[file_type]['precision'])}</td><td>{f3(b[file_type]['recall'])}</td><td>{f3(b[file_type]['f1'])}</td><td></td></tr>
<tr><td>Keyword list (generator vocabulary)</td><td>{f3(b[keyword]['precision'])}</td><td>{f3(b[keyword]['recall'])}</td><td>{f3(b[keyword]['f1'])}</td><td></td></tr>
</table>
<figure>{fig1}<figcaption>Figure 1. F1 on the held-out test set. Blue: the CNN (5-seed mean, whisker &plusmn;1 std). The CNN beats every
simple baseline except a keyword list built from the generator's own words.</figcaption></figure>
<p>Across seeds, F1 ranged from {f3(f1_min)} to {f3(f1_max)} and ROC-AUC from {f3(auc_min)} to {f3(auc_max)}. The default seed (100) reaches
precision {f3(seed100['precision'])}, recall {f3(seed100['recall'])}, F1 {f3(seed100['f1'])} and ROC-AUC {f3(seed100['auc'])}: {cm['tp']} PII files caught,
{cm['fn']} missed, {cm['fp']} false alarms and {cm['tn']} clean files correctly skipped. The best tuned run shown in our presentation
(F1 0.838, ROC-AUC 0.967) has a typical F1 and an AUC above this seed range.</p>
<p><b>Interpretation.</b> The CNN learns real signal: trained on shuffled labels the same network stays at chance (ROC-AUC
{c['auc']['mean']:.2f}) and flags almost nothing, while the real model ranks a PII file above a clean one about
{100 * s['auc']['mean']:.0f}% of the time. No single feature decides: the best one-word rule reaches F1 {b[best_word]['f1']:.2f} and file
type alone {b[file_type]['f1']:.2f}, against {s['f1']['mean']:.2f} for the CNN. Recall varies most between seeds (&plusmn;{s['recall']['std']:.2f}),
so single runs should not be over-interpreted. {speed_line}</p>
<table>
<tr><th>Same test files with messier names (seed 100)</th><th>CNN F1</th><th>Keyword-list F1</th></tr>{rows}
</table>
<p><b>Failure cases.</b> (1) The keyword list beats the CNN on clean synthetic names (F1 {b[keyword]['f1']:.3f} vs {s['f1']['mean']:.3f}),
because those names were generated from exactly those words; with two typos per name the two converge (about 0.82 each). (2) Decoy
files defeat any name-only model: a PII file named like <code>stuff/records/*.pdf</code> or written in another language is often missed,
and benign <code>reports/weather_*.csv</code> files are flagged. (3) The model overfits the limited data (Figure 2): validation loss levels
off while training loss keeps falling, which is why the best validation epoch is kept.</p>
<figure>{fig2}<figcaption>Figure 2. Training and validation loss of the final model (seed 100). Validation loss flattens after
roughly 15 epochs while training loss keeps falling (overfitting); early stopping kept epoch {hist['best_epoch']}.</figcaption></figure>
<p><b>Did the results support our expectations?</b> Partly. As expected, metadata alone prioritizes PII well (ROC-AUC
{s['auc']['mean']:.2f} on unseen name patterns, far above chance and above any single feature), the ranking is fast enough for a whole drive,
and content verification confirms the top files (in the synthetic demonstration, 5 of the 10 top-ranked files were confirmed to contain
PII, and the rules reject the rest). Contrary to our expectation, the CNN did <i>not</i> beat a well-chosen keyword list on this data;
our synthetic names are too word-driven to show the CNN's advantage, which would have to be demonstrated on real, independently named files.</p>

<h2>5. Limitations and tactical implications</h2>
<ul>
<li><b>Synthetic data only.</b> All results come from generated paths; real-world accuracy is unmeasured, and the keyword comparison
shows the data does not yet separate the CNN from simple rules.</li>
<li><b>Overfitting from limited data.</b> 353 templates are few; more, and more varied, training families are the main improvement.</li>
<li><b>Disguised names evade a name-only model.</b> A PII file renamed <code>item.txt</code> ranks low, and only the top files are read.
&ldquo;No indicators&rdquo; is not proof a file is clean.</li>
<li><b>Forensics.</b> Scanning can update file access times; forensic work should scan a copy of the drive.</li>
</ul>
<p><b>Tactical implications.</b> For a data-spill response or a pre-turn-in check of a government laptop, the agent turns an impossible
manual search into minutes: it ranks tens of thousands of files in seconds, opens nothing without approval, never displays the PII it
counts, and cleans up reversibly. Its failures shape how it should be used: missed PII stays on the machine ({cm['fn']} of
{r['test_pii_files']} test files for the default model), so the tool should be used to <i>prioritize</i> human review, not to certify a
machine clean; false alarms only cost review time because nothing is deleted automatically. Before operational use it must be validated
on real, consented data, and its review decisions should be fed back as training labels so it learns an organization's own naming.</p>

<h2>Contributions and reproducibility</h2>
<p><b>Skyler Wuest:</b> the checkpoint baseline (CNN, training, synthetic data, scan modes, verification, launcher, demo, original tests);
after the checkpoint, the realistic demo, credential detection, experiment history and comparisons, explicit held-out evaluation and the
hyperparameter experiments behind the final model. <b>Zachary Poupart:</b> after the checkpoint, the training-method, verification,
scanning, cleanup and interface improvements, the GUI, CI and tests, the reproducible evaluation (baselines, controls, seed study) and
documentation. Both used AI coding assistants (OpenAI Codex and Claude Code), as recorded in the repository.
<b>Reproduce:</b> install the dependencies in <code>requirements.txt</code>, then run <code>python demo.py</code> (trains and activates the
final model on a fresh checkout and runs the demonstration), <code>python evaluate.py</code> (every number in this report) and
<code>python -m unittest discover -s tests</code> (89 tests). The README gives Windows one-click steps (<code>run.bat</code>).</p>
"""
    css = """
@page { size: Letter; margin: 0.65in 0.75in; }
body { font-family: "Segoe UI", Calibri, Arial, "Liberation Sans", sans-serif; font-size: 10pt; line-height: 1.34; color: #191919; }
h1 { font-size: 17pt; margin: 0 0 2pt; } .meta { color: #555; font-size: 9.5pt; margin: 0 0 8pt; }
h2 { font-size: 12.3pt; margin: 12pt 0 3pt; border-bottom: 1px solid #ddd; padding-bottom: 2pt; break-after: avoid; page-break-after: avoid; }
p { margin: 3pt 0 6pt; } ul { margin: 3pt 0 6pt 16pt; padding: 0; } li { margin-bottom: 3pt; }
code { font-family: Consolas, "DejaVu Sans Mono", monospace; font-size: 9pt; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 8pt; font-size: 9.4pt; page-break-inside: avoid; }
th, td { border-bottom: 1px solid #e2e2e2; padding: 3pt 6pt; text-align: right; } th:first-child, td:first-child { text-align: left; }
th { border-bottom: 1.5px solid #999; } tr.hl td { font-weight: 600; background: #eef5fd; }
figure { margin: 4pt 0 6pt; page-break-inside: avoid; } figure svg { max-height: 2.3in; } figcaption { font-size: 9pt; color: #555; margin-top: 2pt; }
svg text { font-family: "Segoe UI", Calibri, Arial, "Liberation Sans", sans-serif; }
"""
    page = f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>PII Detection Agent: Final Technical Report</title><style>{css}</style></head><body>{body}</body></html>"
    out = ROOT / "docs" / "Final_Report.html"
    out.write_text(page, encoding="utf-8")
    return out


if __name__ == "__main__":
    print(build())
