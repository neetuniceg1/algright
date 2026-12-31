# Algright - Adaptive AI EEG Denoising & Classification Pipeline

> Brain-Computer Interface (BCI) research framework that uses Artificial Intelligence to clean noisy brain signals (EEG) and classify motor imagery tasks (left hand vs right hand movement intention).

---

## What Does This Project Do?

```
Noisy EEG Signal  -->  [Clean It]  -->  [Classify It]  -->  Brain-Computer Interface
```

1. **Generates or loads EEG data** (brain signals) - synthetic or real from PhysioNet dataset
2. **Cleans the noise** using 3 stages: traditional filters + adaptive filters + AI neural network
3. **Classifies** the cleaned signals using CSP features + SVM/LDA
4. **Self-learns** and adapts in real-time when the signal distribution changes
5. **Visualizes** everything with 13 publication-quality figures + a live web dashboard

---

## Project Structure

```
algright/
|
|-- config.py                   # All settings in one place (hyperparameters)
|-- run_pipeline.py             # Main script - run this to start everything
|-- run_streaming.py            # Stream EEG data over network (LSL)
|-- requirements.txt            # Full list of packages to install
|-- requirements_core.txt       # Minimal packages (if full list fails)
|
|-- adaptive_filter/            # Adaptive noise cancellation (LMS/RLS)
|-- ai_denoising/               # AI neural network for denoising (PyTorch DAE)
|-- classification/             # Feature extraction (CSP) + Classification (SVM/LDA)
|-- data_pipeline/              # Load datasets + stream EEG data (MOABB + LSL)
|-- evaluation/                 # Metrics (SNR, accuracy) + 13 publication figures
|-- preprocessing/              # Bandpass + Notch signal filters
|-- synthetic/                  # Generate fake EEG signals for testing
|-- self_learning/              # Online self-adaptation engine
|-- dashboard/                  # Live web dashboard (Flask + React)
|-- results/                    # Generated figure files (PNG)
```

---

## Step-by-Step Setup Guide (Follow Exactly)

### STEP 1: Install Python (if you don't have it)

You need **Python 3.9 or higher**. 

1. Go to [https://www.python.org/downloads/](https://www.python.org/downloads/)
2. Click **"Download Python 3.x.x"** (latest version)
3. Run the installer
4. **IMPORTANT:** Check the box that says **"Add Python to PATH"** during installation
5. Click "Install Now"

**Verify it installed correctly.** Open Command Prompt (search "cmd" in Windows Start menu) and type:
```
python --version
```
You should see something like `Python 3.11.x`. If you see an error, Python is not added to PATH. Reinstall and check the box.

**`python` command not working?** On some Windows setups, `python` points to the Microsoft Store shortcut (which just opens the Store / shows a "Python was not found" error) even though Python is actually installed. Try using `py` instead:
```
py --version
```
If `py --version` works, then use `py` everywhere instead of `python` in this guide, e.g.:
```
py run_pipeline.py --mode offline
py -m venv venv
py -m pip install -r requirements.txt
```

---

### STEP 2: Download This Project

**Option A - Using Git (Recommended):**
```
git clone https://github.com/Nitay2004/algright.git
cd algright
```

**Option B - Without Git:**
1. Go to [https://github.com/Nitay2004/algright](https://github.com/Nitay2004/algright)
2. Click the green **"Code"** button
3. Click **"Download ZIP"**
4. Extract the ZIP file
5. Open Command Prompt, navigate to the extracted folder:
```
cd C:\Users\YourName\Downloads\algright-main
```

---

### STEP 3: Create a Virtual Environment (Recommended but Optional)

A virtual environment keeps this project's packages separate from your other Python projects.

Open Command Prompt in the project folder and run:
```
python -m venv venv
```

Now activate it:
```
venv\Scripts\activate
```

You should see `(venv)` appear at the start of your command prompt line. This means it's working.

> **Note:** Every time you open a new Command Prompt to work on this project, you must activate the venv again by running `venv\Scripts\activate` from the project folder.

---

### STEP 4: Install All Required Packages

**Option A - Full install (all features):**
```
pip install -r requirements.txt
```

**Option B - If full install fails, install core only:**
```
pip install -r requirements_core.txt
```

**What each package does:**

| Package | What It Does | Required? |
|---------|-------------|-----------|
| `numpy` | Math operations on arrays | YES |
| `scipy` | Signal filtering (bandpass, notch) | YES |
| `scikit-learn` | Machine learning (SVM, LDA, metrics) | YES |
| `torch` | AI neural network (denoising autoencoder) | YES |
| `mne` | EEG data handling + CSP feature extraction | YES |
| `matplotlib` | Generate plots and figures | YES |
| `pandas` | Data manipulation | YES |
| `padasip` | Adaptive filter algorithms (LMS/RLS) | Optional |
| `pylsl` | Real-time EEG streaming over network | Optional |
| `moabb` | Download PhysioNet EEG datasets | Optional |
| `braindecode` | Advanced EEG deep learning | Optional |
| `flask` | Web server for dashboard | Optional |
| `flask-socketio` | Real-time WebSocket communication | Optional |
| `openpyxl` | Excel summaries and study workbooks | Optional |
| `pytest` | Controller unit test suite | Optional |

**If `pip install` is slow, use:**
```
pip install -r requirements.txt -i https://pypi.org/simple/
```

**If you get permission errors:**
```
pip install -r requirements.txt --user
```

---

### STEP 5: Verify Installation

Run this command to check if everything is installed:
```
python -c "import numpy, scipy, sklearn, torch, mne, matplotlib; print('All packages installed successfully!')"
```

If you see `All packages installed successfully!`, you're good to go. If you see an error like `ModuleNotFoundError`, install that specific package:
```
pip install <package_name>
```

---

## How to Run the Project

### Run Mode 1: OFFLINE (Easiest - No internet needed)

This uses synthetic (fake) EEG data. Good for testing.

```
python run_pipeline.py --mode offline
```

**What happens:**
- Generates 200 fake EEG signals (64 channels, 250 Hz sampling rate)
- Adds noise to them
- Cleans them using 3 methods (filters + adaptive + AI)
- Classifies left vs right hand movement
- Generates 13 figure files in the `results/` folder
- Prints accuracy, SNR improvement, and latency to console

**Takes about 1-3 minutes depending on your computer.**

---

### Run Mode 2: DATASET (Needs internet, first time only)

This downloads real brain signal data and runs the full pipeline on it.

```
python run_pipeline.py --mode dataset                     # default = openbmi
python run_pipeline.py --mode dataset --dataset physionet # sirf physionet
python run_pipeline.py --mode dataset --dataset openbmi   # sirf openbmi
python run_pipeline.py --mode dataset --dataset bci2a     # sirf bci2a
```

**First run downloads the data** for the selected dataset. Subsequent runs use the cached data (in `C:\Users\<you>\mne_data`).

**Multi-dataset mode** (run several back-to-back, a summary table is printed at the end):

```
python run_pipeline.py --mode dataset --dataset openbmi bci2a   # dono
python run_pipeline.py --mode dataset --dataset all             # all datasets
```

**Supported datasets (name -> what it is):**

| Name | Dataset | Trials/Subj | Notes |
|------|---------|-------------|-------|
| `openbmi` | OpenBMI Lee2019 (default) | 54 | Binary left/right MI, best accuracy (~82%) |
| `bci2a` | BCI Competition IV 2a | 9 | 22ch, 250 Hz (~74%) |
| `weibo2014` | Weibo 2014 MI | 10 | (~65%) |
| `physionet` | PhysioNet Motor Imagery | 109 | 64ch, 160 Hz (~54%) |
| `bci2b` | BCI Competition IV 2b | 9 | 3ch, 250 Hz |
| `bci4` | BCI Competition IV 4 | 9 | Motor imagery |
| `ofner2017` | Ofner et al. 2017 | 15 | 61ch, 3-class MI |
| `zhou2016` | Zhou et al. 2016 | 4 | 30ch |
| `cho2017` | Cho et al. 2017 | 52 | 64ch, 512 Hz |
| `shin2017` | Shin et al. 2017 A | 29 | 62ch |
| `alexmi` | Alex Motor Imagery | 40 | 64ch, 512 Hz |
| `grossewentrup2009` | Grosse-Wentrup 2009 | 10 | 64ch |
| `sosulski2019` | Sosulski et al. 2019 | 5 | 256ch |

**What happens:**
- Downloads the selected motor-imagery dataset (subjects 1, 2, 3 by default; add `--subjects 1 2 3 4 5 ...` for more)
- Processes real EEG signals through the full pipeline
- Same outputs as offline mode

---

### Run Mode 3: STREAMING (Needs 2 terminals)

This simulates real-time EEG streaming over network.

**Terminal 1** - Start the EEG data streamer:
```
python run_streaming.py
```

**Terminal 2** - Start the pipeline to receive and process:
```
python run_pipeline.py --mode streaming
```

---

### Run Mode 4: WEB DASHBOARD (Interactive UI)

```
python dashboard/backend.py
```

Then open your browser and go to: **http://localhost:5000**

The dashboard is **offline-capable** (all JS, Chart.js and Inter fonts are vendored under
`dashboard/static/vendor/`, no CDN) and has **five tabs** that cover the terminal workflows:

**1. Live Pipeline** — the original denoising pipeline:
- Real-time EEG signal visualization
- Mode selection (Offline / Real Dataset / Live Stream)
- Dataset selector for every supported MOABB dataset (plus subject IDs)
- Parameter controls (channels, noise level, filter type, classifier `auto`/`svm`/`lda`)
- Live metrics (SNR, accuracy, latency)
- Training loss chart, confusion matrix and ROC curve
- Stop button and last saved run summary (`results/dashboard_last_run.json`)

**2. Study Results** — validated saved tables from the three independent papers:
- Signal Fidelity (8 datasets), Robust Noise Shift (10 datasets) and UDA
- Charts and tables read only from saved validated CSV/JSON; no synthesised numbers
- Provenance, source run names, validation check counts, and per-file downloads
- **Export / Import Results Bundle (.zip)**: generated outputs are git-ignored, so this
  packages all exact validated CSV/JSON/MD/XLSX/PNG files with SHA-256 checksums for
  transferring to another machine. Two download scopes: `studies` (3 studies + controller +
  key pipeline outputs) and `all` (every `results/` file). CLI equivalent:
  ```
  py -m dashboard.results_bundle export --scope studies --out results/results_bundle.zip
  py -m dashboard.results_bundle import results/results_bundle.zip
  ```

**3. UDA Runs** — browser and launcher for the cross-subject framework:
- Lists every `results_uda/run_*` folder (dataset, methods, best accuracy)
- Method comparison and target-data availability charts
- Covariance-discrepancy / MMD alignment charts before vs after adaptation
- Subject-level summary, paired Wilcoxon/Holm statistics and the `fig*.png` figures
- Strict `source_only` scaler defaults, protocol/duplicate control panel, Excel workbooks
- Launch a new UDA run directly from the UI (synthetic or any dataset, including `all`)

The UDA tab talks to the backend via `/api/uda/runs`, `/api/uda/run/<name>`,
`/api/uda/figure/<run>/<file>`, `/api/uda/excel/<file>` and `/api/uda/run` (POST). Outputs still go to
`results_uda/`; the original `results/` folder is untouched.

**4. Run Commands** — terminal-equivalent launcher for every allowlisted entrypoint:
- 26 presets across 16 targets: Signal Fidelity, Robust Noise Shift, UDA (strict baseline
  rerun, aggregation, paper analysis), original pipeline/streamer, `view_data.py`,
  `make_results_excel.py`, `make_paper_tables.py`, `make_viva_excel.py`, controller
  phase-1 simulation and pytest suite, dataset pre-download and results bundle CLI
- Editable terminal arguments, exact command preview, **Show --help flags** button
  (`/api/commands/help`), live stdout/stderr stream, Stop button (terminates the whole
  process tree on Windows), and a warning when a user-owned local target is absent
- No shell execution or path traversal; path-valued flags are confined to one approved
  root per target, and the three study runners cannot redirect their output folders at all.
  Every run uses `cwd=<repo root>`; the controller and pytest targets get `PYTHONPATH`
  for `realtime_lr_rest_controller/src` automatically.
- **Dataset Cache**: exact `MNE_DATA` file/subject counts for all 13 MOABB datasets, with
  one-click pre-download (`/api/datasets/cache`, `/api/datasets/prepare`). Missing datasets
  also download automatically when a study CLI runs, with progress in the live log.

**5. Files & Data** — terminal-equivalent file access:
- **Saved Runs (all)**: browse every saved run folder in all five groups (fidelity, robust,
  UDA, original pipeline, controller) with file count, size, timestamp and `config.json`
  summary; preview CSV tables, JSON, text and PNG images; download or open the folder
- **Data Inspector**: UI for `view_data.py` (`--list`, dataset/subject/trial/channel mode,
  or absolute cached raw EDF/FIF/SET/VHDR/GDF file mode with optional `--seconds`);
  live stdout goes to the Run Commands console and the generated
  `results/data_preview_*.png` appears in the preview pane
- **Output Folders & Artifacts**: root/cache folder sizes, safe folder browser with
  upload-free preview/download, and **Open folder** in the OS file manager
- Reads are confined to allowlisted roots (`results/`, `results_uda/`, study folders,
  controller folder, `MNE_DATA`, root docs) via `/api/files/*`.

### Terminal command → Dashboard UI parity

| Terminal command | Dashboard tab / control |
|------------------|-------------------------|
| `py run_pipeline.py --mode offline\|dataset ...` | Live Pipeline (all flags incl. classifier) or Run Commands (`pipeline_*`) |
| `py run_streaming.py --duration 30` | Run Commands → Mock LSL streamer |
| `py -m signal_fidelity_study.run_expanded ...` | Run Commands → Signal Fidelity presets |
| `py -m robust_eeg_noise_shift_study.runner ...` | Run Commands → Robust Noise Shift presets |
| `py -m uda_cross_subject.run_uda ...` | UDA Runs launcher or Run Commands |
| `py -m uda_cross_subject.aggregate_100pct` | Run Commands → UDA 100% aggregation |
| `py -m uda_cross_subject.paper_analysis` | Run Commands → UDA paper analysis (local user-owned file) |
| `.\uda_cross_subject\re_run_strict_baseline.ps1` | Run Commands → UDA strict baseline rerun (~2.5 h, local user-owned file) |
| `py view_data.py --list\|--dataset\|--file` | Files & Data → Data Inspector |
| `py make_results_excel.py --base results --master` | Run Commands → Build pipeline Excel summary |
| `py make_paper_tables.py` / `py make_viva_excel.py` | Run Commands → Reports & Exports |
| `py -m dashboard.download_datasets --datasets ...` | Run Commands or Dataset Cache panel |
| `py -m dashboard.results_bundle export\|import` | Study Results → Export/Import Bundle, or Run Commands |
| `py realtime_lr_rest_controller/src/realtime_lr_rest_controller/run_phase1.py ...` | Run Commands → LR/Rest controller phase-1 |
| `py -m pytest realtime_lr_rest_controller/tests -q` | Run Commands → Controller pytest suite |
| Open `results*/`, `MNE_DATA`, preview CSV/PNG | Files & Data → Saved Runs / Output Folders |

User-owned UDA files (`uda_cross_subject/paper_analysis.py`,
`uda_cross_subject/re_run_strict_baseline.ps1`) stay local and are never committed; on a
fresh clone those two presets are marked *not in checkout* until you copy the files over.

---

## All Command-Line Options

```
python run_pipeline.py [OPTIONS]

Options:
  --mode {offline,dataset,streaming}   Execution mode (default: offline)
  --channels N                         Number of EEG channels (default: 64)
  --sfreq N                            Sampling frequency in Hz (default: 250)
  --noise-snr N                        Noise level in dB (default: -5.0)
                                        Higher = less noise, Lower = more noise
  --filter {lms,rls}                   Adaptive filter type (default: lms)
  --classifier {svm,lda}               Classifier type (default: svm)
```

**Examples:**
```
python run_pipeline.py --mode offline --channels 32 --sfreq 128
python run_pipeline.py --mode offline --noise-snr -10 --filter rls --classifier lda
python run_pipeline.py --mode dataset --channels 64
```

---

## Understanding the Output

### Console Output
After running, you'll see:
```
[Pipeline] Phase 1: Data generation...
[Pipeline] Phase 2: Preprocessing (bandpass + notch)...
[Pipeline] Phase 3: Adaptive filtering (LMS)...
[Pipeline] Phase 4: AI Denoising (Training DAE)...
[Pipeline] Phase 5: Classification (CSP + SVM)...
[Pipeline] Phase 6: Self-Learning Adaptation...
[Pipeline] Phase 7: Evaluation & Visualization...
```

### Generated Figures (in `results/` folder)

| File | What It Shows |
|------|--------------|
| `fig1_eeg_comparison.png` | Noisy vs Denoised vs Clean signal |
| `fig2_pipeline_stages.png` | All 5 stages of signal processing |
| `fig3_heatmap_Noisy_Input.png` | Heatmap of all channels (noisy) |
| `fig3_heatmap_Denoised_Signal.png` | Heatmap of all channels (denoised) |
| `fig4_frequency_spectrum.png` | Frequency power spectrum analysis |
| `fig5_dae_training.png` | AI model training loss curve |
| `fig6_snr_comparison.png` | Signal-to-noise ratio improvement |
| `fig7_confusion_matrix.png` | Classification accuracy matrix |
| `fig8_roc_curve.png` | ROC curve with AUC score |
| `fig9_latency_benchmark.png` | Processing speed benchmark |
| `fig10_latent_space.png` | t-SNE/PCA visualization |
| `fig11_adaptation_curve.png` | Self-learning adaptation over time |
| `fig12_architecture.png` | Neural network architecture diagram |
| `fig13_per_channel.png` | Per-channel denoising comparison |

---

## How the AI Pipeline Works (Technical Overview)

```
                    THE 6-STAGE PIPELINE
                    =====================

Stage 1: DATA ACQUISITION
    |-- Synthetic EEG (64 channels, 250 Hz)
    |-- OR PhysioNet Dataset via MOABB
    '-- OR Live LSL Stream

Stage 2: PREPROCESSING
    |-- Bandpass Filter (0.5 - 50 Hz) -- removes out-of-range frequencies
    '-- Notch Filter (50 Hz) -- removes powerline interference

Stage 3: ADAPTIVE FILTERING
    '-- LMS or RLS algorithm -- learns and cancels noise adaptively

Stage 4: AI DENOISING
    |-- Denoising Autoencoder (1D Convolutional Neural Network)
    |-- Encoder: 64 -> 32 -> 16 -> latent_dim (compressed representation)
    '-- Decoder: latent_dim -> 16 -> 32 -> 64 (reconstructed clean signal)

Stage 5: CLASSIFICATION
    |-- CSP (Common Spatial Pattern) -- extracts discriminative features
    '-- SVM or LDA -- classifies left vs right hand motor imagery

Stage 6: SELF-LEARNING
    |-- Detects distribution shift using KL-divergence
    |-- Triggers online adaptation when shift detected
    '-- Updates model in real-time without retraining from scratch
```

---

## Troubleshooting Common Issues

### "ModuleNotFoundError: No module named 'X'"
```
pip install X
```

### "torch.cuda.is_available() = False"
This is normal if you don't have an NVIDIA GPU. The project works on CPU. Training will be slower but functional.

### "pip install padasip fails"
Try:
```
pip install padasip --no-cache-dir
```
If it still fails, the adaptive filter module won't work but everything else will.

### "MOABB dataset download fails"
Make sure you have internet connection. If it keeps failing, use `--mode offline` instead.

### "Flask/SocketIO import error for dashboard"
```
pip install flask flask-socketio
```

### "Permission denied" during pip install
```
pip install -r requirements.txt --user
```

### "Python is not recognized as an internal or external command"
Reinstall Python and make sure to check **"Add Python to PATH"** during installation.

### "Python was not found; run without arguments to install from the Microsoft Store"
This means `python` is hitting the Windows **App Execution Alias** (a Store shortcut) instead of a real Python. Python may actually be installed — just type `py` instead of `python` for every command in this guide:
```
py run_pipeline.py --mode dataset --dataset all
py --version
```
You can also permanently fix it by disabling the aliases: **Settings → Apps → Advanced app settings → App execution aliases**, and turning off the **python.exe / python3.exe** entries.

---

## Configuration

All settings are in `config.py`. You can change:

| Setting | Default | Description |
|---------|---------|-------------|
| `sfreq` | 250 | Sampling rate (Hz) |
| `n_channels` | 64 | Number of EEG channels |
| `l_freq` | 0.5 | Bandpass filter low cutoff (Hz) |
| `h_freq` | 50.0 | Bandpass filter high cutoff (Hz) |
| `notch_freq` | 50.0 | Notch filter frequency (Hz) |
| `filter_type` | "lms" | Adaptive filter: "lms" or "rls" |
| `lms_length` | 32 | LMS filter tap length |
| `lms_mu` | 0.01 | LMS learning rate |
| `latent_dim` | 32 | AI model latent space size |
| `batch_size` | 64 | Training batch size |
| `lr` | 1e-3 | Training learning rate |
| `epochs` | 30 | Training epochs |
| `csp_n_components` | 8 | CSP feature dimensions |
| `svm_kernel` | "rbf" | SVM kernel type |
| `noise_snr_db` | -5.0 | Input noise level (dB) |

---

## Requirements

- **Python** >= 3.9
- **OS** - Windows / macOS / Linux
- **RAM** - Minimum 4GB (8GB recommended)
- **GPU** - Optional (CUDA NVIDIA GPU speeds up AI training 5-10x)
- **Internet** - Dashboard UI works offline; needed only for `pip install` and MOABB dataset downloads

---

## License

This project is for research and educational purposes.

---

## Author

**Nitay** - [GitHub: Nitay2004](https://github.com/Nitay2004)

---

## Paper-Aligned UDA Extension (`uda_cross_subject/`)

A separate, self-contained framework implements the **Unsupervised Domain
Adaptation** study from the reference paper: source-only, CORAL, MMD and DANN
under a Leave-One-Subject-Out protocol, with unlabelled target adaptation,
held-out target testing, alignment metrics and target-data availability
analysis. The original pipeline above is unchanged.

```
py -m uda_cross_subject.run_uda --mode synthetic                 # quick check
py -m uda_cross_subject.run_uda --mode dataset --dataset bci2a --subjects 1 2 3
py -m uda_cross_subject.run_uda --mode dataset --dataset all --subjects 1 2 3  # every dataset
```

Full documentation: [`uda_cross_subject/README.md`](uda_cross_subject/README.md)
