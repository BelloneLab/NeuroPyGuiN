<div align="center">

<img src="./neuropyguin/assets/neuropyguin-logo-animated.svg" alt="NeuroPyGuiN" width="720">

# NeuroPyGuiN

### Your Neuropixels pipeline, minus the terminal gymnastics.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![GUI](https://img.shields.io/badge/GUI-PySide6-41cd52)
![Spike%20sorting](https://img.shields.io/badge/Spike%20sorting-Kilosort4-orange)
![Curation](https://img.shields.io/badge/Curation-Bombcell%20%2B%20phy-8a2be2)
![Histology](https://img.shields.io/badge/Histology-Allen%20CCF%20%2B%20IBL-e91e63)



</div>

---

Neuropixels data is glorious. It is also a small mountain of binary files, config
flags, command-line tools, and "wait, which script do I run again?". NeuroPyGuiN
puts the whole journey behind a clean, clickable desktop app: drop in your
recordings, press buttons, watch progress bars, and end up with sorted, curated,
quality-checked, plotted, and **brain-localized** units. No raw flag-typing required.

It is one window with four friendly tabs that follow the natural flow of a
project:

> ### Preprocess and sort  ➜  Curate  ➜  Explore  ➜  Localize

## Analysis workspace update

Post Processing now includes a **Population** workspace for PCA, factor analysis,
NEMBA representations, and continuous behavior decoding with held-out time
blocks. Open a curated recording, choose units and an interval, then analyze.
A behavior CSV can provide speed, position or another continuous variable on the
same recording clock. [Setup, assumptions and exports](docs/POPULATION_ANALYSIS.md).

Use **Ctrl+K** to find actions and analysis pages. The refreshed unit inspector,
compact analysis navigation, collapsible settings and background PSTH/network
jobs keep the figures central. **Export figure bundle** writes PDF, editable SVG,
600 dpi PNG, available plotted data and settings, with 89/183 mm paper presets.
Exported figures use white backgrounds independently of the application theme.

Curation now separates **Recordings + Phy**, **Quality review**, **SLAy merges** and **Activity**.
It preserves batch selections and prevents old labels from following a recording
switch. Preprocessing protects active queues and retains failed recordings for
retry. [Audit findings, benchmarks and validation](docs/WORKSPACE_AUDIT.md).

## ✨ Take the tour

### 1. Preprocessing: build a queue, press go

Drag your SpikeGLX `.bin` files or Open Ephys recordings in (or scan a folder),
pick your steps, and let the queue run CatGT, Kilosort4, quality metrics, and
friends while you get a coffee. Recorded the same neurons across several sessions? Select them, hit
**Concatenate selected**, and sort them together so units keep the same identity
across days.

**Steps are cards you can reorder.** *Settings > Pipeline steps* shows one card per
step: tick it to run it, drag it by its handle to change when it runs (the arrows, or
Alt+Up / Alt+Down, do the same from the keyboard; Esc cancels a drag), and click its gear
for that step's settings. A drop the rules forbid turns the card red, says why, and
leaves it at the closest allowed place. CatGT, Kilosort and Kilosort
postprocessing are locked at the top (a padlock says why), because every later step
reads the files they write. The rest can run in any order, with one rule: Noise
Templates must come before SLAy, since it looks templates up by cluster id and SLAy
merges create new ids. You may put SLAy before the metrics and py_bombcell so they
describe the merged units. Quality Metrics and py_bombcell have run that way on synthetic
data, but Mean Waveforms has not yet run end to end after a merge, so check its output
on your first real run. The order is saved with your settings and used by
`preprocess run` too (`--step-order slay,pybombcell`; `preprocess steps` lists which
steps can move). The py_bombcell gear edits the same thresholds as the Curation tab,
and the pipeline step now uses them.


![Preprocessing tab](./neuropyguin/assets/screenshots/01_preprocessing.png)



![Preprocessing queue](./neuropyguin/assets/screenshots/01_preprocessing_queue.png)

### 2. Curation: judge your units, fast

Launch phy for manual curation, or let **Bombcell** do the heavy lifting:
tune thresholds with a live preview of how many units pass, eyeball the metric
histograms, and label good / noise / MUA in a couple of clicks. Sorted a
concatenated recording? One button splits the result back into per-session
spike trains, with each session's events attached. **SLAy** proposes merges for
units the sorter split in two, with a card per proposal and one-click apply or undo.


![Curation unit labels](./neuropyguin/assets/screenshots/04_curation_units.png)

### 3. Post Processing: see your neurons do their thing

Load a curated dataset and the figures build themselves, in the clean
[NeuroPyxels](https://github.com/m-beau/NeuroPyxels) style. A prominent unit list
on the left, a collapsible settings panel on the right (one discrete arrow hides
it so the figures go full-width), and seven analyses:

- **Unit Basics** -  mean waveform, auto-correlogram, log-ISI with the violation %, plus amplitude and
  firing rate over the whole session.
- **Raw Explorer** - stacked, filtered multichannel traces around the unit's peak
  channel with its spikes overlaid (npyx `plot_raw_units` style).
- **Correlogram** - ACG/CCG grid.
- **Condition PSTH**.
- **Network** - correlation matrix, connection matrix.
- **Advanced** - a curated set oftools (3D ACG/CCG, Stark-Abeles monosynaptic significance, STTC, cross-ISI).
- **Cell Types** - automatic cell-type classification (see below).

Filter to good units only, **export all good-unit waveform+ACG cards to a single
PDF (and per-unit PNGs)** with one button, or export everything to a tidy HDF5.

![Post Processing tab](./neuropyguin/assets/screenshots/03_postprocessing.png)

### Cell-type classification (C4 and Bombcell)

The **Cell Types** panel runs automatic cell-type classifiers and writes the
results to a CSV plus a phy-compatible TSV (`cluster_*_cell_type.tsv`), with
NeuroPyxels-style figures:

- **C4** ([Beau et al.](https://github.com/m-beau/NeuroPyxels)) - a
  Laplace-calibrated CNN ensemble that predicts **cerebellar** cell types
  (GoC, MLI, MFB, PkC_ss, PkC_cs) from each unit's 3D autocorrelogram + waveform,
  with per-class probabilities and a confidence. It is *cerebellum-trained*, so on
  other regions the labels are indicative cell-type shapes rather than ground truth.
- **Bombcell** ([Fabre et al.](https://github.com/Julie-Fabre/bombcell)) -
  threshold-based, **region-specific** classification (cortex: wide- vs
  narrow-spiking; striatum: MSN / FSI / TAN / UIN) from waveform duration,
  post-spike suppression, proportion of long ISIs and firing rate, mirroring the
  MATLAB `classifyCells`.

**C4 runs in its own isolated environment.** C4's `laplace` dependency needs
`torch >= 2.6`, which is incompatible with the main app env's CUDA `torch 2.5.1`
(Kilosort). So, exactly like phy and the IBL GUI, C4 runs in a separate
`npyx_c4` conda env via subprocess and the main env is never touched. To set it up
once:

```bash
conda create -n npyx_c4 python=3.10 -y
conda run -n npyx_c4 python -m pip install "npyx[c4]"
# Two post-install pins are required:
conda run -n npyx_c4 python -m pip install "setuptools<80" "scikit-learn<1.6"
```

The pretrained ensemble (~2.7 GB) downloads to `~/.npyx_c4_resources` on first use.
Point the app at a non-default interpreter with the `NPYX_C4_PYTHON` environment
variable. Never `pip install laplace-torch` into the main app env: it can replace
the CUDA-enabled PyTorch build and break Kilosort. If that happens, rebuilding
the main environment from the appropriate platform file is the safest repair.

### 4. Histology: put every channel on the map 🧠

The newest tab answers the question every Neuropixels paper needs: *where was the
probe?* It reimplements the
[AP_histology](https://github.com/petersaj/AP_histology) workflow natively in
Python (no MATLAB), wraps it in a renewed, unified GUI, and can optionally hand
off to the [IBL](https://github.com/int-brain-lab/iblapps) ephys-alignment GUI for
electrophysiology-guided refinement. Walk it left to right and you go from a
slide scan to a per-channel brain-region map.

## 🧠 Find your neurons in the brain

A seven-stage rail walks you through localization, each step writing the same
files the original tools use, so everything stays interoperable.

![Histology setup](./neuropyguin/assets/screenshots/05_histology_setup.png)

**Match each slice to the Allen CCF.** Dial in the coronal plane with an AP slider
plus gentle tilts, flip between template, annotation, and overlay views, and the
matched atlas plane appears next to your histology.

![Match atlas slices](./neuropyguin/assets/screenshots/06_histology_match.png)

**Trace the probe, read the regions.** Click the two ends of each shank on every
slice it crosses. NeuroPyGuiN lifts the track into CCF space, fits the trajectory,
and paints the regions it passes through, depth by depth, just like the classic
AP_histology figure.

![Trace probe tracks](./neuropyguin/assets/screenshots/07_histology_trace.png)

**Get the per-channel map.** One click turns the traced tracks into
`channel_locations_all_shanks.json`: every channel, its depth, and its brain
region. The AP_histology path alone is enough to produce this.

![Per-channel region map](./neuropyguin/assets/screenshots/08_histology_channels.png)

**Refine with electrophysiology (optional).** Prefer to nudge the alignment using
real ephys features? One button launches the unmodified IBL ephys-alignment GUI on
your session. Save there, regenerate the channel map, done.

![IBL refine page](./neuropyguin/assets/screenshots/09_ibl_alignment.png)

Outputs along the way: `histology_ccf.mat`, `atlas2histology_tform.mat`,
`probe_ccf.mat` (+ friendly `.csv` versions), `xyz_picks_shankN.json`, and the
final `channel_locations_all_shanks.json`. The MAT/JSON files are byte-compatible
with the original toolchain.

## Why you might like it

- **Zero terminal drama.** The whole pipeline is point-and-click, with live logs and progress so you always know what is happening.
- **Sort across sessions.** Fuse multiple recordings into one, sort them jointly, then split the spikes back per session. Same neuron, same ID, every day.
- **Curation that respects your time.** Bombcell metrics and labels, live threshold previews, and a one-click jump into phy.
- **Plots on tap.** Post-processing figures refresh automatically as you change settings. No "compute" button hunting.
- **Anatomy, finally easy.** AP_histology and IBL alignment, reimagined as one elegant tab, with the per-channel region map a click away.
- **Looks good doing it.** Light and dark themes across every view. Buttons and cards are shaded as if lit from above,
  and the penguin is alive: it wears a recording headset, spikes travel out of both ear cups, it breathes,
  blinks, and yawns when loading takes long (*View > Animate logo* turns the motion off). The loading screen
  animates while the app starts and goes behind other windows when you click them.

## 🚀 Installation

### Easy install (recommended)

The installer downloads Python and Git for you, installs the scientific packages,
and creates **NeuroPyGuiN** and **Update NeuroPyGuiN** shortcuts on your desktop
and in the applications menu (Start menu on Windows). Existing Conda installations
are left alone. The app remains a normal GitHub checkout.

| Platform | Install |
| --- | --- |
| **Windows 10/11, x64** | [Download Install-NeuroPyGuiN.bat](https://raw.githubusercontent.com/BelloneLab/NeuroPyGuiN/main/Install-NeuroPyGuiN.bat) (save the link as a `.bat` file), then double-click it. |
| **Linux, x86_64** | Save [Install-NeuroPyGuiN.desktop](https://raw.githubusercontent.com/BelloneLab/NeuroPyGuiN/main/Install-NeuroPyGuiN.desktop) to your Desktop, right-click **Allow Launching** (or mark executable), then open it. Alternatively, download [Install-NeuroPyGuiN.sh](https://raw.githubusercontent.com/BelloneLab/NeuroPyGuiN/main/Install-NeuroPyGuiN.sh) and run `bash ~/Downloads/Install-NeuroPyGuiN.sh`. |

Already cloned the repository? Double-click `Install-NeuroPyGuiN.bat` on Windows,
or run `bash Install-NeuroPyGuiN.sh` on Linux. This uses your existing checkout.
The first installation downloads several GB of scientific and CUDA dependencies.
Keep the installer window open until it reports **Ready**.

To update, close the app and use **Update NeuroPyGuiN**. It pulls `origin/main`
with `--ff-only`, refreshes dependencies, and recreates shortcuts. It stops if
tracked files have local edits or Git cannot fast-forward. Re-run the original
installer without the update option to repair dependencies at the current revision.

[Installer options, locations, shortcuts, and troubleshooting](install/README.md)

### Classic GitHub and Conda installation

NeuroPyGuiN has a separate Conda environment file for each supported operating
system: [`environment-windows.yml`](./environment-windows.yml) and
[`environment-linux.yml`](./environment-linux.yml). Both install Python 3.10,
the GUI, Kilosort 4 with CUDA-enabled PyTorch, the scientific stack, phy, and the
histology dependencies. Use the file that matches the machine on which the app
will run. Do not use the Windows file from WSL or the Linux file from Windows.

#### Windows 10 or 11

Requirements: 64-bit Windows, an NVIDIA GPU with a driver compatible with CUDA
12.6, and [Miniconda](https://docs.conda.io/projects/miniconda/en/latest/) or
Anaconda. Open **Anaconda Prompt**, change to the cloned repository, and run:

```powershell
conda env create -f environment-windows.yml
conda activate neuropyguin
python main.py
```

The Windows environment uses Windows builds of CatGT, TPrime, and C_Waves. Their
installer may also require the Microsoft Visual C++ Redistributable.

#### Linux x86_64

Requirements: 64-bit Linux, an NVIDIA GPU with a driver compatible with CUDA
12.6, and Miniconda or Anaconda. The PySide6 GUI also needs the following system
libraries on Ubuntu or Debian:

```bash
sudo apt update
sudo apt install libxcb-cursor0 libxcb-icccm4 libxcb-keysyms1 \
  libxcb-shape0 libxcb-xinerama0 libxkbcommon-x11-0
```

Then create the Linux environment and launch the app:

```bash
git clone https://github.com/BelloneLab/NeuroPyGuiN.git
cd NeuroPyGuiN
conda env create -f environment-linux.yml
conda activate neuropyguin
python main.py
```

The Linux environment uses native Linux builds of CatGT, TPrime, and C_Waves.
WSL is not a tested or supported GUI configuration.

#### Update or rebuild the environment

Close the app and pull the current source from inside your checkout:

```bash
git pull --ff-only origin main
```

Then update dependencies using the matching file for your operating system:

```powershell
# Windows, in Anaconda Prompt
conda env update -n neuropyguin -f environment-windows.yml --prune
conda deactivate
conda activate neuropyguin
```

```bash
# Linux
conda env update -n neuropyguin -f environment-linux.yml --prune
conda deactivate
conda activate neuropyguin
```

For a clean rebuild, remove the environment and repeat the appropriate creation
command above:

```bash
conda deactivate
conda env remove -n neuropyguin
```

`ecephys_spike_sorting`, `py_bombcell`, and `npyx` are bundled in the repository,
so there is nothing else to clone.

**On the very first launch a self-check runs automatically** and reports anything
missing: Python packages, the CUDA device, the bundled toolboxes, the Allen
atlas, and the external SpikeGLX tools. Every row carries a copy-pasteable fix.
Re-open it any time with **Help > Run Diagnostics** (`Ctrl+Shift+D`), or from a
terminal:

```bash
python main.py doctor             # prints the report, exits non-zero if broken
python main.py doctor --json      # same check, machine-readable
```

> **GPU:** Both environment files install `torch==2.8.0+cu126` and
> `torchvision==0.23.0+cu126` from the official PyTorch index, plus CuPy for
> filtering and whitening. The NVIDIA driver must support CUDA 12.6. Installing
> `torch` from plain PyPI afterward may replace this build with a CPU-only or
> incompatible wheel.

### Light up the Histology tab

The atlas matching and tracing need the Allen Mouse Brain CCF 10um volumes.
If they are missing, click **Download atlas** on the Histology > Setup page (or accept
the prompt when a histology step needs them). It fetches the three required files
(about 4.8 GB, resumable, size-checked) from **https://osf.io/fv7ed/** into the *Atlas
folder*, falling back to `~/.neuropyguin/allen_atlas_path`. Already have the files? Point
*Atlas folder* at that directory (or set `NPG_ATLAS_PATH`). Headless:
`python -c "from neuropyguin.histology.atlas import download_atlas; download_atlas()"`. The channel map and the optional IBL GUI use the IBL stack
(`ibllib`, `iblatlas`, `SimpleITK`), which the environment files already install.

### Preprocessing tools

Open **Preprocessing > Settings > Tool and outputs** and click **Install missing
tools**. NeuroPyGuiN detects Windows or Linux, downloads the matching official
CatGT, TPrime, and C_Waves packages, configures their launchers, installs
Kilosort4 into the active Python environment, and saves all four paths. The app
also offers this installation automatically at startup when a tool is missing.

A progress window opens while it works: a percentage bar per download (megabytes
received out of total), an indeterminate bar while pip runs, the current step, and
the full installer log. Close it and the installation keeps going in the
background; the button turns into **Show progress** to bring it back.

Once everything is installed the button stays live and reads **Check tools...**.
It opens a review window listing each tool with its status, location, and Kilosort
version, where you can **Re-check** the install, or tick any tool to download and
verify it again. A reinstall of Kilosort uses `pip --no-deps`, so refreshing it can
never pull a different PyTorch over your CUDA build.

The native SpikeGLX tools currently publish prebuilt packages for Windows and
Linux, not macOS. The automatic installer refuses unsupported platforms instead
of downloading an incompatible executable.

For manual installation or auditing, these are the exact upstream sources used
by the app:

| Tool | Windows package | Linux package | Source |
|---|---|---|---|
| CatGT | [Download ZIP](https://billkarsh.github.io/SpikeGLX/Support/CatGTWinApp.zip) | [Download ZIP](https://billkarsh.github.io/SpikeGLX/Support/CatGTLnxApp.zip) | [billkarsh/CatGT](https://github.com/billkarsh/CatGT) |
| TPrime | [Download ZIP](https://billkarsh.github.io/SpikeGLX/Support/TPrimeWinApp.zip) | [Download ZIP](https://billkarsh.github.io/SpikeGLX/Support/TPrimeLnxApp.zip) | [billkarsh/TPrime](https://github.com/billkarsh/TPrime) |
| C_Waves | [Download ZIP](https://billkarsh.github.io/SpikeGLX/Support/C_WavesWinApp.zip) | [Download ZIP](https://billkarsh.github.io/SpikeGLX/Support/C_WavesLnxApp.zip) | [billkarsh/C_Waves](https://github.com/billkarsh/C_Waves) |
| Kilosort4 | Python package | Python package | [MouseLand/Kilosort](https://github.com/MouseLand/Kilosort) |

All native downloads come from the official [SpikeGLX download
page](https://billkarsh.github.io/SpikeGLX/). Kilosort4 is installed into the
same Python environment that runs NeuroPyGuiN. The automatic installer uses
`--no-deps` when Kilosort is reinstalled so it cannot replace the CUDA-enabled
PyTorch version declared by the platform environment file.

If you built the environment from `environment-windows.yml` or
`environment-linux.yml`, Kilosort 4 and its CUDA PyTorch are already installed,
so the installer skips that step and only fetches the three native binaries.

<details>
<summary>Full dependency list</summary>

The complete dependency lists live in
[`environment-windows.yml`](./environment-windows.yml) and
[`environment-linux.yml`](./environment-linux.yml). They include the GUI,
scientific stack, CUDA packages, Kilosort, curation, post-processing, and
histology dependencies. PySide6 is installed by conda so its Shiboken runtime
stays under the same package manager; pip must not be used to replace either
package. Both environments target Python 3.10 and are the recommended path for
rebuilding or packaging the app.

</details>

## Good to know

- Preprocessing accepts SpikeGLX AP files (`*.imecX.ap.bin`) **and Open Ephys GUI recordings**
  (binary format, GUI 0.5.x and 0.6+/1.x, Neuropix-PXI or OneBox). See *Open Ephys recordings* below.
- **Output layout is your choice** (Preprocessing > Settings > Tool and outputs). Mirroring the
  rawData tree is still the default and stays the best option for batches, but you can also send
  every run to its own folder under the Output root, or write straight into the Output root you
  picked, with no extra levels. The panel previews the exact folder the first queued run will use,
  and concatenated runs follow the same choice.
- Quality labels are read from `bombcell_labels.csv` first, then `cluster_group.tsv`.
- The Histology tab works without the IBL stack (AP_histology path is self-sufficient); the IBL GUI is optional refinement.
- `probe_ccf.mat` is read by the IBL prep scripts, and the generated `channel_locations_all_shanks.json` reproduces the IBL GUI output exactly.
- Settings, recents, and window layout are remembered between sessions.
- Cell-type classification: **C4** (cerebellar) runs in a separate `npyx_c4` env via subprocess; **Bombcell** (cortex/striatum) runs in the main env. Both write `cell_types_*.csv` and a phy-compatible `cluster_*_cell_type.tsv` into the dataset folder.
- "Export waveforms" writes a single `good_units_waveform_acg.pdf` plus per-unit PNGs for every good unit.

## 🔌 Open Ephys recordings

Drop a session folder, a `Record Node` folder, a `structure.oebin`, or a
`continuous.dat` into the queue (or point `neuropyguin preprocess run` at it).
Every Neuropixels AP stream is **staged** under the Output root as a
SpikeGLX-named run, so the whole pipeline treats it like any SpikeGLX recording:

```
<Output root>/<session>/<session>_e1r1_g0/<session>_e1r1_g0_imec0/
    <session>_e1r1_g0_t0.imec0.ap.bin    hard link to continuous.dat (no copy)
    <session>_e1r1_g0_t0.imec0.ap.meta   synthesized SpikeGLX meta
    <session>_e1r1_g0_t0.imec0.lf.bin    LFP stream, when recorded separately (NP1)
    openephys_events.csv                 every TTL edge, in seconds on the AP clock
    openephys_source.json                provenance (sources, geometry, link mode, warnings)
```

- **Geometry** comes from the probe's `ELECTRODE_XPOS/YPOS` in `settings.xml`
  (multi-shank aware). If those are missing, the default bank-0 layout is used and
  the log warns you, because drift correction and depths depend on it.
- **Amplitudes stay in true µV**: the meta's gain fields are solved so ecephys and
  BombCell recover Open Ephys' `bit_volts` (0.195 µV/bit) exactly. C_Waves uses
  built-in SpikeGLX gains, so the Mean Waveforms step measures C_Waves' actual
  µV-per-count on the largest units and rescales its output when it disagrees
  with the meta by more than 2% (a no-op for SpikeGLX data).
- **CatGT filters and common-average-references** the data as usual, which matters
  for wideband NP2 data. Two CatGT features are switched off for Open Ephys runs:
  the event extractors (Open Ephys has no SYNC channel or nidq stream) and `-gfix`
  (its mV thresholds use CatGT's built-in SpikeGLX gains, so on Open Ephys' finer
  0.195 µV/bit counts it would blank real spikes). **TPrime is skipped**: `openephys_events.csv` already maps every TTL
  edge onto the AP sample clock using the synchronized `timestamps.npy` (linear
  drift correction, like TPrime), so you can load it straight into Post Processing.
- Run names are `<session>_e<experiment>r<recording>`, probe index from `ProbeA`→`imec0`.
  Hard links need the Output root on the same drive as the raw data; otherwise a
  symlink (Linux) or a full copy is made, and the log says which.
- Non-Neuropixels streams (e.g. the Intan acquisition board) are listed as skipped.

## 🔀 SLAy: find units that were split in two

Spike sorters sometimes give one neuron two (or more) cluster ids. **SLAy**
([Koukuntla et al., 2025](https://www.biorxiv.org/content/10.1101/2025.06.20.660590v1))
looks for these pairs with three numbers: how similar the waveforms are (a small
autoencoder trained on your recording, or plain template distance), whether the two
units fire together like one cell (cross-correlogram structure), and whether
joining them would break the refractory period. NeuroPyGuiN runs it in three places:

- **Curation > SLAy merges**: set up the environment, tune the settings, run it on the
  selected folders, then review the proposed merge groups next to their waveform
  and cross-correlogram cards. Tick the groups you trust and press *Apply*, or open
  the folder in phy instead.
- **Preprocessing > Settings > Pipeline steps > SLAy auto-merge**: an optional step
  (off by default) that runs last unless you move its card; its gear opens the
  settings shared with the Curation page. Put it before Mean Waveforms, Quality Metrics
  and py_bombcell to compute those on the merged units (Noise Templates must stay
  before it). A dtype-only rewrite of `spike_clusters.npy` by Mean Waveforms does not
  block *Undo*.
  If the `slay` environment is missing when the queue starts, the window asks whether
  to run the queue without SLAy instead of failing halfway.
- **The terminal**: `curate slay`, `slay-apply`, `slay-undo`, `slay-summary`,
  `slay-settings`, `slay-setup`, and `--with slay` (plus `--slay-param name=value`)
  on `preprocess run` (`--step-order` moves it). SLAy is opt-in: `--steps all` leaves
  it out, so add it with `--with slay`. With SLAy on and no environment, `preprocess run` stops before
  touching any data and says why.

**It runs in its own environment.** SLAy needs Python 3.11, SpikeInterface 0.106
and a recent PyTorch, which would clash with the app's own packages. One click on
*Curation > SLAy merges > Set up environment* (or `python main.py curate slay-setup`)
creates a `slay` env with conda or the installer's micromamba, using the CUDA 12.8
PyTorch build (RTX 20xx to 50xx; choose CUDA 12.6 for GTX 10xx, or CPU). By hand:

```bash
conda create -n slay -c conda-forge python=3.11 -y
conda run -n slay python -m pip install "torch>=2.9" --index-url https://download.pytorch.org/whl/cu128
conda run -n slay python -m pip install slay==0.1.0b1
```

The app finds `envs/slay` automatically; set `NPG_SLAY_PYTHON` (or *Choose Python...*)
for any other location.

**Suggest first, apply when you trust it.** The default only writes proposals into
`<ks folder>/slay/`: `slay_merge_groups.csv`, `slay_candidate_pairs.csv` (every pair
with its scores), `slay_units.csv`, a summary figure and the merge cards (PDF, PNG,
SVG), plus a `slay_group` column that phy shows next to each cluster. *Apply*
behaves like a phy merge: each group gets a new cluster id in `spike_clusters.npy`,
`cluster_group.tsv` follows, and spikes of the merged unit that sit closer than
5/30 ms to each other (double detections) move to a separate noise cluster instead
of being deleted. The original files are backed up to `slay/backup_before_apply`
first, *Undo* restores them, and py_bombcell is recomputed so its labels match the
new ids. Nothing else is modified: `spike_times.npy`, templates and the binary stay
as they are. SLAy reads the binary through an in-memory copy that is band-passed
and median-referenced only when nothing says the file is already filtered (a CatGT
run with `-apfilter`, or `hp_filtered = True` in `params.py`).

**What it cannot do.** SLAy decides from waveforms *and* from spikes that overlap in
time. A neuron that the sorter split because the probe drifted (one id before the
drift, another after) has no overlapping spikes, so its cross-correlogram is empty
and SLAy will not merge it, however similar the waveforms are. Review those in phy.
SLAy also follows its authors' advice to leave noise and MUA units out, so run
py_bombcell first for the best result.

**How well it works on known answers.** `tools/slay_benchmark.py` builds three 180 s
Neuropixels-like recordings with 24 known neurons each (SpikeInterface generator,
6 µV noise), then splits 5 of them on purpose: 3 at random (each spike goes to one
of two ids) and 2 at a time point (a drift-like split, no overlap in time). It runs
the pipeline without SLAy and with three SLAy variants, and scores every proposal
against the truth. All numbers and the figure are in
[docs/benchmarks/slay](docs/benchmarks/slay/) (`benchmark_runs.csv`,
`benchmark_summary.csv`, `benchmark_stats.csv`, `benchmark_missed_splits.csv`,
`benchmark_figure.pdf/png/svg`).

| Method | Random splits found | Drift-like splits found | False merges | Time per run |
|---|---|---|---|---|
| No SLAy | 0/9 | 0/6 | 0 | 0 s |
| SLAy, L2, manual parameters | 8/9 (95 % CI 0.57 to 0.98) | 0/6 | 0 | 95 s |
| SLAy, L2, automatic parameters | 8/9 (0.57 to 0.98) | 0/6 | 0 | 114 s |
| SLAy, autoencoder, automatic | 8/9 (0.57 to 0.98) | 0/6 | 0 | 135 s |

![SLAy benchmark](docs/benchmarks/slay/benchmark_figure.png)

Every proposed pair was correct (8/8, precision 1.00, 95 % CI 0.68 to 1.00). The
random split all three variants missed is an artifact of the generator: its two
halves are 2 to 3 µV tall (under the noise, while the median unit is 69 µV) and
their peak channels sit 320 µm apart, so no waveform method could call them one cell.
The drift-like splits had waveform similarity 0.95 to 0.99 and were still rejected,
because their cross-correlogram is empty (random vs drift-like recall, Fisher exact
test, p = 0.0014 for each variant). Two honest limits: synthetic units do not burst,
change amplitude or overlap the way real ones do, so treat these numbers as an upper
bound; and 3 recordings give wide intervals. Run it on your own setup with
`python tools/slay_benchmark.py --out D:/slay_benchmark_runs` (about 1.5 GB of
generated data, which you can delete afterwards).

## ⌨️ Drive it from the terminal

Every workflow in the window is also a command. Launching with no arguments still
opens the GUI, so nothing about the existing habit changes:

```bash
python main.py                    # the graphical app, exactly as before
python main.py <group> <command>  # the same work, headless
python -m neuropyguin <group> ... # equivalent, from anywhere on the PYTHONPATH
```

The command groups mirror the tabs:

| Group | Covers | Examples |
| --- | --- | --- |
| `preprocess` | Preprocessing tab | `discover`, `validate`, `runs`, `plan`, `run`, `concat`, `split`, `build-catgt`, `build-tprime`, `steps`, `show-config` |
| `curate` | Curation tab | `phy`, `bombcell`, `bombcell-gui`, `labels`, `label`, `thresholds`, `sync-phy`, `figures`, `slay`, `slay-apply`, `slay-undo`, `slay-summary`, `slay-settings`, `slay-setup` |
| `postproc` | Post Processing tab | `info`, `units`, `export-units`, `export-figures`, `psth`, `correlogram`, `npyx`, `network`, `c4`, `celltype`, `figure`, `events` |
| `histology` | Histology tab | `status`, `prep`, `match`, `build-ccf`, `align`, `export`, `alf`, `xyz`, `channels`, `pipeline`, `propose`, `finalize`, `gui`, `atlas-info` |
| `doctor` / `tools` / `config` | Help menu, installer, Settings | `doctor`, `tools list`, `tools install`, `config get/set/export/import` |

A typical batch, start to finish:

```bash
# See what is there, and where a run would be written, before committing to it
python main.py preprocess discover D:/rawData/mouse01
python main.py preprocess plan     D:/rawData/mouse01 --output-root I:/processedData

# Sort it. Stage selection, CatGT flags and tool paths default to whatever the
# GUI is configured with, so usually only the input needs naming.
python main.py preprocess run D:/rawData/mouse01 --steps catgt,kilosort,quality_metrics

# Quality metrics, labels, oversplit units, and phy
python main.py curate bombcell I:/processedData/mouse01/day1/spike_sorting/imec0_ks4
python main.py curate slay     I:/processedData/mouse01/day1/spike_sorting/imec0_ks4
python main.py curate phy      I:/processedData/mouse01/day1/spike_sorting/imec0_ks4

# Analyse and export
python main.py postproc info         .../imec0_ks4
python main.py postproc export-units .../imec0_ks4 --good-only -o units.h5
python main.py postproc psth         .../imec0_ks4 --events reward=events.csv --figure

# Histology, from raw slides to a channel map
python main.py histology prep     D:/histology/raw -o D:/histology/mouse01
python main.py histology match    D:/histology/mouse01 --sequential
python main.py histology build-ccf D:/histology/mouse01
python main.py histology align    D:/histology/mouse01
python main.py histology pipeline D:/histology/mouse01 --extract --ks .../imec0_ks4
```

Notes that matter when scripting:

- **Settings are shared with the GUI.** The CLI reads the same store, so tool
  paths, CatGT strings, output layout and the enabled stages carry over. Pass
  `--no-saved-settings` for a reproducible run from built-in defaults, and
  `--config run.json` (written by `preprocess show-config --save-config`) to pin
  a configuration exactly.
- **`--json` makes stdout machine-readable.** Progress moves to stderr, so
  `python main.py --json postproc info ... | jq .n_units` works.
- **Exit codes are meaningful.** `0` success, `1` the work ran but something
  failed (a failed sorting job, a blocking diagnostic, an invalid recording),
  `2` a usage or runtime error, `130` interrupted.
- **`preprocess run` is the same code the GUI runs**, executed synchronously on
  the calling thread, so logs and results are identical to the window's.
- Interactive-only steps (drawing probe tracks, nudging alignment control
  points) stay in the GUI; the CLI covers every automatic path around them.

Run `python main.py <group> --help` for a group's commands and
`python main.py <group> <command> --help` for its options.

## Standing on the shoulders of giants

NeuroPyGuiN is a friendly front-end. The real science is done by the tools
below. If you use this app in a publication, please cite the ones you used.

### ecephys_spike_sorting (Allen Institute)

The spike-sorting pipeline (CatGT, Kilosort, TPrime, quality metrics, etc.) is
built on `ecephys_spike_sorting`, developed by the Allen Institute for Brain
Science for the Allen Brain Observatory. Per the
[Allen Institute citation policy](https://alleninstitute.org/legal/citation-policy),
cite both the software and its primary publication:

- Allen Institute for Brain Science (2019). *ecephys_spike_sorting* [software]. Available from https://github.com/AllenInstitute/ecephys_spike_sorting
- Siegle, J. H., Jia, X., Durand, S., et al. (2021). Survey of spiking in the mouse visual system reveals functional hierarchy. *Nature*, 592, 86-92. https://doi.org/10.1038/s41586-020-03171-x

> © 2019 Allen Institute for Brain Science. Used under the Allen Institute Terms of Use.

The version bundled here is the SpikeGLX/CatGT/TPrime/Kilosort4 fork maintained
by Jennifer Colonell (https://github.com/jenniferColonell/ecephys_spike_sorting),
which adapts the Allen Institute pipeline; please acknowledge it as well.

### NeuroPyxels / npyx (M. Beau et al.)

Loading, processing, and plotting of Neuropixels data uses NeuroPyxels:

- Beau, M., D'Agostino, F., Lajko, A., Martínez, G., Häusser, M., & Kostadinov, D. (2021). *NeuroPyxels: loading, processing and plotting Neuropixels data in Python.* Zenodo. https://doi.org/10.5281/zenodo.5509733

Repository: https://github.com/m-beau/NeuroPyxels

### Bombcell (J. Fabre et al.)

Automated quality metrics and unit classification use Bombcell:

- Fabre, J. M. J., van Beest, E. H., Peters, A. J., Carandini, M., & Harris, K. D. (2023). *Bombcell: automated curation and cell classification of spike-sorted electrophysiology data.* Zenodo. https://doi.org/10.5281/zenodo.8172821

Repository: https://github.com/Julie-Fabre/bombcell

### SLAy (S. Koukuntla et al.)

Detection of oversplit units (Curation > SLAy merges and the optional pipeline step) uses SLAy,
installed separately from PyPI into its own environment (GPL-3.0):

- Koukuntla, S., Deweese, T., Cheng, A., Mildren, R., Lawrence, A., Graves, A., Cullen, K. E., Colonell, J., Harris, T. D., & Charles, A. S. (2025). *SLAy-ing errors in high-density electrophysiology spike sorting.* bioRxiv. https://doi.org/10.1101/2025.06.20.660590

Repository: https://github.com/saikoukunt/SLAy

### AP_histology (P. Shamash, A. Peters et al.)

The Histology tab reimplements the AP_histology probe-localization workflow.
If you use it, please cite/acknowledge the original toolbox:

- Peters, A. J. *AP_histology* [software]. https://github.com/petersaj/AP_histology
- Shamash, P., Carandini, M., Harris, K., & Steinmetz, N. (2018). *A tool for analyzing electrode tracks from slice histology.* bioRxiv. https://doi.org/10.1101/447995

Atlas: Allen Mouse Brain Common Coordinate Framework (CCFv3),
Wang, Q., et al. (2020). *The Allen Mouse Brain Common Coordinate Framework.*
Cell, 181(4), 936-953. https://doi.org/10.1016/j.cell.2020.04.007

### IBL ephys-alignment GUI (International Brain Laboratory)

The optional refinement step launches the unmodified IBL ephys-alignment GUI, and
the channel-region map reuses IBL's `iblatlas` / `ibllib`:

- International Brain Laboratory. *iblapps / atlaselectrophysiology* [software]. https://github.com/int-brain-lab/iblapps
- International Brain Laboratory, et al. (2022). *Reproducibility of in vivo electrophysiological measurements in mice.* bioRxiv. https://doi.org/10.1101/2022.05.09.491042

---

<div align="center">

Made with care in the Bellone Lab for the Neuropixels community.

</div>
