# Offline sleep staging of Portiloop recordings

Automatic sleep staging of a Portiloop recording on a computer, with the models and preprocessing of the "Sleep
staging" pipelines of the Portiloop, and comparison with a PSG recorded the same night.

| File | What it does |
|---|---|
| `stage.ipynb` | A panel, no code to edit: choose a folder and a recording (Portiloop CSV, PSG EDF, or both from the same night, with the expert scoring if there is one) and click RUN. Data checks, time alignment of the two devices, staging (TinySleepNet and NanoSleepNet), sleep measures, agreement with the expert, figures, and CSV files in `results/<recording>/`. The EXPLORE tab shows any epoch of the night (both devices' Fpz − Cz, with the stages), with buttons to jump to the next disagreement with the expert or the next epoch whose timing is not trusted. |
| `align.ipynb` | Step by step, with all the code visible: reading the raw files, lining up the Portiloop with the PSG in time, and the preprocessing of the model's input; step 10 has a slider to look at any epoch. Needs numpy, scipy, pandas, matplotlib, python-dateutil and ipywidgets. |
| `preprocess.ipynb` | Step by step, Portiloop data only: from the raw CSV to the model's input (Fpz - Cz, high-pass, 250 to 100 Hz, clipping, 30-s epochs), with a figure per step, a comparison with the amplitudes of the Sleep-EDF training data, and a check against the Portiloop's own preprocessing. |
| `sleeplab.py` | The code of the panel. |

## Installation

Needs Python (tested with 3.10), git and git-lfs. From the folder of this repository:

```bash
git lfs install && git lfs pull    # the model files are stored with Git LFS
cd examples/sleep_staging
python -m venv .venv               # an environment for these notebooks only
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # about 600 MB to download, 2.8 GB on disk, mostly TensorFlow
jupyter lab                        # then open a notebook from this folder
```

In VS Code, open the `examples/sleep_staging` folder instead of running `jupyter lab`: it finds `.venv` (Select
Kernel → Python Environments).

Run the notebooks on a computer, not on the Portiloop: a night is about 1 GB of CSV. Unlike the Jupyter UI, which
runs on the device in the `portiloop` environment made by `make`, these notebooks only need this repository and the
environment above: `sleeplab.py` imports the Portiloop package from this repository (two folders up), with stand-ins
for the hardware.

## The recordings

- Portiloop: the `<name>_<date>_<time>.csv` of a recording (250 Hz, `raw_ch1` ... `raw_ch8` in µV), with its
  `_metadata.json` and `_leadoff.json` if present. The date and time in the name are in UTC.
- PSG: the EDF file, with Fpz and Cz channels (or Fpz - Cz), and the expert scoring exported by RemLogic
  (`...Events.txt`, 30-s epochs).
- The panel suggests the PSG whose file or folder name has the same participant as the Portiloop recording (`P01` in
  `P01_2026-10-20_02-15-03.csv` and `P01_PSG`) and that starts within 6 h of it. Otherwise choose the PSG yourself.

Staging uses Fpz - Cz only. Which `raw_ch` column holds Fpz and Cz depends on the montage: `raw_ch8` and `raw_ch6`
in the CLAS protocol (from 2026-10-15), `raw_ch1` and `raw_ch2` before. The panel chooses from the date in the file
name; it can be set under Options.

## How the two devices are lined up

The two devices start at different times, and their clocks can drift apart by seconds over a night. Fpz - Cz
of both is band-passed at 0.5-20 Hz; each 5-min Portiloop window is placed where its normalized cross-correlation
with the PSG is highest; a window counts only inside a run of at least 3 consecutive windows whose offsets agree
within 0.5 s. The offsets are interpolated over the night, Portiloop samples are mapped onto the PSG's 30-s epochs,
and only epochs between agreeing windows are compared. `align.ipynb` shows every step.

## Notes

- The models were trained on Sleep-EDF (Fpz - Cz) and stage causally, as on the Portiloop. Treat the stages as
  preliminary.
- Model input: Fpz - Cz minus its first value, 1st-order 0.5 Hz high-pass, 250 Hz to 100 Hz, clipped to ±192 µV,
  30-s epochs (`Preprocessor` in `portiloop/src/custom/sleep_staging.py`).
