# Rhythm-guided detection of conducted and non-conducted P waves

| File | Content |
|---|---|
| `code/networks.py` | Preprocessing, network and mean class probabilities (Sections 2.2 and 2.3) |
| `networks/*.npz` | Weights of the ten trained networks: five folds with QRS-independent training, five with combined training |
| `code/rhythm_guided_decision.py` | Evidence, atrial-clock decoder, rhythm check, two-level decision and conduction rule (equations 2-7) |
| `code/evaluate.py` | Recomputes the main results (Table 4) from the files in `data` |
| `data/consensus_first_reading.json` | Reference of the main test: consensus P waves of the 81 recordings with type, source and database code |
| `data/consensus_second_reading.json` | Consensus of the second reading, made without rhythm guidance |
| `data/reader_marks_first_reading.json`, `data/reader_marks_second_reading.json` | Marks of the five readers in each reading |
| `data/reading_protocol_first.txt`, `data/reading_protocol_second.txt` | Instructions given to the readers |
| `data/cardiologist_readings.json` | Recording-level diagnosis and marked P waves of the cardiologist for 60 recordings of PTB-XL and Chapman-Ningbo |
| `data/detections.json` | P waves of every method in the 81 recordings |
| `data/settings.json` | Decision levels and numbers of agreeing leads |
| `data/example_recording.npz` | Mean network probabilities and ECG of one test recording |
| `evaluation_plan.md` | Rules and criteria of the test, fixed before the test, and the analyses added later |

Times are in seconds from the start of the recording (first 10 s). Types: `conducted`, `non-conducted`, `uncertain`.

`python code/evaluate.py first` gives the main test, `python code/evaluate.py second` the result on the second reading (Python 3.10 or later, NumPy, SciPy; PyTorch for the networks). From an ECG to the P waves:

```python
from networks import load_networks, preprocess, probabilities
from rhythm_guided_decision import analyse
result = analyse(probabilities(preprocess(ecg_mV, fs), load_networks()))   # ecg_mV: 12 leads x samples, I II III aVR aVL aVF V1-V6
```

This chain gives the P waves in `data/detections.json` (method `proposed`) for all 81 test recordings. Decision example without PyTorch:

```python
import numpy as np
from rhythm_guided_decision import analyse
d = np.load("data/example_recording.npz")
result = analyse(d["probabilities"])
print(result["p"] / 250, result["conduction"], result["alarm"])
```

The ECG recordings are available from PhysioNet under their own licences. Training code of the networks: https://github.com/A3301/qrs-independent-p-wave-augmentation.

Licences: code (`code/`) MIT, see `LICENSE`; network weights, labels and results (`networks/`, `data/`) CC BY 4.0.
