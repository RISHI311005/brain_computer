"""
backend/app.py
Flask API for Motor Imagery EEG Channel Selection and Classification.
Supports file upload via POST /api/upload (multipart .mat file).
"""
import os
import io
import tempfile
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200 MB max upload
CORS(app)

# --------------------------------------------------------------------------- #
# Session cache
# --------------------------------------------------------------------------- #
SESSION = {
    "data": None,
    "labels": None,
    "channel_names": None,
    "file_info": None,
    "selected_channels": None,
    "selection_method": None,
    "selection_metrics": None,
    "classification_results": None,
}

DEAP_CHANNEL_NAMES = [
    "Fp1", "AF3", "F3",  "F7",  "FC5", "FC1", "C3",  "T7",
    "CP5", "CP1", "P3",  "P7",  "PO3", "O1",  "Oz",  "Pz",
    "Fp2", "AF4", "Fz",  "F4",  "F8",  "FC6", "FC2", "Cz",
    "C4",  "T8",  "CP6", "CP2", "P4",  "P8",  "PO4", "O2"
]


def reset_session():
    for k in SESSION:
        SESSION[k] = None


def load_deap_mat_bytes(file_bytes: bytes) -> tuple:
    """Parse DEAP .mat bytes and return (data, labels, info)."""
    import scipy.io as sio
    buf = io.BytesIO(file_bytes)
    mat = sio.loadmat(buf)

    data = mat["data"]      # (40, 40, 8064)
    labels = mat["labels"]  # (40, 4) valence/arousal/dominance/liking

    n_trials, n_all_ch, n_samples = data.shape
    n_eeg = min(32, n_all_ch)
    data = data[:, :n_eeg, :]
    binary_labels = (labels[:, 1] > 5).astype(int)

    info = {
        "trials": int(n_trials),
        "channels": int(n_eeg),
        "samples_per_trial": int(n_samples),
        "sampling_rate_hz": 512,
        "label_distribution": {
            "low_arousal": int(np.sum(binary_labels == 0)),
            "high_arousal": int(np.sum(binary_labels == 1)),
        },
        "channel_names": DEAP_CHANNEL_NAMES[:n_eeg],
    }
    return data.astype(np.float32), binary_labels, info


def load_edf_bytes(file_bytes: bytes, filename: str) -> tuple:
    import mne
    import tempfile
    import os
    import numpy as np

    with tempfile.NamedTemporaryFile(suffix=".edf", delete=False) as f:
        f.write(file_bytes)
        f.flush()
        temp_path = f.name
    
    try:
        raw = mne.io.read_raw_edf(temp_path, preload=True, verbose=False)
        try:
            events, event_dict = mne.events_from_annotations(raw, verbose=False)
        except Exception:
            events = []
            
        if len(events) < 4:
            events = mne.make_fixed_length_events(raw, id=1, duration=4.0)
            
        tmax = max(0, 4.0 - (1.0 / raw.info['sfreq']))
        epochs = mne.Epochs(raw, events, tmin=0, tmax=tmax, baseline=None, preload=True, verbose=False)
        data = epochs.get_data()
        
        orig_labels = epochs.events[:, 2]
        uniq_labels = np.unique(orig_labels)
        
        if len(uniq_labels) >= 2:
            val0, val1 = uniq_labels[0], uniq_labels[1]
            binary_labels = np.where(orig_labels == val1, 1, 0)
        else:
            binary_labels = np.array([i % 2 for i in range(len(orig_labels))])
            
        n_trials, n_ch, n_samples = data.shape
        info = {
            "trials": int(n_trials),
            "channels": int(n_ch),
            "samples_per_trial": int(n_samples),
            "sampling_rate_hz": float(raw.info['sfreq']),
            "label_distribution": {
                "class_0": int(np.sum(binary_labels == 0)),
                "class_1": int(np.sum(binary_labels == 1)),
            },
            "channel_names": raw.ch_names,
        }
        return data.astype(np.float32), binary_labels, info
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


# --------------------------------------------------------------------------- #
# UPLOAD ENDPOINT
# --------------------------------------------------------------------------- #

@app.route("/api/upload", methods=["POST"])
def upload_file():
    """
    POST /api/upload  (multipart/form-data, field name: 'file')
    Accepts DEAP .mat files and PhysioNet .edf files. Parses, validates, and stores in session.
    Returns dataset summary.
    """
    if "file" not in request.files:
        return jsonify({"error": "No file field in request. Use field name 'file'."}), 400

    f = request.files["file"]
    if f.filename == "":
        return jsonify({"error": "No file selected."}), 400

    fname = f.filename.lower()
    if not (fname.endswith(".mat") or fname.endswith(".edf")):
        return jsonify({"error": "Only .mat and .edf files are supported."}), 400

    try:
        file_bytes = f.read()
        if fname.endswith(".mat"):
            data, labels, info = load_deap_mat_bytes(file_bytes)
        elif fname.endswith(".edf"):
            data, labels, info = load_edf_bytes(file_bytes, f.filename)
    except KeyError as e:
        return jsonify({"error": f"Missing key in .mat file: {e}. Ensure it is a DEAP subject file (s01.mat … s32.mat)."}), 422
    except Exception as e:
        return jsonify({"error": f"Failed to parse file: {str(e)}"}), 422

    reset_session()
    SESSION["data"] = data
    SESSION["labels"] = labels
    SESSION["channel_names"] = info["channel_names"]
    SESSION["file_info"] = {"filename": f.filename, **info}

    return jsonify({
        "status": "ok",
        "filename": f.filename,
        "dataset_info": info,
    })


# --------------------------------------------------------------------------- #
# CHANNEL SELECTION ENDPOINT
# --------------------------------------------------------------------------- #

@app.route("/api/channel-select", methods=["POST"])
def channel_select():
    if SESSION["data"] is None:
        return jsonify({"error": "No data loaded. Upload a .mat file first."}), 400

    body = request.get_json(force=True)
    method = body.get("method", "correlation").lower()
    n_select = int(body.get("n_select", 8))

    data = SESSION["data"]
    labels = SESSION["labels"]

    try:
        if method == "correlation":
            from backend.channel_selection.correlation import select_channels_correlation
            result = select_channels_correlation(data, labels, n_select=n_select)
        elif method == "anova":
            from backend.channel_selection.anova import select_channels_anova
            result = select_channels_anova(data, labels, n_select=n_select)
        elif method in ("ml", "ml_importance", "ml feature importance"):
            from backend.channel_selection.ml_importance import select_channels_ml_importance
            result = select_channels_ml_importance(data, labels, n_select=n_select)
        elif method in ("csp", "csp_dl", "embedded"):
            from backend.channel_selection.csp_dl import select_channels_csp
            result = select_channels_csp(data, labels, n_select=n_select)
        else:
            return jsonify({"error": f"Unknown method: {method}"}), 400
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

    selected_idx = result["selected_channels"]
    n_ch = data.shape[1]
    ch_names = SESSION["channel_names"] or DEAP_CHANNEL_NAMES
    selected_names = [ch_names[i] for i in selected_idx]

    all_channel_info = [
        {"index": i, "name": ch_names[i], "selected": i in selected_idx}
        for i in range(n_ch)
    ]

    SESSION["selected_channels"] = selected_idx
    SESSION["selection_method"] = method
    SESSION["selection_metrics"] = result["metrics"]

    return jsonify({
        "method": result["method"],
        "selected_channels": selected_idx,
        "selected_channel_names": selected_names,
        "all_channels": all_channel_info,
        "metrics": result["metrics"],
    })


# --------------------------------------------------------------------------- #
# CLASSIFICATION ENDPOINT
# --------------------------------------------------------------------------- #

@app.route("/api/classify", methods=["POST"])
def classify():
    if SESSION["data"] is None:
        return jsonify({"error": "No data loaded. Upload a .mat file first."}), 400

    body = request.get_json(force=True)
    requested_clfs = body.get("classifiers", None)
    channels = body.get("channels", SESSION.get("selected_channels"))

    try:
        from backend.classification.classifiers import run_all_classifiers
        results = run_all_classifiers(
            SESSION["data"], SESSION["labels"],
            selected_channels=channels,
            requested=requested_clfs
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    SESSION["classification_results"] = results
    return jsonify({"results": results})


# --------------------------------------------------------------------------- #
# METRICS CACHE
# --------------------------------------------------------------------------- #

@app.route("/api/metrics", methods=["GET"])
def get_metrics():
    return jsonify({
        "file_info": SESSION.get("file_info"),
        "selection_method": SESSION.get("selection_method"),
        "selected_channels": SESSION.get("selected_channels"),
        "selection_metrics": SESSION.get("selection_metrics"),
        "classification_results": SESSION.get("classification_results"),
    })


# --------------------------------------------------------------------------- #
# SESSION STATUS (so UI can check if file is already loaded)
# --------------------------------------------------------------------------- #

@app.route("/api/session-status", methods=["GET"])
def session_status():
    return jsonify({
        "file_loaded": SESSION["data"] is not None,
        "file_info": SESSION.get("file_info"),
        "channels_selected": SESSION.get("selected_channels") is not None,
    })


# --------------------------------------------------------------------------- #
# RUN
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
