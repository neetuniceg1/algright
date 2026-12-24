"""Dataset metadata, environment snapshot and run logging."""
import os
import sys

from reporting import write_csv, write_json
from study_config import config_to_dict, environment_info


class TeeLogger:
    def __init__(self, stream, log_file):
        self.stream = stream
        self.log = log_file

    def write(self, text):
        self.stream.write(text)
        self.log.write(text)
        self.log.flush()
        return len(text)

    def flush(self):
        self.stream.flush()
        self.log.flush()


def start_logging(run_dir):
    os.makedirs(run_dir, exist_ok=True)
    fh = open(os.path.join(run_dir, "console.log"), "w", encoding="utf-8")
    sys.stdout = TeeLogger(sys.__stdout__, fh)
    sys.stderr = TeeLogger(sys.__stderr__, fh)
    return fh


def stop_logging(fh, original_stdout, original_stderr):
    sys.stdout = original_stdout
    sys.stderr = original_stderr
    fh.close()


def dataset_metadata_row(dataset, meta, protocol_info, exclusions):
    return {
        "dataset": dataset,
        "moabb_code": meta.get("moabb_code", ""),
        "sfreq_hz": meta.get("sfreq"),
        "n_channels": meta.get("n_channels"),
        "channel_names": ";".join(meta.get("channel_names") or []),
        "class_labels": ";".join(meta.get("class_labels") or []),
        "n_classes": len(set(meta.get("class_labels") or [])) or 2,
        "n_trials": meta.get("n_trials"),
        "prefilter": meta.get("prefilter"),
        "subjects_used": ";".join(str(s) for s in sorted(
            set(int(s) for s in meta["subjects"]))),
        "n_subjects_used": len(set(int(s) for s in meta["subjects"])),
        "n_subjects_excluded": len(exclusions),
        "n_train_trials": protocol_info.get("n_train"),
        "n_val_trials": protocol_info.get("n_val"),
        "n_test_trials": protocol_info.get("n_test"),
        "n_trials_rejected_artifact": protocol_info.get("n_trials_rejected"),
        "protocol": protocol_info.get("protocol"),
    }


def save_run_metadata(run_dir, config, datasets_metadata, exclusions):
    write_json(os.path.join(run_dir, "config.json"), config_to_dict(config))
    write_json(os.path.join(run_dir, "environment.json"),
               environment_info(config.seed))
    write_csv(os.path.join(run_dir, "dataset_metadata.csv"), datasets_metadata)
    write_csv(os.path.join(run_dir, "exclusions.csv"), exclusions)
