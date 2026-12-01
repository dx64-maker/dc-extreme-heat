"""
Carbon / energy tracking with CodeCarbon (https://docs.codecarbon.io/).

Each pipeline stage (preprocessing, tuning, final training, batch inference)
is wrapped in `track("stage")`. CodeCarbon appends one row per stage to
outputs/emissions.csv, so failed or repeated runs accumulate in the same file
(the proposal counts unsuccessful runs too). If CodeCarbon is not installed
the pipeline still runs and records wall-clock time only.
"""
import contextlib
import os
import platform
import time

from src import config

try:
    from codecarbon import OfflineEmissionsTracker
    HAVE_CODECARBON = True
except ImportError:  # pipeline must still work end-to-end without it
    HAVE_CODECARBON = False


@contextlib.contextmanager
def track(stage: str):
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tracker = None
    if HAVE_CODECARBON:
        tracker = OfflineEmissionsTracker(
            project_name=f"dc-heat:{stage}", country_iso_code="USA",
            output_dir=str(config.OUTPUT_DIR), log_level="error", save_to_file=True)
        tracker.start()
    try:
        yield
    finally:
        kg = tracker.stop() if tracker else None
        secs = time.time() - t0
        log = config.OUTPUT_DIR / "runtime_log.csv"
        new = not log.exists()
        with open(log, "a") as fh:
            if new:
                fh.write("timestamp,stage,seconds,kg_co2e,machine,os,cpu_count\n")
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{stage},{secs:.2f},"
                     f"{'' if kg is None else f'{kg:.8f}'},{platform.machine()},"
                     f"{platform.system()} {platform.release()},{os.cpu_count()}\n")
        print(f"[carbon] {stage}: {secs:.1f}s" + (f", {kg:.2e} kg CO2e" if kg is not None else
                                                   " (CodeCarbon not installed)"))


def carbon_summary():
    """Cumulative carbon ledger over EVERY tracked run in outputs/emissions.csv
    (successful, failed and repeated runs all count). Writes outputs/carbon_summary.csv."""
    import pandas as pd
    f = config.OUTPUT_DIR / "emissions.csv"
    if not f.exists():
        print("[carbon] no emissions.csv (CodeCarbon not installed); see runtime_log.csv")
        return None
    e = pd.read_csv(f)
    e["stage"] = e["project_name"].str.replace("dc-heat:", "", regex=False)
    by = e.groupby("stage").agg(tracked_runs=("stage", "size"), seconds=("duration", "sum"),
                                kWh=("energy_consumed", "sum"), kg_CO2e=("emissions", "sum"))
    last = e.groupby("stage").tail(1).set_index("stage")
    by["last_run_seconds"] = last["duration"]
    by["last_run_kWh"] = last["energy_consumed"]
    by["last_run_kg_CO2e"] = last["emissions"]
    by.loc["TOTAL"] = by.sum(numeric_only=True)
    by.loc["TOTAL", "tracked_runs"] = int((e["stage"] == "preprocessing").sum())  # = pipeline runs
    meta = e.iloc[-1]
    by.to_csv(config.OUTPUT_DIR / "carbon_summary.csv")
    with open(config.OUTPUT_DIR / "carbon_summary.csv", "a") as fh:
        fh.write(f"# tracker: CodeCarbon {meta.get('codecarbon_version', '')}, offline mode, "
                 f"country={meta.get('country_iso_code', '')}; os={meta.get('os', '')}; "
                 f"cpu_count={meta.get('cpu_count', '')}; cpu_model={meta.get('cpu_model', '')}; "
                 f"CPU power estimated from TDP/defaults (no direct power measurement)\n")
    print(f"[carbon] cumulative over {int(by.loc['TOTAL', 'tracked_runs'])} pipeline runs: "
          f"{by.loc['TOTAL', 'kWh']:.3e} kWh, {by.loc['TOTAL', 'kg_CO2e']:.3e} kg CO2e")
    return by
