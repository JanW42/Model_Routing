import argparse
import ast
from contextlib import closing, contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import time


PROJECT = Path(__file__).resolve().parent
DATASET = "agentlans/prompt-difficulty-model-ratings"
BASELINE_MODEL = "qwen-qwen3-8b"
BASE_URL = "http://127.0.0.1:8080"
RUN_DIR = PROJECT / ".annotation_server"
BENCHMARK_RATE = 250 / 183.176
BURGUNDY, BLUE, GRAY = "#96052F", "#287D9D", "#54585D"


@contextmanager
def worker_lock(run_dir):
    import fcntl

    with (run_dir / "worker.lock").open("a") as lock_file:
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


def is_running(run_dir):
    with worker_lock(run_dir) as acquired:
        return not acquired


@contextmanager
def read_state(run_dir):
    database = run_dir / "labels.sqlite3"
    if not database.exists():
        yield None
        return
    with closing(sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True, timeout=5)) as db:
        db.execute("BEGIN")
        exists = db.execute("SELECT 1 FROM sqlite_schema WHERE name = 'run'").fetchone()
        yield db if exists else None


def run_status(db):
    if db is None:
        return 0, 0, 0.0
    run = db.execute("SELECT total FROM run").fetchone()
    if run is None:
        return 0, 0, 0.0
    last = db.execute("SELECT row_id + 1, active_seconds FROM labels ORDER BY row_id DESC LIMIT 1").fetchone()
    return (last[0], run[0], last[1]) if last else (0, run[0], 0.0)


def read_system_prompt():
    notebook = json.loads((PROJECT / "2. Data Annotation.ipynb").read_text(encoding="utf-8-sig"))
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell["source"])
        if not source.lstrip().startswith("Systemprompt"):
            continue
        for statement in ast.parse(source).body:
            if isinstance(statement, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "Systemprompt"
                for target in statement.targets
            ):
                prompt = ast.literal_eval(statement.value)
                if isinstance(prompt, str) and prompt.strip():
                    return prompt
    raise ValueError("Kein Systemprompt in 2. Data Annotation.ipynb gefunden.")


def initialize_db(db, dataset, system_prompt, model_ids, base_url):
    db.execute("PRAGMA journal_mode = WAL")
    db.execute("PRAGMA synchronous = FULL")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS run (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            total INTEGER NOT NULL,
            config TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS labels (
            row_id INTEGER PRIMARY KEY,
            label INTEGER NOT NULL CHECK (label BETWEEN 1 AND 7),
            old_label INTEGER CHECK (old_label BETWEEN 1 AND 7),
            active_seconds REAL NOT NULL,
            labeled_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
    """)
    config = json.dumps({
        "dataset": DATASET,
        "dataset_fingerprint": dataset._fingerprint,
        "split": "train",
        "baseline_model": BASELINE_MODEL,
        "system_prompt_sha256": hashlib.sha256(system_prompt.encode("utf-8")).hexdigest(),
        "models": model_ids,
        "base_url": base_url,
    }, sort_keys=True)
    existing = db.execute("SELECT total, config FROM run").fetchone()
    if existing is None:
        with db:
            db.execute("INSERT INTO run VALUES (1, ?, ?)", (len(dataset), config))
    elif existing != (len(dataset), config):
        raise ValueError("Die Laufkonfiguration hat sich geändert. Verwende dafür ein neues Laufverzeichnis.")


def request_label(client, system_prompt, prompt):
    response = client.post("apply-template", json={
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "chat_template_kwargs": {"enable_thinking": False},
    })
    response.raise_for_status()
    formatted = response.json()["prompt"]
    response = client.post("completion", json={
        "prompt": formatted,
        "temperature": 0,
        "n_predict": 4,
        "grammar": "root ::= [1-7]",
        "cache_prompt": False,
    })
    response.raise_for_status()
    content = response.json()["content"]
    if not isinstance(content, str) or not re.fullmatch(r"[1-7]", content.strip()):
        raise ValueError("Die Modellantwort ist keine einzelne Zahl von 1 bis 7.")
    return int(content.strip())


def run_worker(run_dir, base_url):
    import httpx

    run_dir.mkdir(parents=True, exist_ok=True)
    with worker_lock(run_dir) as acquired:
        if not acquired:
            return
        with read_state(run_dir) as state:
            done, total, _ = run_status(state)
            if total and done == total:
                return

        os.environ.setdefault("HF_HOME", str(PROJECT / ".cache" / "huggingface"))
        from datasets import load_dataset

        prompt = read_system_prompt()
        dataset = load_dataset(DATASET, split="train").select_columns(["prompt", BASELINE_MODEL])
        with (
            httpx.Client(base_url=base_url.rstrip("/") + "/", timeout=120, trust_env=False) as client,
            closing(sqlite3.connect(run_dir / "labels.sqlite3", timeout=10)) as db,
        ):
            model_response = client.get("v1/models")
            model_response.raise_for_status()
            model_ids = sorted(model["id"] for model in model_response.json()["data"])
            initialize_db(db, dataset, prompt, model_ids, base_url)
            done, total, active = run_status(db)
            checkpoint_clock = time.perf_counter()
            for row_id in range(done, total):
                row = dataset[row_id]
                for attempt in range(3):
                    try:
                        score = request_label(client, prompt, row["prompt"])
                        break
                    except (httpx.RequestError, httpx.HTTPStatusError, ValueError, KeyError) as error:
                        print(f"Zeile {row_id}, Versuch {attempt + 1}: {error}", file=sys.stderr, flush=True)
                        if attempt == 2:
                            raise
                        time.sleep(2 ** attempt)
                now = time.perf_counter()
                active += now - checkpoint_clock
                checkpoint_clock = now
                old_label = row[BASELINE_MODEL]
                with db:
                    db.execute("""
                        INSERT INTO labels (row_id, label, old_label, active_seconds)
                        VALUES (?, ?, ?, ?)
                    """, (row_id, score, old_label if old_label in range(1, 8) else None, active))


def launch_worker(run_dir, base_url):
    with (run_dir / "worker.log").open("ab") as log:
        return subprocess.Popen(
            [sys.executable, "-u", str(Path(__file__).resolve()), "--run-dir", str(run_dir), "--base-url", base_url],
            cwd=PROJECT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )


def matched_histogram(db, limit):
    old, new = [0] * 7, [0] * 7
    if db is not None:
        for old_label, label, count in db.execute("""
            SELECT old_label, label, COUNT(*) FROM labels
            WHERE row_id < ? AND old_label IS NOT NULL GROUP BY old_label, label
        """, (limit,)):
            old[old_label - 1] += count
            new[label - 1] += count
    return old, new


def label_history(db, step=50):
    if db is None:
        return [(0, 0.0)]
    return [(0, 0.0), *db.execute("""
        SELECT MAX(row_id) + 1, MAX(active_seconds) FROM labels
        GROUP BY row_id / ? ORDER BY MAX(row_id)
    """, (step,))]


def german_number(value):
    return f"{value:,}".replace(",", ".")


def duration(seconds):
    minutes = round(seconds / 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes:02d} min"


def chart_style(ax, grid="both"):
    ax.set_facecolor("white")
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color="#EBEDF0", linewidth=0.8)
    ax.tick_params(colors="#343F48")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def histogram_figure(counts, limit):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    old, new = counts
    matched = sum(old)
    divisor = matched or 1
    fig, ax = plt.subplots(figsize=(9, 3.8), facecolor="white", layout="constrained")
    bins = range(1, 8)
    ax.bar(bins, [count / divisor for count in old], width=0.76,
           color=GRAY, label="Bisherige Labels · Qwen3-8B")
    ax.bar(bins, [count / divisor for count in new], width=0.76,
           color=BURGUNDY, edgecolor=BURGUNDY, alpha=0.62, label="Neue Labels · Qwen3.8")
    chart_style(ax, "y")
    ax.set(title=f"Labelverteilung · {german_number(matched)} gemeinsame Zeilen",
           xlabel="Label", ylabel="Anteil", xticks=list(bins))
    ax.title.set_color(BURGUNDY)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylim(bottom=0, top=max(0.1, 1.12 * max(old + new) / divisor))
    if not limit:
        ax.text(0.5, 0.48, "Warte auf den ersten Histogrammstand",
                transform=ax.transAxes, ha="center", color=GRAY)
    ax.legend(loc="upper right", frameon=True)
    return fig


def recent_rate(history):
    if len(history) < 2:
        return None
    start_count, start_time = history[max(0, len(history) - 3)]
    count, current_time = history[-1]
    return (count - start_count) / (current_time - start_time) if current_time > start_time else None


def speed_figure(history, total):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    fig, (forecast, speed) = plt.subplots(1, 2, figsize=(11, 3.7), facecolor="white", layout="constrained")
    counts, seconds = zip(*history)
    hours = [value / 3600 for value in seconds]
    for ax in (forecast, speed):
        chart_style(ax)

    forecast.set(title="Fortschritt und Prognose", xlabel="Aktive Laufzeit (Stunden)", ylabel="Annotierte Zeilen")
    forecast.yaxis.set_major_formatter(FuncFormatter(lambda value, _: german_number(int(value))))
    if total:
        forecast.plot([0, total / BENCHMARK_RATE / 3600], [0, total],
                      color=GRAY, linestyle="--", label="Ursprüngliche Prognose")
    forecast.plot(hours, counts, color=BURGUNDY, label="Tatsächlicher Verlauf")
    forecast.scatter(hours[-1], counts[-1], color=BURGUNDY, zorder=3)
    rate = recent_rate(history)
    if rate and counts[-1] < total:
        remaining = (total - counts[-1]) / rate
        forecast.plot([hours[-1], hours[-1] + remaining / 3600], [counts[-1], total],
                      color=BLUE, linestyle="--", label="Aktuelle Prognose")
    forecast.legend(loc="upper left", fontsize=8)
    forecast.set_xlim(left=0)
    forecast.set_ylim(bottom=0)
    if not total:
        forecast.set(xlim=(0, 1), ylim=(0, 1), yticks=[0, 1])

    time_unit, scale = ("Minuten", 60) if seconds[-1] < 3600 else ("Stunden", 3600)
    speed.set(title="Labelgeschwindigkeit", xlabel=f"Aktive Laufzeit ({time_unit})", ylabel="Labels pro Minute")
    speeds = [(end_count - start_count) * 60 / (end - start)
              for (start_count, start), (end_count, end) in zip(history, history[1:])
              if end > start]
    sample_times = [end / scale for start, end in zip(seconds, seconds[1:]) if end > start]
    speed.plot(sample_times, speeds, color=BURGUNDY, marker=".", label="Gemessen")
    speed.axhline(BENCHMARK_RATE * 60, color=GRAY, linestyle="--", label="Benchmark")
    speed.set_xlim(left=0)
    if not sample_times:
        speed.set_xlim(0, 1)
    speed.set_ylim(bottom=0)
    speed.legend(loc="upper right", fontsize=8)
    for ax in (forecast, speed):
        ax.title.set_color(BURGUNDY)
    return fig


def watch(run_dir=RUN_DIR, base_url=BASE_URL, histogram_every=100, poll_seconds=3, chart_seconds=15):
    from io import BytesIO

    import matplotlib.pyplot as plt
    from IPython.display import Image, display
    from tqdm.auto import tqdm

    if os.name != "posix":
        raise RuntimeError("Öffne das Notebook in VS Code Remote SSH auf dem Linux-Server.")
    if histogram_every < 1 or poll_seconds <= 0 or chart_seconds <= 0:
        raise ValueError("Histogramm-Schritt und Aktualisierungsintervalle müssen positiv sein.")
    run_dir = Path(run_dir).expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    with read_state(run_dir) as db:
        done, total, _ = run_status(db)
    started = None
    if not (total and done == total) and not is_running(run_dir):
        started = launch_worker(run_dir, base_url)

    def show_chart(handle, fig):
        image_buffer = BytesIO()
        try:
            fig.savefig(image_buffer, format="png", dpi=130, facecolor=fig.get_facecolor())
        finally:
            plt.close(fig)
        image = Image(data=image_buffer.getvalue(), format="png")
        if handle is None:
            handle = display(image, display_id=True)
        else:
            handle.update(image)
        return handle

    histogram = speed = None
    last_limit = last_total = -1
    last_chart = float("-inf")
    rate = None
    with tqdm(total=total or None, initial=done, desc="Labeling", unit="Prompt", colour=BURGUNDY,
              bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} {postfix}"
              if total else None, dynamic_ncols=True) as progress:
        try:
            while True:
                running = is_running(run_dir) or (started is not None and started.poll() is None)
                now = time.monotonic()
                with read_state(run_dir) as db:
                    done, total, active = run_status(db)
                    complete = bool(total and done == total)
                    limit = done if complete else done // histogram_every * histogram_every
                    update_histogram = limit != last_limit
                    update_speed = now - last_chart >= chart_seconds or total != last_total or complete or not running
                    counts = matched_histogram(db, limit) if update_histogram else None
                    history = label_history(db) if update_speed else None

                if total and progress.total != total:
                    progress.reset(total=total)
                    progress.bar_format = "{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} {postfix}"
                progress.update(done - progress.n)
                if counts is not None:
                    histogram = show_chart(histogram, histogram_figure(counts, limit))
                    last_limit = limit
                if history is not None:
                    speed = show_chart(speed, speed_figure(history, total))
                    rate = recent_rate(history)
                    last_total, last_chart = total, now
                status = "Fertig" if complete else "Lädt Datensatz und Server" if not total else "Läuft"
                if not complete and not running:
                    status = f"Angehalten · siehe {run_dir / 'worker.log'}"
                elif not complete and rate:
                    status = f"{rate * 60:.1f} Labels/min · Restlaufzeit ≈ {duration((total - done) / rate)}"
                progress.set_postfix_str(f"{status} · aktiv {duration(active)}")
                if complete or not running:
                    break
                time.sleep(poll_seconds)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lokale Annotation des Trainingssplits mit llama.cpp.")
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    parser.add_argument("--base-url", default=BASE_URL)
    arguments = parser.parse_args()
    run_worker(arguments.run_dir.expanduser().resolve(), arguments.base_url)
