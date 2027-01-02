"""train.py — the automatic training round, run once the runtime has shut down.

While the runtime is up it owns the GPU, so the round waits for it to exit (Ctrl-C or on its own) and
then, if enough graded conversations for the model it served have piled up (`train_every`, default 8),
trains in the foreground: the chosen federation's global is refreshed, the model is loaded from the very
file/cache the runtime served (training/wire_trainer.py — the torch half, imported only when the gate
passes, so the wrapper stays light), and the epoch's factor update is uploaded to that one federation.
Conversations are deleted once the upload is accepted — each with the earlier capture files its newest one
supersedes — and kept otherwise; Ctrl-C skips the round and keeps them too.

A conversation is the chain of capture files one chat produced (every request re-sends the full history,
so the newest file of a chat contains all earlier ones); it is ready once its newest file carries the
model's self-evaluation scores (runtime/grader.py). A tool-using chat whose outcome is `unverified` and
that the user didn't react to either is unknown rather than bad: a return of 0 would still be a penalty
against the batch mean, so it is left out of the round and of the `train_every` count, and deleted along
with the trained ones so such chats don't pile up.

Under a supervisor (rookery, systemd) the runtime never exits on its own: it is stopped by a SIGTERM
followed seconds later by a SIGKILL, too soon for a round at exit, and the next start can't hold the
runtime back for one either (rookery gives llama-server two minutes to answer health). So that path
hands the round to a detached process (spawn_later) that trains once the GPU has stayed idle, and the
next roger launch interrupts it (preempt) before starting its runtime.
"""
import glob, json, os, shutil, signal, subprocess, sys, time

from roger.federated import CLIENT_VERSION, UPDATE_CMD, transport
from roger.runtime import adapter, capture, grader, notice
from roger.runtime.console import say


# ---------------------------------------------------------------------------
# Conversations on disk
# ---------------------------------------------------------------------------

def conversations(provider: str, served: str) -> list[dict]:
    """[{path, record, superseded: [earlier files of the same chat]}] for every chat captured while
    `served` was the served model, newest file only. `record["_path"]` is set for the trainer."""
    files = []
    for path in sorted(glob.glob(os.path.join(capture.messages_dir(provider), "*.json"))):
        try:
            with open(path, encoding="utf-8") as f:
                rec = json.load(f)
        except (OSError, ValueError):
            continue
        reply = grader._reply(rec)
        if (rec.get("served_model") != served or reply is None
                or not str(rec.get("endpoint", "")).endswith("/chat/completions")):
            continue
        req = grader._key(rec["request"].get("messages") or [])
        rec["_path"] = path
        files.append((path, rec, req, req + [("assistant", grader._text(reply.get("content")))]))
    out = []
    for path, rec, req, transcript in files:
        # Superseded: another file's request continues past this file's whole transcript.
        if any(len(r) > len(transcript) and r[: len(transcript)] == transcript for _, _, r, _ in files):
            continue
        prior = [p for p, _, _, t in files if p != path and req[: len(t)] == t]
        out.append({"path": path, "record": rec, "superseded": prior})
    return out


def _unknown(ev: dict) -> bool:
    """Nothing says whether this graded chat went well: no evidence in it, no reaction from the user.
    Files graded before the label existed have no `outcome` and are never unknown."""
    return ev.get("outcome") == "unverified" and not any((ev.get("reactions") or {}).values())


def ready(convs: list[dict], unknown: bool = False) -> list[dict]:
    """Conversations the model has graded (a failed grade stores an `error`, not scores) and that can be
    trained on, or with `unknown` the graded ones that can't."""
    evs = [(c, c["record"].get("self_eval") or {}) for c in convs]
    return [c for c, ev in evs if ev.get("scores") and _unknown(ev) == unknown]


def discard(convs: list[dict]) -> None:
    """Delete consumed conversations, earlier prefix files included: the round is on-policy, so data is
    consumed once and never trained on again."""
    for c in convs:
        for p in [c["path"], *c["superseded"]]:
            try:
                os.remove(p)
            except FileNotFoundError:
                pass


# ---------------------------------------------------------------------------
# The round
# ---------------------------------------------------------------------------

def _federation(feds: list[str], served: str) -> tuple[tuple[str, str, dict] | None, list[tuple[str, str]]]:
    """((url, model_id, /status) of the one federation to train for, or None; [(url, why) skipped before
    it]). The pick is the first, in `federations` config order (so the order is the user's priority),
    that trains this model and accepts this client. A member trains against — and contributes to —
    exactly one federation, since its Δ only means something next to that federation's frozen factor."""
    skipped = []
    for url in feds:
        probe = transport.federation_status(url, served)
        if not probe:
            skipped.append((url, "unreachable"))
            continue
        model_id = notice.resolve([served], probe)
        st = transport.federation_status(url, model_id) if model_id is not None else {}
        if model_id is None or st.get("mode", "busy") == "unsupported":
            skipped.append((url, f"doesn't train {os.path.basename(served)}"))
        elif CLIENT_VERSION < int(st.get("min_client", 0) or 0):
            skipped.append((url, f"needs a newer roger — update: {UPDATE_CMD}"))
        elif not st:
            skipped.append((url, "unreachable"))
        else:
            return (url, model_id, st), skipped
    return None, skipped


def _refresh(url: str, served: str, model_id: str) -> bytes | None:
    """The federation's current global, pulled now whatever the day (the epoch may have moved since the
    morning's pull); falls back to the persisted copy when nothing new or unreachable."""
    st = transport.load_state(url, served)
    res = transport.pull(url, st.get("cursor"), model_id)
    if res is not None:
        blob, st["cursor"] = res
        transport.save_global(url, blob, served)
        transport.save_state(url, st, served)
    return transport.load_global(url, served)


def _due(provider: str, served: str | None, cfg: dict) -> tuple[list[dict], list[dict]] | None:
    """(conversations to train on, unknown ones to delete with them) if a round is due, else None."""
    if served is None or not cfg.get("federations") or not cfg.get("contribute", True):
        return None                                  # nothing to send a gradient to: never train
    found = conversations(provider, served)
    convs = ready(found)
    return (convs, ready(found, unknown=True)) if len(convs) >= int(cfg.get("train_every", 8)) else None


def maybe_train(provider: str, served: str | None, cfg: dict, out=sys.stderr) -> None:
    due = _due(provider, served, cfg)
    if due is None:
        return
    convs, unknown = due
    fed, skipped = _federation(cfg["federations"], served)
    # The config order is the user's priority, so every federation passed over is named with its reason.
    for url, why in skipped:
        say(f"not training for {url}: {why}.", file=out)
    if fed is None:
        say("no configured federation can take this model's training; keeping its conversations.",
            file=out)
        return
    if skipped:
        say(f"training for {fed[0]} instead (next in your federations list).", file=out)
    url, model_id, _ = fed
    blob = _refresh(url, served, model_id)
    status = transport.federation_status(url, model_id)   # the epoch/phase to train, read right before
    if not status:
        say(f"{url} is unreachable; training later.", file=out)
        return
    if blob is not None:
        meta = adapter._metadata(blob)
        if int(meta.get("epoch", status.get("epoch", 0))) != int(status.get("epoch", 0)):
            say("the federation moved to a new epoch mid-pull; training later.", file=out)
            return
    say(f"training {model_id} on {len(convs)} conversation(s) for {url} "
        "(Ctrl-C to skip; they're kept)…", file=out)
    from roger.federated import client as fed_client
    from roger.training import wire_trainer
    try:
        res = wire_trainer.train([c["record"] for c in convs], served, model_id, blob, status)
        if not res["trained"]:
            say(f"not training this time: {res['reason']}.", file=out)
            return
        ok = fed_client.contribute_factor(url, res["update"], res["base"], res["epoch"], model_id,
                                          status.get("mode", "busy"))
    except KeyboardInterrupt:
        say("training skipped; the conversations are kept for next time.", file=out)
        return
    except Exception as e:
        say(f"training failed ({e.__class__.__name__}: {e}); conversations kept.", file=out)
        return
    if ok:
        discard(convs + unknown)
        say(f"contributed a {res['phase']}-factor update from {res['n_episodes']} conversation(s) "
            f"(mean return {res['mean_return']:+.2f}); they've been deleted"
            + (f", and so have {len(unknown)} whose result nothing verified." if unknown else "."), file=out)
    else:
        say(f"{url} didn't accept the update; the conversations are kept for next time.", file=out)


# ---------------------------------------------------------------------------
# The round after a supervisor's stop (POSIX only: that path is SIGTERM's)
# ---------------------------------------------------------------------------

# How long the GPU must stay free after the stop before the round starts: a model swap starts the next
# runtime right away, an idle unload starts nothing.
SETTLE_S = 60


def _lock() -> str:
    return os.path.join(capture.state_dir(), "train.lock")


def _holder() -> tuple[bool, int | None]:
    """(a background round is running, its pid). It holds an flock on train.lock for its whole life, so a
    stale pid left in the file is never taken for it."""
    import fcntl
    os.makedirs(capture.state_dir(), exist_ok=True)
    with open(_lock(), "a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return False, None                       # released on close
        except OSError:
            f.seek(0)
            pid = f.read().strip()
            return True, int(pid) if pid.isdigit() else None


_WSL_NVIDIA_SMI = "/usr/lib/wsl/lib/nvidia-smi"


def _nvidia_smi() -> str:
    """nvidia-smi, also where a service's minimal PATH misses it: WSL keeps it in /usr/lib/wsl/lib, and
    systemd units (rookery's included) run with only /usr/bin and friends."""
    found = shutil.which("nvidia-smi")
    if found is None and os.access(_WSL_NVIDIA_SMI, os.X_OK):
        return _WSL_NVIDIA_SMI
    return found or "nvidia-smi"


def _gpu_idle() -> bool:
    """No compute process on any GPU. Unknown counts as busy: training next to a runtime would take
    the VRAM it needs."""
    try:
        r = subprocess.run([_nvidia_smi(), "--query-compute-apps=pid", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return r.returncode == 0 and not r.stdout.strip()


def spawn_later(provider: str, served: str | None) -> bool:
    """After a SIGTERM: if a round is due, leave a detached process to run it (log: ~/.roger/train.log)."""
    from roger import config
    if sys.platform == "win32" or _due(provider, served, config.load()) is None or _holder()[0]:
        return False
    with open(os.path.join(capture.state_dir(), "train.log"), "a") as log:
        subprocess.Popen([sys.executable, "-m", "roger.runtime.train", provider, served],
                         stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
    return True


def preempt(timeout: float = 30) -> None:
    """Before roger starts a runtime: interrupt a background round (its conversations are kept) and wait
    for it to exit, so the runtime gets the GPU."""
    if sys.platform == "win32":
        return
    held, pid = _holder()
    if not held:
        return
    say("interrupting the background training round to start the runtime; its conversations are kept.")
    sig, deadline = signal.SIGINT, time.monotonic() + timeout
    while held:
        if pid:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        if time.monotonic() > deadline:
            sig, deadline = signal.SIGKILL, time.monotonic() + 5
        time.sleep(0.5)
        held, pid = _holder()


def _later(provider: str, served: str) -> None:
    import fcntl
    os.makedirs(capture.state_dir(), exist_ok=True)
    f = open(_lock(), "a+")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return                                       # another round is already waiting or training
    f.truncate(0)
    f.write(str(os.getpid()))
    f.flush()
    say(f"{time.strftime('%Y-%m-%d %H:%M:%S')}: training round for {served} after a stop, "
        f"once the GPU has been idle for {SETTLE_S} s")
    try:
        time.sleep(SETTLE_S)
        if not _gpu_idle():
            say("the GPU is in use again; training after the next stop instead.")
            return
        from roger import config
        maybe_train(provider, served, config.load())
    except KeyboardInterrupt:
        say("training skipped: roger started a runtime again; the conversations are kept.")


if __name__ == "__main__":
    # roger ignores SIGTERM while it stops its runtime and this process inherits that; Python also keeps
    # an inherited SIGINT ignore. preempt interrupts with SIGINT, and a stop of the service must work.
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    _later(sys.argv[1], sys.argv[2])
