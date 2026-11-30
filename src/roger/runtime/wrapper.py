"""wrapper.py — `roger <runtime> [args…]`: the console-script entry point.

Runs a local OpenAI-compatible runtime server exactly as the user typed it, with roger's reverse
proxy (runtime/proxy.py) in front so every chat that flows through it is saved (runtime/capture.py),
the federation's daily global update attached as a LoRA adapter on the runtime's own flag
(runtime/adapter.py), and, after the runtime exits, a training round over the saved chats
(runtime/train.py).

Usage:
  roger llama-server -m model.gguf --port 8080
  roger vllm serve meta-llama/Llama-3-8B --port 8000
"""
import os, shutil, signal, subprocess, sys, threading

from roger.runtime import adapter, capture, dialect, grader, notice, proxy, train
from roger.runtime.console import say

_USAGE = """usage: roger <runtime-command> [args…]     (e.g. roger llama-server -m x.gguf --port 8080)

Runs the runtime as-is and relays its port; chats are saved under ~/.roger/messages/<runtime>/.
On the first launch of each day the federation's model update is pulled, and every launch attaches it to
the runtime as a LoRA adapter (llama-server --lora / vllm --lora-modules); the model file is never touched.
Once the runtime is up, tells you whether your federations train the model it serves (and which ones they do).
After the runtime exits, once enough graded chats have piled up ("train_every"), trains that adapter on
them locally and contributes the update (Ctrl-C skips); contributed chats are then deleted. Stopped by
SIGTERM (rookery, systemd), it leaves that round to a background process that waits for an idle GPU."""


def _passthrough(argv: list[str]) -> int:
    """No server to wrap: run the command untouched. Ctrl-C goes to the child (shared console /
    process group); we just wait for it to act on it rather than dying first."""
    child = subprocess.Popen(argv)
    while True:
        try:
            return child.wait()
        except KeyboardInterrupt:
            continue


def _wait(child: subprocess.Popen) -> int:
    # Poll rather than a bare wait(): on Windows an infinite WaitForSingleObject swallows Ctrl-C.
    while True:
        try:
            return child.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            pass


def _signal(child: subprocess.Popen, how: str) -> None:
    """Deliver "interrupt" / "terminate" / "kill" to the runtime."""
    # The whole group, not just the runtime's own pid: a terminal's Ctrl-C would have reached every
    # process of a directly-launched runtime, and vllm runs its engine as a separate process. Signalled
    # alone, the API server exits and leaves `VLLM::EngineCore` orphaned — still downloading, still
    # holding the GPU memory, still printing to the terminal roger has already handed back.
    if sys.platform == "win32":
        # CTRL_BREAK_EVENT already reaches the group; terminate/kill stay per-process here.
        {"interrupt": lambda: child.send_signal(signal.CTRL_BREAK_EVENT),
         "terminate": child.terminate, "kill": child.kill}[how]()
        return
    sig = {"interrupt": signal.SIGINT, "terminate": signal.SIGTERM, "kill": signal.SIGKILL}[how]
    try:
        os.killpg(child.pid, sig)                       # start_new_session made its pid the group id
    except ProcessLookupError:                          # the group is already empty
        pass


def _stop(child: subprocess.Popen) -> int:
    """After Ctrl-C. The runtime sits in its own process group (so the terminal's interrupt reached
    only us and the pending self-grades could run first); now deliver the interrupt ourselves and
    give it time to shut down on its own before escalating."""
    _signal(child, "interrupt")
    try:
        rc = child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        _signal(child, "terminate")
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _signal(child, "kill")
            child.wait()
        rc = 130
    except KeyboardInterrupt:                          # second Ctrl-C: the user means it
        _signal(child, "kill")
        child.wait()
        rc = 130
    # Whatever the runtime left behind in its group (a worker that ignored the interrupt, e.g. one
    # blocked in a native download) must not outlive roger. While such leftovers exist the group id
    # can't be reused, so this reaches only them; with none left it finds the group empty.
    if sys.platform != "win32":
        _signal(child, "kill")
    return 130 if rc < 0 else rc                       # POSIX reports death-by-signal as -SIG


# How long the runtime gets to exit on a supervisor's SIGTERM before roger kills it. Supervisors
# (rookery, systemd, docker stop) SIGKILL roger after a grace period of their own — rookery's is 10 s —
# and a SIGKILL can't be passed on, so the runtime must be gone well inside it.
TERM_GRACE_S = 6


class _Terminated(BaseException):
    """Raised in the main thread by SIGTERM. A BaseException, so the training round's `except Exception`
    (which reports a failure) lets it through to run() like a Ctrl-C."""


def _on_sigterm(signum, frame):
    raise _Terminated


def _terminate(child: subprocess.Popen) -> int:
    """After a supervisor's SIGTERM. Unlike _stop there's no time for self-grades or the interrupt-then-
    terminate ladder: pass the terminate to the runtime's whole group, then kill whatever is left."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)       # a second SIGTERM must not abandon the runtime mid-stop
    _signal(child, "terminate")
    try:
        rc = child.wait(timeout=TERM_GRACE_S)
    except subprocess.TimeoutExpired:
        _signal(child, "kill")
        rc = child.wait()
    if sys.platform != "win32":
        _signal(child, "kill")                          # leftovers in the group, as in _stop
    return 128 - rc if rc < 0 else rc                   # -15 → 143, the shell's convention


def run(argv: list[str]) -> int:
    binary = shutil.which(argv[0])
    if binary is None:
        say(f"{argv[0]!r} not found on PATH", file=sys.stderr)
        return 127
    p = dialect.plan(argv)
    if p is None:
        # Not a server we can sit in front of: be loud that this session contributes nothing, and say
        # what would — the alternative is a user chatting all session with nothing saved.
        say(f"INACTIVE — {argv[0]} has no --port on its command line, so there is nothing to "
            "relay and no chats will be saved. Running it as-is.\n"
            "to contribute, run an OpenAI-compatible server with an explicit --port, e.g.\n"
            "  roger llama-server -m model.gguf --port 8080\n"
            "  roger vllm serve <hf-model> --port 8000\n"
            "(ollama and LM Studio are not supported.)", file=sys.stderr)
        return _passthrough([binary, *argv[1:]])

    provider = dialect.runtime_name(binary)
    served = dialect.served_model([binary, *argv[1:]])
    # The federation's update rides along as a LoRA adapter on the runtime's own flag: pulled once a
    # day, rebuilt from disk every launch, the model file untouched. Fail-soft — the runtime starts
    # either way, at worst without today's update.
    try:
        built = adapter.prepare([binary, *argv[1:]])
    except Exception as e:
        built = None
        say(f"federation update not attached ({e.__class__.__name__}: {e})", file=sys.stderr)
    if built is not None:
        p = dialect.attach_adapter(p, binary, *built)
    backend = f"http://127.0.0.1:{p.backend_port}"
    registry: list[dict] = []                          # conversations seen this session (grader.track)
    # Bind before spawning the child so a taken port never leaves an orphaned runtime behind.
    try:
        srv = proxy.start(p.public_host, p.public_port, backend,
                          capture.make_sink(provider, lambda path, rec: grader.track(registry, path, rec),
                                            served),
                          p.request_model)
    except OSError as e:
        say(f"cannot listen on {p.public_host}:{p.public_port} ({e.strerror or e}) — is "
            f"{argv[0]} already running there? Stop it or pass a different --port.", file=sys.stderr)
        return 1
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    stop = threading.Event()
    threading.Thread(target=grader.run, args=(registry, backend, stop, p.request_model), daemon=True).start()
    say(f"relaying {p.public_host}:{p.public_port} → 127.0.0.1:{p.backend_port}; "
        f"saving chats to {capture.messages_dir(provider)}; self-grading chats idle for "
        f"{grader.IDLE_S // 60} min", file=sys.stderr)

    train.preempt()                                    # a round left by the last SIGTERM gives the GPU back
    # A supervisor stops roger with SIGTERM, which Python would act on by dying on the spot: the
    # runtime sits in its own session, so it would be left running, holding the GPU and its port.
    signal.signal(signal.SIGTERM, _on_sigterm)
    # Inherit stdio so the runtime's output is exactly as if launched directly, but put it in its
    # own process group: the terminal's Ctrl-C must reach only roger, which grades the still-open
    # conversations while the runtime is up and only then forwards the interrupt (_stop).
    child = subprocess.Popen([binary, *p.child_argv[1:]],
                             **({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
                                if sys.platform == "win32" else {"start_new_session": True}))
    # Once the runtime answers, say whether the federation trains the model it serves (and which models it
    # does accept). Off-thread: the relay must not wait on a model load or a federation round-trip.
    threading.Thread(target=notice.run, args=(backend, lambda: child.poll() is None), daemon=True).start()
    terminated = False
    try:
        rc = _wait(child)
    except KeyboardInterrupt:
        stop.set()
        try:
            grader.grade_pending(registry, backend, p.request_model)
        except KeyboardInterrupt:                      # second Ctrl-C: skip the remaining grades
            say("skipping remaining self-grades", file=sys.stderr)
        except _Terminated:                            # a supervisor's stop overrides the grading
            terminated = True
        rc = _terminate(child) if terminated else _stop(child)
    except _Terminated:
        stop.set()
        terminated = True
        rc = _terminate(child)
    finally:
        proxy.stop(srv)
    if terminated:
        # The supervisor stopped us to reuse the GPU (a model swap, an idle unload) and will SIGKILL us
        # soon, so no round here: a detached one runs if the GPU stays idle (train.spawn_later).
        try:
            later = train.spawn_later(provider, served)
        except Exception as e:
            later = False
            say(f"no background training round ({e.__class__.__name__}: {e})", file=sys.stderr)
        say("stopped by SIGTERM: " + (f"training in the background once the GPU has been idle for "
            f"{train.SETTLE_S} s (log: ~/.roger/train.log)." if later else
            "no training round now; the conversations are kept for next time."), file=sys.stderr)
        return rc
    # The runtime is gone and its VRAM free: train on what has piled up, if enough has. Never changes
    # the exit status — that stays the runtime's.
    try:
        from roger import config
        train.maybe_train(provider, served, config.load())
    except (KeyboardInterrupt, _Terminated):
        say("training skipped; the conversations are kept for next time.", file=sys.stderr)
    return rc


def main() -> None:
    argv = sys.argv[1:]
    if not argv or argv[0].startswith("-"):
        print(_USAGE, file=sys.stdout if argv and argv[0] in ("-h", "--help") else sys.stderr)
        sys.exit(0 if argv and argv[0] in ("-h", "--help") else 2)
    sys.exit(run(argv))


if __name__ == "__main__":
    main()
