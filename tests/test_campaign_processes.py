"""scripts/campaign_processes.py finds the campaign by its scripts, so stopping it
reaches the Python processes below Git-bash subshells, whose Windows parent
links break, and the wrapper's own check does not count the wrapper itself."""
import importlib.util
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

import psutil
import pytest

ROOT = Path(__file__).resolve().parent.parent
TOOL = ROOT / "scripts" / "campaign_processes.py"
BASH = shutil.which("bash") or r"C:\Program Files\Git\bin\bash.exe"


def _mod():
    spec = importlib.util.spec_from_file_location("campaign_processes", TOOL)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.mark.parametrize("cmdline, expected", [
    (["bash.exe", "scripts/run_campaign_detached.sh", "sweeps", "lama"], True),
    (["C:\\Program Files\\Git\\usr\\bin\\bash.exe", "results\\campaign_snapshot.sh", "sweeps"], True),
    (["bash", "--norc", "results/campaign_snapshot.sh"], True),
    # the login shell that starts the wrapper, and any shell that only mentions it
    (["bash.exe", "-lc", "bash '/b/paper2_recon/scripts/run_campaign_detached.sh' sweeps"], False),
    (["bash.exe", "-c", "grep -n x scripts/run_campaign_detached.sh"], False),
    (["bash.exe", "scripts/run_round2_campaign.sh"], False),
    (["bash.exe"], False),
    ([], False),
])
def test_a_process_counts_when_it_runs_one_of_the_scripts(cmdline, expected):
    assert _mod().runs_script(cmdline, ("run_campaign_detached.sh", "campaign_snapshot.sh")) is expected


def test_a_stage_run_outside_the_wrapper_is_campaign_too():
    # a stage started directly (bash scripts/run_round2_campaign.sh downstream)
    # writes the same outputs: stop must reach it and a wrapper must not start beside it
    m = _mod()
    assert m.runs_script(["bash.exe", "scripts/run_round2_campaign.sh", "downstream"], m.SCRIPTS)


def _wait_for(path: Path, timeout=60.0) -> str:
    end = time.time() + timeout
    while time.time() < end:
        if path.exists() and path.read_text().strip():
            return path.read_text()
        time.sleep(0.2)
    raise AssertionError(f"{path} never appeared")


def _scripts(tmp_path: Path):
    """A fake wrapper that starts a fake campaign script with bash, which runs a
    Python process in a subshell, which starts a Python child: the shape of the
    real wrapper -> snapshot -> sweep -> workers tree."""
    tag = uuid.uuid4().hex[:8]
    wrapper, snapshot = f"fake_wrapper_{tag}.sh", f"fake_snapshot_{tag}.sh"
    pids = tmp_path / "pids.txt"
    sweep = tmp_path / "sweep.py"
    sweep.write_text(
        "import subprocess, sys, time\n"
        "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])\n"
        f"open(r'{pids}', 'w').write(f'{{__import__(\"os\").getpid()}} {{c.pid}}')\n"
        "time.sleep(600)\n", encoding="utf-8")
    py = Path(sys.executable).as_posix()
    (tmp_path / snapshot).write_text(f'( "{py}" "{sweep.as_posix()}" )\nwait\n', encoding="utf-8", newline="\n")
    (tmp_path / wrapper).write_text(f'bash "{snapshot}"\n', encoding="utf-8", newline="\n")
    return (wrapper, snapshot), pids


# Children get no handle of pytest's: an inherited stdin can be invalid under
# pytest's capture on Windows, and an orphan holding stdout keeps the run open.
QUIET = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}


def _cli(*args, cwd=None):
    return subprocess.run([sys.executable, str(TOOL), *args], cwd=cwd, stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=120)


def test_stop_reaches_the_python_processes_below_the_bash_subshells(tmp_path):
    names, pids = _scripts(tmp_path)
    top = subprocess.Popen([BASH, names[0]], cwd=tmp_path, **QUIET)
    try:
        sweep, worker = (int(x) for x in _wait_for(pids).split())
        status = _cli("status", "--scripts", *names)
        assert status.returncode == 0, status
        assert str(sweep) in status.stdout and str(worker) in status.stdout

        stop = _cli("stop", "--scripts", *names)
        assert stop.returncode == 0, stop
        for pid in (sweep, worker):
            assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
        assert _cli("status", "--scripts", *names).returncode == 1
    finally:
        if top.poll() is None:
            top.kill()
        for p in psutil.process_iter(["cmdline"]):
            if any(n in " ".join(p.info["cmdline"] or []) for n in names) or str(tmp_path) in " ".join(p.info["cmdline"] or []):
                p.kill()


def _cleanup(top, names, tmp_path):
    """Kill whatever a test started, suspended or not: a suspended process left
    behind never ends. The fake sweep names tmp_path with forward slashes."""
    if top.poll() is None:
        top.kill()
    marks = (*names, str(tmp_path), tmp_path.as_posix())
    left: dict[int, psutil.Process] = {}
    for p in psutil.process_iter(["cmdline"]):
        if any(m in " ".join(p.info["cmdline"] or []) for m in marks):
            try:
                left[p.pid] = p
                left.update((c.pid, c) for c in p.children(recursive=True))
            except psutil.Error:
                pass
    for p in left.values():
        try:
            p.resume()
            p.kill()
        except psutil.Error:
            pass


def test_pause_suspends_every_process_and_resume_continues_them(tmp_path):
    names, pids = _scripts(tmp_path)
    top = subprocess.Popen([BASH, names[0]], cwd=tmp_path, **QUIET)
    try:
        sweep, worker = (int(x) for x in _wait_for(pids).split())
        pause = _cli("pause", "--scripts", *names)
        assert pause.returncode == 0, pause
        assert {psutil.Process(p).status() for p in (sweep, worker)} == {psutil.STATUS_STOPPED}
        status = _cli("status", "--scripts", *names)
        assert status.returncode == 0, status
        assert f"{sweep} {psutil.STATUS_STOPPED} " in status.stdout and f"{worker} {psutil.STATUS_STOPPED} " in status.stdout

        resume = _cli("resume", "--scripts", *names)
        assert resume.returncode == 0, resume
        for pid in (sweep, worker):
            assert psutil.Process(pid).status() != psutil.STATUS_STOPPED
    finally:
        _cleanup(top, names, tmp_path)


def test_a_paused_campaign_script_does_not_go_on_to_its_next_step(tmp_path):
    # Git bash reports itself running even when suspended, so the test watches it work:
    # a script that counts, one step (a sleep child) at a time
    tag = uuid.uuid4().hex[:8]
    name, counter = f"fake_wrapper_{tag}.sh", tmp_path / "counter.txt"
    (tmp_path / name).write_text('i=0\nwhile true; do i=$((i+1)); echo $i > counter.txt; sleep 0.2; done\n',
                                 encoding="utf-8", newline="\n")
    top = subprocess.Popen([BASH, name], cwd=tmp_path, **QUIET)
    try:
        _wait_for(counter)
        assert _cli("pause", "--scripts", name).returncode == 0
        time.sleep(0.5)
        held = counter.read_text().strip()
        time.sleep(1.5)
        assert counter.read_text().strip() == held                     # no step while paused

        assert _cli("resume", "--scripts", name).returncode == 0
        time.sleep(1.5)
        assert int(counter.read_text().strip()) > int(held)
    finally:
        _cleanup(top, [name], tmp_path)


@pytest.mark.parametrize("action", ["pause", "resume"])
def test_pause_and_resume_say_so_when_nothing_runs(action):
    tag = uuid.uuid4().hex[:8]
    r = _cli(action, "--scripts", f"fake_wrapper_{tag}.sh")
    assert r.returncode == 1 and "no campaign process running" in r.stdout


def test_a_campaign_script_checking_for_another_campaign_does_not_count_itself(tmp_path):
    tag = uuid.uuid4().hex[:8]
    me, other = f"fake_wrapper_{tag}.sh", f"fake_snapshot_{tag}.sh"
    result = tmp_path / "status.txt"
    py, tool = Path(sys.executable).as_posix(), TOOL.as_posix()
    (tmp_path / me).write_text(
        f'"{py}" "{tool}" status --scripts {me} {other} > /dev/null\necho $? > status.txt\n',
        encoding="utf-8", newline="\n")
    (tmp_path / other).write_text("sleep 600\n", encoding="utf-8", newline="\n")

    subprocess.run([BASH, me], cwd=tmp_path, timeout=120, **QUIET)
    assert result.read_text().strip() == "1"                 # alone: nothing else is running

    running = subprocess.Popen([BASH, other], cwd=tmp_path, **QUIET)
    try:
        time.sleep(1.0)
        subprocess.run([BASH, me], cwd=tmp_path, timeout=120, **QUIET)
        assert result.read_text().strip() == "0"             # the other campaign is seen
    finally:
        if running.poll() is None:
            running.kill()
        _cli("stop", "--scripts", other)
