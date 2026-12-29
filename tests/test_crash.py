"""The crash reports: an error nobody caught, and a run that ended without
closing (a native crash, done for real in a child process)."""

import os
import subprocess
import sys


def _env(tmp_path):
    e = dict(os.environ, APPDATA=str(tmp_path), XDG_CONFIG_HOME=str(tmp_path))
    return e


def test_native_crash_is_reported_next_start(tmp_path):
    env = _env(tmp_path)
    crash = ("from ramansuite_app import crash; crash.install(); crash.note('Fitted S_12K'); "
             "import faulthandler; faulthandler._sigsegv()")
    r = subprocess.run([sys.executable, "-c", crash], env=env, capture_output=True, timeout=120)
    assert r.returncode != 0
    check = ("from ramansuite_app import crash; L = crash.install(); "
             "print('REPORT' if L and 'Fitted S_12K' in L['text'] and 'Segmentation fault' in L['text'] "
             "and 'Extension modules' not in L['text'] else 'NONE'); crash.clean_exit(); "
             "print('AGAIN', crash.install())")
    r = subprocess.run([sys.executable, "-c", check], env=env, capture_output=True, text=True, timeout=120)
    assert "REPORT" in r.stdout, r.stdout + r.stderr
    # after a report, a clean close and a new start: nothing to report
    assert "AGAIN None" in r.stdout


def test_uncaught_error_writes_a_report(tmp_path):
    env = _env(tmp_path)
    code = ("import sys; from ramansuite_app import crash; crash.install(); seen = []\n"
            "crash.offer = lambda r, **k: seen.append(r)\n"
            "try:\n    1/0\nexcept Exception:\n    crash._on_error(*sys.exc_info())\n"
            "print(seen[0]['why'].splitlines()[0]); print(seen[0]['path'].is_file()); crash.clean_exit()")
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert "ZeroDivisionError: division by zero" in r.stdout, r.stdout + r.stderr
    assert "True" in r.stdout


def test_failure_at_start_is_reported(tmp_path):
    env = _env(tmp_path)
    code = ("from ramansuite_app import crash\n"
            "try:\n    raise RuntimeError('could not start')\n"
            "except RuntimeError as e:\n    crash.fatal(e, show=False)\n"
            "import glob, os\n"
            "f = sorted(glob.glob(os.path.join(str(crash.folder()), 'crash_*.txt')))[-1]\n"
            "print('stopped' if 'RuntimeError: could not start' in open(f, encoding='utf-8').read() else 'missing')")
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert "stopped" in r.stdout, r.stdout + r.stderr
