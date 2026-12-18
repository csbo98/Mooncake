# Copyright 2026 KVCache.AI
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Check how batch_async_arrays_bench.py waits for its loopback target.

A fake ``mooncake.engine`` lets the real script run as both the loopback
initiator and its target subprocess without RDMA hardware or a built engine.
"""

from __future__ import annotations

import importlib.util
import os
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "example" / "batch_async_arrays_bench.py"
READY_TIMEOUT_S = 2.0
WATCHDOG_S = 15.0
# More than a default Linux pipe buffer, so an unread stderr pipe would stall.
FAKE_STDERR_BYTES = 200 * 1024

linux_only = unittest.skipUnless(
    sys.platform.startswith("linux"), "MemoryPool uses Linux-only mmap flags"
)

FAKE_ENGINE = textwrap.dedent(
    """
    import os
    import subprocess
    import sys
    import time

    STATE_DIR = os.environ["FAKE_ENGINE_STATE_DIR"]
    BEHAVIOR = os.environ["FAKE_TARGET_BEHAVIOR"]
    IS_TARGET = "--mode=target" in sys.argv


    def _record(name, value=""):
        with open(os.path.join(STATE_DIR, name), "w") as f:
            f.write(value)


    def _write_stderr_filler():
        line = "x" * 1023 + "\\n"
        sys.stderr.write(line * (int(os.environ["FAKE_STDERR_BYTES"]) // len(line)))
        sys.stderr.flush()


    if IS_TARGET:
        _record("target.pid", str(os.getpid()))
        if BEHAVIOR == "silent":
            time.sleep(600)
        elif BEHAVIOR == "partial_line":
            sys.stdout.write('TARGET_READY:{"server_name": ')
            sys.stdout.flush()
            time.sleep(600)
        elif BEHAVIOR == "closed_stdout":
            sys.stdout.flush()
            os.close(sys.stdout.fileno())
            time.sleep(600)
        elif BEHAVIOR == "early_exit":
            print("fake engine log line", flush=True)
            sys.stderr.write("fake target failure\\n")
            sys.exit(3)
        elif BEHAVIOR == "exit_with_descendant":
            # The descendant inherits stdout and stderr and keeps them open.
            descendant = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(600)"]
            )
            _record("descendant.pid", str(descendant.pid))
            sys.stderr.write("fake target failure\\n")
            sys.stderr.flush()
            # Skip interpreter shutdown, which would warn about the descendant.
            os._exit(5)
        elif BEHAVIOR == "large_stderr_exit":
            _write_stderr_filler()
            sys.stderr.write("fake target failure\\n")
            sys.exit(3)
        elif BEHAVIOR == "large_stderr_ready":
            _write_stderr_filler()
        elif BEHAVIOR == "ready":
            print("fake engine log line", flush=True)


    class TransferOpcode:
        Read = 0
        Write = 1


    class TransferEngine:
        def initialize(self, *args):
            return 0

        def register_memory(self, addr, length):
            return 0

        def unregister_memory(self, addr):
            if IS_TARGET:
                _record("target.stopped")
            return 0

        def get_rpc_port(self):
            return 4242

        def get_first_buffer_address(self, peer):
            _record("initiator.peer", peer)
            return 0
    """
)

# Runs the script's own main() with a shorter readiness deadline.
SHORT_DEADLINE_MAIN = textwrap.dedent(
    """
    import importlib.util
    import sys

    path, timeout_s = sys.argv[1], float(sys.argv[2])
    spec = importlib.util.spec_from_file_location("batch_async_arrays_bench", path)
    bench = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = bench
    spec.loader.exec_module(bench)
    bench.TARGET_READY_TIMEOUT_S = timeout_s
    sys.argv = [path, *sys.argv[3:]]
    bench.main()
    """
)


def _load_bench():
    spec = importlib.util.spec_from_file_location("batch_async_arrays_bench", SCRIPT)
    assert spec is not None and spec.loader is not None
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    return bench


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


class LoopbackStartupTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        package = root / "fake" / "mooncake"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("")
        (package / "engine.py").write_text(FAKE_ENGINE)
        self.fake_path = str(root / "fake")
        self.state = root / "state"
        self.state.mkdir()
        self.addCleanup(self._kill_leftover_processes)

    def _recorded_pid(self, name: str) -> int | None:
        pid_file = self.state / f"{name}.pid"
        return int(pid_file.read_text()) if pid_file.exists() else None

    def _kill_leftover_processes(self) -> None:
        for name in ("target", "descendant"):
            pid = self._recorded_pid(name)
            if pid is not None and _alive(pid):
                os.kill(pid, signal.SIGKILL)

    def _run_loopback(
        self, behavior: str, ready_timeout_s: float | None = None
    ) -> tuple[subprocess.CompletedProcess[str], float]:
        if ready_timeout_s is None:
            cmd = [sys.executable, str(SCRIPT)]
        else:
            cmd = [
                sys.executable,
                "-c",
                SHORT_DEADLINE_MAIN,
                str(SCRIPT),
                str(ready_timeout_s),
            ]
        cmd += ["--mode=loopback", "--pool_size_mb=1"]
        python_path = [self.fake_path, os.environ.get("PYTHONPATH", "")]
        env = dict(
            os.environ,
            PYTHONPATH=os.pathsep.join(filter(None, python_path)),
            FAKE_ENGINE_STATE_DIR=str(self.state),
            FAKE_TARGET_BEHAVIOR=behavior,
            FAKE_STDERR_BYTES=str(FAKE_STDERR_BYTES),
            # Report pipes or processes the benchmark leaves unclosed.
            PYTHONWARNINGS="always::ResourceWarning",
        )
        start = time.monotonic()
        try:
            result = subprocess.run(
                cmd,
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=WATCHDOG_S,
            )
        except subprocess.TimeoutExpired:
            self.fail(
                f"loopback startup with a {behavior} target was still running "
                f"after {WATCHDOG_S}s (readiness deadline {ready_timeout_s}s)"
            )
        return result, time.monotonic() - start

    def _assert_no_resource_warning(
        self, result: subprocess.CompletedProcess[str]
    ) -> None:
        self.assertNotIn("ResourceWarning", result.stderr)

    def _assert_times_out_and_stops_target(self, behavior: str) -> None:
        result, elapsed = self._run_loopback(behavior, READY_TIMEOUT_S)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn(
            "RuntimeError: Timed out waiting for local target subprocess",
            result.stderr,
        )
        self.assertGreaterEqual(elapsed, READY_TIMEOUT_S)
        pid = self._recorded_pid("target")
        self.assertIsNotNone(pid, "the fake target never started")
        assert pid is not None
        self.assertFalse(_alive(pid), "the target subprocess was left running")
        self._assert_no_resource_warning(result)

    def test_silent_target_times_out(self) -> None:
        self._assert_times_out_and_stops_target("silent")

    def test_partial_ready_line_times_out(self) -> None:
        self._assert_times_out_and_stops_target("partial_line")

    def test_target_that_closes_stdout_times_out(self) -> None:
        self._assert_times_out_and_stops_target("closed_stdout")

    def test_early_exit_reports_target_stderr(self) -> None:
        result, _ = self._run_loopback("early_exit")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn(
            "RuntimeError: Target exited (3):\nfake target failure\n", result.stderr
        )
        self.assertEqual(result.stdout, "")
        self._assert_no_resource_warning(result)

    def test_exit_is_reported_while_a_descendant_holds_the_pipes(self) -> None:
        result, elapsed = self._run_loopback("exit_with_descendant", READY_TIMEOUT_S)
        self.assertIsNotNone(
            self._recorded_pid("descendant"), "the fake target never started"
        )
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn(
            "RuntimeError: Target exited (5):\nfake target failure\n", result.stderr
        )
        self.assertLess(elapsed, READY_TIMEOUT_S)
        self._assert_no_resource_warning(result)

    def test_large_startup_stderr_before_exit_keeps_a_bounded_tail(self) -> None:
        result, _ = self._run_loopback("large_stderr_exit", READY_TIMEOUT_S)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("RuntimeError: Target exited (3):\n", result.stderr)
        self.assertIn("x" * 1023 + "\n", result.stderr)
        self.assertTrue(
            result.stderr.rstrip("\n").endswith("\nfake target failure"),
            result.stderr[-200:],
        )
        self.assertLess(len(result.stderr), FAKE_STDERR_BYTES // 2)
        self._assert_no_resource_warning(result)

    def _assert_ready_target_is_used_then_stopped(
        self, behavior: str, ready_timeout_s: float | None = None
    ) -> None:
        result, _ = self._run_loopback(behavior, ready_timeout_s)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("Failed to get remote buffer from 127.0.0.1:4242", result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertEqual((self.state / "initiator.peer").read_text(), "127.0.0.1:4242")
        self.assertTrue(
            (self.state / "target.stopped").exists(),
            "the target did not shut down through its SIGTERM handler",
        )
        pid = self._recorded_pid("target")
        assert pid is not None
        self.assertFalse(_alive(pid))
        self._assert_no_resource_warning(result)

    @linux_only
    def test_ready_target_is_used_then_stopped(self) -> None:
        self._assert_ready_target_is_used_then_stopped("ready")

    @linux_only
    def test_large_startup_stderr_does_not_stall_readiness(self) -> None:
        self._assert_ready_target_is_used_then_stopped(
            "large_stderr_ready", READY_TIMEOUT_S
        )


class WaitForTargetReadyTest(unittest.TestCase):
    def test_ready_line_split_across_writes(self) -> None:
        bench = _load_bench()
        child = textwrap.dedent(
            """
            import fcntl
            import sys
            import termios
            import time
            from array import array

            sys.stdout.write("log line\\nTARGET_")
            sys.stdout.flush()
            # Hold back the rest of the line until the reader has drained the
            # pipe (Linux reports a pipe's unread bytes on either end).
            unread = array("i", [0])
            give_up = time.monotonic() + 5
            while time.monotonic() < give_up:
                fcntl.ioctl(1, termios.FIONREAD, unread)
                if unread[0] == 0:
                    break
                time.sleep(0.01)
            sys.stdout.write('READY:{"server_name": "10.0.0.1:1"}\\n')
            sys.stdout.flush()
            time.sleep(600)
            """
        )
        proc = subprocess.Popen(
            [sys.executable, "-c", child],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.addCleanup(proc.stderr.close)
        self.addCleanup(proc.stdout.close)
        self.addCleanup(proc.wait)
        self.addCleanup(proc.kill)
        info = bench._wait_for_target_ready(proc, WATCHDOG_S)
        self.assertEqual(info, {"server_name": "10.0.0.1:1"})


if __name__ == "__main__":
    unittest.main()
