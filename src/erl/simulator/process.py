"""One NeTrainSim process in interactive mode (-I): send a command, read the state."""

import contextlib
import os
import queue
import subprocess
import threading
from pathlib import Path
from typing import IO

from erl.simulator.protocol import encode_command, parse_state_line

READ_TIMEOUT_S = 30.0


class SimulatorProcess:
    """A running simulator. Each send() advances it one simulated second.

    The simulator's stderr goes to <logs_dir>/netrainsim_stderr_<pid>.log: one file per
    worker process (8 parallel envs would otherwise clobber a shared file), truncated
    at each start so it holds only the current episode's stderr."""

    def __init__(
        self,
        binary: str,
        nodes_file: str,
        links_file: str,
        trains_file: str,
        logs_dir: str | Path,
        output_dir: str = "",
    ):
        self._command = [
            binary,
            "-n",
            nodes_file,
            "-l",
            links_file,
            "-t",
            trains_file,
            "-p",
            "1.0",
            "-I",
        ]
        if output_dir:
            # NeTrainSim refuses an -o folder that does not exist yet
            os.makedirs(output_dir, exist_ok=True)
            self._command += ["-o", output_dir]
        self._logs_dir = Path(logs_dir)
        self._proc: subprocess.Popen | None = None
        self._out_queue: queue.Queue | None = None
        self._stderr_log: IO[str] | None = None

    @property
    def running(self) -> bool:
        return self._proc is not None

    def start(self) -> None:
        os.makedirs(self._logs_dir, exist_ok=True)
        stderr_path = self._logs_dir / f"netrainsim_stderr_{os.getpid()}.log"
        self._stderr_log = open(stderr_path, "w")  # noqa: SIM115 — closed in close()
        self._proc = subprocess.Popen(
            self._command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_log,
            text=True,
            bufsize=1,
        )
        # Dedicated reader thread → queue. A select()-on-fd + buffered readline() combo
        # can deadlock: one OS read may pull several lines into Python's buffer, then
        # the next select() blocks on an empty fd while the wanted line sits in the
        # buffer, and the watchdog kills a healthy episode. The thread does blocking
        # readlines (immune to that race); EOF → None.
        self._out_queue = queue.Queue()
        threading.Thread(target=self._drain_stdout, args=(self._proc, self._out_queue), daemon=True).start()

    @staticmethod
    def _drain_stdout(proc: subprocess.Popen, out_queue: queue.Queue) -> None:
        try:
            for line in proc.stdout or ():
                out_queue.put(line)
        except ValueError, OSError:
            pass  # stream closed during shutdown
        out_queue.put(None)  # EOF sentinel

    def send(self, command: dict) -> dict:
        """Send one command; return the state after the simulated second."""
        if self._proc is None or self._proc.stdin is None or self._out_queue is None:
            raise RuntimeError("Interactive simulator process is not running.")
        try:
            self._proc.stdin.write(encode_command(command))
            self._proc.stdin.flush()
        except BrokenPipeError as exc:
            raise RuntimeError("Simulator stdin pipe is closed.") from exc

        while True:
            try:
                line = self._out_queue.get(timeout=READ_TIMEOUT_S)
            except queue.Empty:
                rc = self._proc.poll()
                raise RuntimeError(
                    f"Simulator stalled: no output for {READ_TIMEOUT_S}s "
                    f"(returncode={rc}). Check logs/netrainsim_stderr_<pid>.log"
                ) from None
            if line is None:
                rc = self._proc.poll()
                raise RuntimeError(
                    f"Simulator terminated before returning state "
                    f"(returncode={rc}). Check logs/netrainsim_stderr_<pid>.log"
                )
            state = parse_state_line(line)
            if state is not None:
                return state

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin and not self._proc.stdin.closed:
                    self._proc.stdin.close()
                # EOF (or arrival) ends the simulator loop, after which it writes its
                # trainSummary file. Let it exit on its own; terminate() is only the
                # fallback for a hung process — calling it at once killed the
                # simulator before the summary was written.
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            finally:
                if self._proc.poll() is None:
                    self._proc.terminate()
                    try:
                        self._proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        self._proc.kill()
                        self._proc.wait(timeout=5)
                self._proc = None
        if self._stderr_log is not None:
            with contextlib.suppress(OSError):
                self._stderr_log.close()
            self._stderr_log = None
