"""A per-browser-session worker with JSON requests and a reusable feature cache."""
from contextlib import redirect_stdout, redirect_stderr
import json
import os
from pathlib import Path
from queue import Queue, Empty
import subprocess
import sys
from threading import Thread, Lock
import traceback
import weakref
import time
import tempfile
import uuid
from concurrent.futures import CancelledError


def stop_process(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
    for stream in (process.stdin, process.stdout):
        if stream:
            stream.close()


class BacktestWorker:
    protocol_version = 13

    def __init__(self, legacy_workspace=False):
        self.legacy_workspace = legacy_workspace
        self.process = None
        self.responses = Queue()
        self.lock = Lock()
        self.finalizer = None
        self.control_directory = tempfile.TemporaryDirectory(prefix='backtest-control-')
        self.cancel_path = None
        self.pending_response = False

    def cancel(self):
        """Stop this request at a progress boundary, retaining the worker's features."""
        if self.cancel_path is not None:
            self.cancel_path.touch(exist_ok=True)

    def _drain_cancelled(self, timeout, progress=None):
        if not self.pending_response:
            return
        deadline = time.monotonic()+timeout
        try:
            while True:
                try:
                    response = self.responses.get(timeout=max(.001, min(.2, deadline-time.monotonic())))
                except Empty:
                    if time.monotonic() >= deadline:
                        raise
                    if progress:
                        progress(stage='heartbeat')
                    continue
                if response.get('event') != 'progress':
                    break
        except Empty:
            self.close()
            raise TimeoutError('前次回測未回應停止要求，已結束程序；請重新執行')
        self.pending_response = False
        if self.cancel_path is not None:
            self.cancel_path.unlink(missing_ok=True)
        self.cancel_path = None

    def close(self):
        self.process = None
        if self.finalizer is not None and self.finalizer.alive:
            self.finalizer()
        self.finalizer = None
        self.pending_response = False
        if self.cancel_path is not None:
            self.cancel_path.unlink(missing_ok=True)
        self.cancel_path = None

    def _start(self):
        self.responses = Queue()
        self.process = subprocess.Popen(
            [sys.executable, '-u', str(Path(__file__).resolve()), '--serve'],
            cwd=Path(__file__).resolve().parents[2], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding='utf-8',
            env={**os.environ, 'PYTHONIOENCODING': 'utf-8'},
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        process, responses = self.process, self.responses
        self.finalizer = weakref.finalize(self, stop_process, process)

        def read_responses():
            try:
                for line in process.stdout:
                    try:
                        responses.put(json.loads(line))
                    except json.JSONDecodeError:
                        continue
            except (ValueError, OSError):
                pass
            finally:
                responses.put({'ok': False, 'error': '回測程序已結束，下一次會重新初始化'})

        Thread(target=read_responses, daemon=True).start()

    def execute(self, workspace, output, mode, log_path, fresh_data=False, timeout=1800, progress=None, history_limit=5, validation=None):
        with self.lock:
            self._drain_cancelled(timeout, progress)
            # A forced reload restarts imports too, rather than retaining stale modules.
            if fresh_data or self.process is None or self.process.poll() is not None:
                self.close()
                self._start()
            self.cancel_path = Path(self.control_directory.name)/(uuid.uuid4().hex+'.cancel')
            request = dict(workspace=str(workspace), output=str(output), mode=mode,
                           log_path=str(log_path), fresh_data=fresh_data, history_limit=history_limit,
                           legacy_workspace=self.legacy_workspace, cancel_path=str(self.cancel_path))
            if validation is not None:
                request['validation'] = validation
            try:
                self.process.stdin.write(json.dumps(request)+'\n')
                self.process.stdin.flush()
                deadline = time.monotonic()+timeout
                while True:
                    try:
                        response = self.responses.get(timeout=max(.001, min(.2, deadline-time.monotonic())))
                    except Empty:
                        if time.monotonic() >= deadline:
                            raise
                        # Yield to Streamlit's stop/rerun request even while feature
                        # loading has not emitted another progress event yet.
                        if progress:
                            progress(stage='heartbeat')
                        continue
                    if response.get('event') != 'progress':
                        break
                    if progress:
                        progress(**{key: value for key, value in response.items() if key != 'event'})
                    if time.monotonic() >= deadline:
                        raise Empty
            except (Empty, OSError, BrokenPipeError):
                self.close()
                raise TimeoutError('回測程序中斷或超時，已清除快取；可重新執行')
            except BaseException:
                # Streamlit interrupts this request on stop. The child unwinds
                # its simulation and keeps its prepared engine alive for reuse.
                self.cancel()
                self.pending_response = True
                raise
            self.cancel_path.unlink(missing_ok=True)
            self.cancel_path = None
            if response.get('cancelled'):
                raise CancelledError(response.get('error', '回測已停止'))
            if not response.get('ok'):
                raise RuntimeError(response.get('error', '回測失敗'))
            return response


def serve():
    from runner import WorkspaceSession
    session = WorkspaceSession()
    protocol = sys.stdout
    def progress(**event):
        protocol.write(json.dumps({'event': 'progress', **event})+'\n')
        protocol.flush()
    for line in sys.stdin:
        request = json.loads(line)
        cancel_path = Path(request.pop('cancel_path'))
        legacy = request.pop('legacy_workspace', False)
        if session.legacy_workspace != legacy:
            session = WorkspaceSession(legacy_workspace=legacy)
        try:
            with open(request.pop('log_path'), 'w', encoding='utf-8') as log:
                with redirect_stdout(log), redirect_stderr(log):
                    try:
                        result = session.execute(**request, progress=progress, cancel_requested=cancel_path.exists)
                    except CancelledError:
                        raise
                    except BaseException:
                        traceback.print_exc()
                        raise
            response = {'ok': True, **result}
        except CancelledError as error:
            response = {'ok': False, 'cancelled': True, 'error': str(error)}
        except BaseException as error:
            response = {'ok': False, 'error': str(error)}
        sys.stdout.write(json.dumps(response)+'\n')
        sys.stdout.flush()


if __name__ == '__main__':
    serve()
