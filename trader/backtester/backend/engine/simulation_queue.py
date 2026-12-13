"""Run simulations independently of website requests and page reloads."""
from collections import OrderedDict, deque
from concurrent.futures import CancelledError, ThreadPoolExecutor
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock
from time import perf_counter, sleep
from uuid import uuid4

from data import clear_history_except_best

LOG_LIMIT = 20_000_000  # 執行紀錄 (print 與錯誤訊息) 最多保留的字數


class BacktestQueue:
    def __init__(self, writes):
        self.writes = writes
        self.lock = Lock()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='backtest')
        self.waiting = deque()
        self.clearing = {}
        self.clear_results = OrderedDict()
        self.active = None
        self.latest = OrderedDict()
        self.draining = False

    def submit(self, workspace, output, worker, options, source):
        with self.lock:
            self.waiting.append(dict(id=uuid4().hex, workspace=workspace, output=output, worker=worker, options=options,
                                     source=source, cancel=Event(), progress={'stage': 'setup', 'reported_at': perf_counter()}))
            self._start_drain()

    def _start_drain(self):
        if not self.draining:
            self.draining = True
            self.executor.submit(self._drain)

    def view(self, path):
        with self.lock:
            queued = sum(job['output'] == path and 'clear_mode' not in job for job in self.waiting)
            active = self.active if self.active and self.active['output'] == path and 'clear_mode' not in self.active else None
            return (active['progress'] if active else None, queued, self.latest.get(path))

    def busy(self):
        with self.lock:
            return bool(self.active or self.waiting)

    def clear_history(self, path, mode, keeper):
        key = path, mode
        with self.lock:
            if key in self.clearing:
                return False
            identifier = uuid4().hex
            # Retention in earlier queued writes may unlink this generation.
            backup = None
            if reference := keeper.get('bars_file'):
                original = (path.parent/reference).resolve()
                if original.parent == (path.parent/(path.stem+'.kbars')).resolve():
                    link = original.with_name(f'{original.name}.clear-{identifier}')
                    try:
                        os.link(original, link)
                        backup = link
                    except OSError:
                        pass
            job = dict(id=identifier, output=path, clear_mode=mode, keeper=keeper, backup=backup)
            self.clearing[key] = job
            self.waiting.append(job)
            self._start_drain()
            return True

    def history_changes(self, path):
        with self.lock:
            clearing = {mode: job['keeper'] for (output, mode), job in self.clearing.items() if output == path}
            return clearing, self.clear_results.get(path)

    def stop(self, path):
        with self.lock:
            self.waiting = deque(job for job in self.waiting if job['output'] != path or 'clear_mode' in job)
            if self.active and self.active['output'] == path and 'clear_mode' not in self.active:
                self.active['cancel'].set()
                worker = self.active['worker']
                if hasattr(worker, 'cancel'):
                    worker.cancel()
                else:
                    worker.close()

    def _drain(self):
        while True:
            with self.lock:
                if not self.waiting:
                    self.draining = False
                    return
                job = self.active = self.waiting.popleft()
            if 'clear_mode' in job:
                self._clear_history(job)
                continue
            try:
                outcome = self._execute(job)
            except Exception as error:
                outcome = {'error': str(error), 'log': ''}
            outcome.update(id=job['id'], workspace=job['workspace'], mode=job['options']['mode'])
            with self.lock:
                self.latest[job['output']] = outcome
                self.latest.move_to_end(job['output'])
                if len(self.latest) > 8:
                    self.latest.popitem(last=False)
                self.active = None

    def _clear_history(self, job):
        path, mode = job['output'], job['clear_mode']
        result = {'id': job['id'], 'mode': mode}
        try:
            # Jobs ahead of the clear have all published their write tickets.
            # Later simulations cannot start until this mutation commits.
            deadline = perf_counter()+1800
            while any(item['worker'].snapshot_save(key)['pending']
                      for key, item in self.writes.for_path(path).items()):
                if perf_counter() >= deadline:
                    raise TimeoutError('等候背景儲存逾時')
                sleep(.05)
            result.update(clear_history_except_best(path, mode, retained=job['keeper'], bars_backup=job['backup']))
        except Exception as error:
            result['error'] = str(error)
        finally:
            if job['backup'] is not None:
                try:
                    job['backup'].unlink(missing_ok=True)
                except OSError:
                    pass
            with self.lock:
                self.clear_results[path] = result
                self.clear_results.move_to_end(path)
                if len(self.clear_results) > 8:
                    self.clear_results.popitem(last=False)
                self.clearing.pop((path, mode))
                self.active = None

    def _execute(self, job):
        started = perf_counter()
        worker, output, options = job['worker'], job['output'], job['options']

        def progress(**event):
            if job['cancel'].is_set():
                raise CancelledError()
            if event.get('stage') == 'heartbeat':
                return
            reported_at = perf_counter()
            with self.lock:
                job['progress'] = {**event, 'mode': options['mode'], 'wall_elapsed': reported_at-started,
                                   'reported_at': reported_at}

        outcome = {}
        with TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
            log = Path(temporary)/'run.log'
            try:
                if hasattr(type(worker), 'execute_queued'):
                    result = worker.execute_queued(job['workspace'], output, log, job['source'], progress=progress, **options)
                else:
                    arguments = {key: value for key, value in options.items() if key != 'mode'}
                    result = worker.execute(job['workspace'], output, options['mode'], log, progress=progress, **arguments)
                result['timings']['request_total'] = perf_counter()-started
                live = result.pop('viewer_result', None)
                outcome.update(profile=result, live=live)
                if result.get('save_id'):
                    self.writes.register(result['save_id'], dict(path=output, worker=worker, result=live,
                                                               mode=options['mode'], limit=options['history_limit']))
            except CancelledError:
                outcome['stopped'] = True
            except Exception as error:
                outcome['error'] = str(error)
            try:
                # 策略腳本的 print 與錯誤訊息全部保留，網頁「執行紀錄」逐行顯示；只有極端大量 (超過 LOG_LIMIT 字) 才保留最後一段
                text = log.read_text(encoding='utf-8', errors='replace')
                if len(text) > LOG_LIMIT:
                    text = f'…前面 {len(text)-LOG_LIMIT:,} 字已省略 (執行紀錄上限 {LOG_LIMIT:,} 字)\n' + text[-LOG_LIMIT:]
                outcome['log'] = text
            except OSError:
                outcome['log'] = ''
        return outcome
