"""Bounded, process-wide caches for immutable viewer inputs and derived results."""
from collections import OrderedDict
from pathlib import Path
import pickle
from threading import Lock

import streamlit as st

import data
import workspace
from strategy_loader import strategy_tree
from result_statistics import record_baseline


def file_identity(path):
    path = Path(path).resolve()
    stat = path.stat()
    return str(path), stat.st_mtime_ns, stat.st_size, stat.st_ino


class FileCache:
    def __init__(self, limit):
        self.limit = limit
        self.entries = OrderedDict()
        self.lock = Lock()

    def get(self, identity, loader, refresh=False):
        filename = identity[0]
        with self.lock:
            current = self.entries.pop(filename, None)
            if refresh or current is None or current[0] != identity:
                # Evict before loading so an old KBar generation is not retained during deserialization.
                del current
                if len(self.entries) >= self.limit:
                    self.entries.popitem(last=False)
                current = (identity, loader(filename))
            self.entries[filename] = current
            return current

    def clear(self):
        with self.lock:
            self.entries.clear()


class RecentAnalysis:
    def __init__(self):
        self.hot = set()
        self.entries = {}
        self.lock = Lock()

    def configure(self, snapshot):
        hot = set()
        for mode in ('short', 'long'):
            history = data.history_for_mode(snapshot, mode)
            baseline = record_baseline(history)
            hot.update(item['created_at'] for item in history[:20])
            if baseline is not None:
                hot.add(baseline['created_at'])
        with self.lock:
            if hot != self.hot:
                self.entries = {key: value for key, value in self.entries.items() if key in hot}
                self.hot = hot

    def get(self, run, records, key, build):
        with self.lock:
            if run in self.hot:
                previous, options = self.entries.get(run, (records, OrderedDict()))
                if previous is not records and not previous.equals(records):
                    options = OrderedDict()
                self.entries[run] = records, options
                if key in options:
                    options.move_to_end(key)
                    return options[key]
                value = build()
                if isinstance(key, tuple) and key[0] == 'kbar-panels':
                    windows = [cached for cached in options if isinstance(cached, tuple) and cached[0] == key[0]]
                    if len(windows) >= 2:
                        del options[windows[0]]
                options[key] = value
                if len(options) > 48:
                    options.popitem(last=False)
                return value
        return build()

    def clear(self):
        with self.lock:
            self.entries.clear()


@st.cache_resource(max_entries=3, show_spinner=False)
def recent_analysis(snapshot_path):
    return RecentAnalysis()


def run_analysis(result, kind, build):
    cache = result.get('_analysis_cache')
    return cache.get(result['created_at'], result['Records'], kind, build) if cache is not None else build()


@st.cache_resource(show_spinner=False)
def _files():
    return FileCache(2), FileCache(4), FileCache(1)


def snapshot_header(path, refresh=False):
    path = str(Path(path).resolve())
    writes = snapshot_writes()
    cache = _files()[0]
    with writes.lock:
        if not refresh and any(str(job['path']) == path for job in writes.jobs.values()):
            with cache.lock:
                current = cache.entries.get(path)
            if current is not None:
                return current
        identity = data.snapshot_identity(path)
    if identity is not None:
        return cache.get(identity, lambda filename: data.load_snapshot(filename, include_bars=False), refresh)


def advance_snapshot(path, result, limit, receipt):
    if not receipt or not receipt.get('after'):
        return
    before = tuple(receipt['before']) if receipt.get('before') is not None else None
    after = tuple(receipt['after'])
    cache = _files()[0]
    filename = str(path)
    with cache.lock:
        current = cache.entries.get(filename)
        if (current[0] if current else None) != before:
            return
        cache.entries[filename] = after, data.project_snapshot(result, current[1] if current else None, limit)
        cache.entries.move_to_end(filename)
        if len(cache.entries) > cache.limit:
            cache.entries.popitem(last=False)


class SnapshotWrites:
    def __init__(self):
        self.jobs = {}
        self.lock = Lock()

    def register(self, save_id, job):
        with self.lock:
            self.jobs[save_id] = job

    def for_path(self, path):
        with self.lock:
            return {key: job for key, job in self.jobs.items() if job['path'] == path}

    def reconcile(self, path):
        finished = {}
        with self.lock:
            for key, job in list(self.jobs.items()):
                status = job['worker'].snapshot_save(key)
                if not status['pending']:
                    if job['result'] is not None:
                        advance_snapshot(job['path'], job['result'], job['limit'], status.get('receipt'))
                    if job['path'] == path:
                        finished[key] = status
                    del self.jobs[key]
        return finished


@st.cache_resource(show_spinner=False)
def snapshot_writes():
    return SnapshotWrites()


@st.cache_resource(show_spinner=False)
def _live_market():
    return FileCache(4)


def _market_key(snapshot_path, result):
    path = (Path(snapshot_path).resolve().parent / result['bars_file']).resolve()
    scale = (result['metadata'].get('positions') or {}).get('primary_scale')
    return str(path), result['mode'], scale


def remember_live_market(snapshot_path, result):
    if '_viewer_market' in result:
        _live_market().get((_market_key(snapshot_path, result),), lambda _: result['_viewer_market'])


def live_market(snapshot_path, result):
    if not snapshot_path or not result.get('bars_file'):
        return {}
    cache = _live_market()
    with cache.lock:
        current = cache.entries.get(_market_key(snapshot_path, result))
        if current:
            return current[1]
    return {}


def strategy_source(path, refresh=False):
    def load(filename):
        source, _, digest, classes = workspace.read_workspace(filename)
        strategy_tree(filename, source)
        return digest, classes

    return _files()[1].get(file_identity(path), load, refresh)[1]


def read_bars(*identity):
    def load(filename):
        with open(filename, 'rb') as stream:
            return pickle.load(stream)

    return _files()[2].get(identity, load)[1]


def release_viewer_data(snapshot_path):
    _files()[2].clear()
    recent_analysis(str(Path(snapshot_path).resolve())).clear()


class WorkerSlot:
    def __init__(self, factory):
        self.worker = factory()
        self.lock = Lock()
        self.control = Lock()
        self.owner = None

    def acquire(self, owner):
        if not self.lock.acquire(blocking=False):
            return False
        with self.control:
            self.owner = owner
        return True

    def release(self):
        with self.control:
            self.owner = None
            self.lock.release()

    def cancel(self, owner):
        with self.control:
            if self.owner is owner:
                cancel_worker(self.worker)


def cancel_worker(worker):
    worker.cancel() if hasattr(worker, 'cancel') else worker.close()


@st.cache_resource(max_entries=1, show_spinner=False)
def worker_slot(identity, _factory):
    return WorkerSlot(_factory)
