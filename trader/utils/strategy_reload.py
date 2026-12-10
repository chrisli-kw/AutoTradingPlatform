'''監控中無縫切換策略版本

背景 thread 每隔幾秒檢查 trader/scripts 的 git 狀態。工作目錄沒有任何未 commit 的修改、
HEAD 連續兩次相同，且 HEAD 中的策略檔內容與執行中的版本不同時，就在背景：
  1. 從 git 物件 (git show HEAD:...) 讀取新版原始碼並載入成新模組，建立新的 StrategyConfig
  2. 用新版 add_features 重新計算受影響週期的 K 棒特徵 (以當下的 K 棒表複本計算)
準備好之後，主迴圈在兩輪監控之間呼叫 apply_if_ready()：沒有尚未回報的委託、
且 K 棒表在準備期間沒有被換過，就在報價 lock 內一次替換策略物件與 K 棒表 (只做指標賦值)。
K 棒表若已被換過 (跨分鐘更新)，背景會以最新的表重算後再切換。

執行狀態 (部位、停損停利價、暫存資料等 instance 屬性) 沿用舊物件；新版的類別屬性 (參數) 生效。
需要重新啟動才能套用的變更只通知、不切換：新增或刪除策略檔、Targets/market/mode 改變。
StrategySet 以外的 .py (TaskList.py、utils.py 等) 變更也只通知，因為它們在啟動時才載入。
'''
import os
import sys
import time
import types
import hashlib
import logging
import threading
import subprocess
from pathlib import PurePosixPath, Path

from ..config import StrategyList, StrategyHotReloadInterval
from .objects.data import TradeData

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / 'scripts'
PACKAGE = 'trader.scripts.StrategySet'
RESTART_ONLY_ATTRS = ('Targets', 'market', 'mode')


def source_digest(source: bytes) -> str:
    '''行尾統一成 LF 再計算，避免 Windows 工作目錄 CRLF 與 git 物件 LF 被誤判成不同'''
    return hashlib.sha256(source.replace(b'\r\n', b'\n')).hexdigest()


class GitError(RuntimeError):
    pass


class ScriptsRepo:
    '''trader/scripts 的唯讀 git 操作'''

    def __init__(self, path: Path = SCRIPTS_DIR):
        self.path = Path(path)

    def _run(self, *args) -> bytes:
        kwargs = {}
        if os.name == 'nt':
            kwargs['creationflags'] = subprocess.CREATE_NO_WINDOW
        result = subprocess.run(
            # --no-optional-locks：git status 不順手改寫 .git/index，避免搶 index.lock
            # 讓使用者同時執行的 git commit 失敗，也避免 OneDrive 每次都同步 index
            ['git', '--no-optional-locks', '-C', str(self.path), '-c', 'core.quotePath=false', *args],
            capture_output=True, timeout=15, **kwargs)
        if result.returncode:
            raise GitError(result.stderr.decode('utf-8', 'replace').strip())
        return result.stdout

    def is_own_repo(self) -> bool:
        '''scripts 本身是 git repo；沒有 .git 時 git 會往上找到主專案的 repo，不能用'''
        try:
            top = self._run('rev-parse', '--show-toplevel').decode('utf-8').strip()
        except (GitError, OSError, subprocess.SubprocessError):
            return False      # 不是 git repo，或電腦沒有安裝 git
        return Path(top).resolve() == self.path.resolve()

    def is_clean(self) -> bool:
        '''沒有任何修改、暫存或未追蹤檔案 (.gitignore 排除的除外)'''
        return not self._run('status', '--porcelain', '-z')

    def head(self) -> str:
        return self._run('rev-parse', 'HEAD').decode().strip()

    def subject(self, commit: str) -> str:
        return self._run('log', '-1', '--format=%s', commit).decode('utf-8', 'replace').strip()

    def strategy_names(self, commit: str) -> set:
        names = self._run('ls-tree', '-z', '--name-only', commit, 'StrategySet/')
        return {
            PurePosixPath(name).stem
            for name in names.decode('utf-8').split('\0')
            if name.endswith('.py')
        }

    def show(self, commit: str, relative: str) -> bytes:
        return self._run('show', f'{commit}:{relative}')

    def changed_files(self, old: str, new: str) -> list:
        names = self._run('diff', '--name-only', '-z', old, new)
        return [name for name in names.decode('utf-8').split('\0') if name]


def load_strategy_module(name: str, source: bytes, scripts_dir: Path = SCRIPTS_DIR):
    '''以獨立模組物件載入新版策略；替換 sys.modules 要等切換時才做'''
    full_name = f'{PACKAGE}.{name}'
    module = types.ModuleType(full_name)
    module.__package__ = PACKAGE
    module.__file__ = str(scripts_dir / 'StrategySet' / f'{name}.py')
    exec(compile(source, module.__file__, 'exec'), module.__dict__)
    return module


def _rebind(value, module_name: str, new_module):
    '''舊模組定義的類別實例 (例如 Reasons) 改成新模組的同名類別，切換後 pickle 才找得到類別'''
    cls = type(value)
    new_cls = getattr(new_module, cls.__name__, None)
    if (
        cls.__module__ != module_name or
        not isinstance(new_cls, type) or
        new_cls is cls or
        not hasattr(value, '__dict__')
    ):
        return value
    try:
        clone = new_cls.__new__(new_cls)
        clone.__dict__.update(value.__dict__)
        return clone
    except Exception:
        return value


def carry_state(old, new, new_module):
    '''舊物件的 instance 屬性 (執行狀態) 全部沿用；新版 __init__ 新增的屬性保留'''
    for key, value in list(vars(old).items()):
        try:
            setattr(new, key, _rebind(value, new_module.__name__, new_module))
        except Exception:
            logging.exception(f'[Strategy reload] 無法沿用屬性 {key}')
    return new


class StrategyReloader:
    def __init__(self, account_name: str, kbar_tool, lock, notify=None,
                 repo: ScriptsRepo = None, interval: float = StrategyHotReloadInterval):
        self.account_name = account_name
        self.kbar_tool = kbar_tool
        self.lock = lock
        self.notify = notify or logging.info
        self.repo = repo or ScriptsRepo()
        self.interval = interval

        self._mutex = threading.Lock()
        self._pending = None
        self._refresh = threading.Event()
        self._stop = threading.Event()
        self._thread = None
        self._candidate = None
        self._handled = None
        self._notified = set()
        self.version = {}           # 目前執行的 commit 與最近一次切換，給盤中監控顯示
        self.last_switch = None

        self.loaded = {}
        for name in StrategyList.Config:
            path = self.repo.path / 'StrategySet' / f'{name}.py'
            try:
                self.loaded[name] = source_digest(path.read_bytes())
            except OSError:
                logging.exception(f'[Strategy reload] 無法讀取 {path}')
        self.startup_head = None
        if not self.repo.is_own_repo():
            logging.info(
                f'[Strategy reload] {self.repo.path} 不是獨立的 git repo (或未安裝 git)，'
                f'不啟用策略熱切換；策略維持啟動時載入的版本')
            return
        try:
            self.startup_head = self.repo.head()
            self.version = {'head': self.startup_head, 'subject': self.repo.subject(self.startup_head)}
        except Exception:
            logging.exception('[Strategy reload] 無法取得 trader/scripts 的 git HEAD，不啟用策略熱切換')

    def summary(self) -> dict:
        return {
            'enabled': bool(self.startup_head),
            'interval': self.interval,
            'head': (self.version.get('head') or '')[:7],
            'subject': self.version.get('subject', ''),
            'last_switch': self.last_switch,
        }

    # ------------------------------------------------------------------ thread
    def start(self):
        if self._thread is None and self.startup_head:
            self._thread = threading.Thread(
                target=self._run, daemon=True, name='StrategyReloader')
            self._thread.start()

    def stop(self):
        self._stop.set()
        self._refresh.set()

    def _run(self):
        while not self._stop.is_set():
            try:
                if self._refresh.is_set():
                    # 重算完成才清除：重算期間主迴圈不會嘗試切換
                    self._rebuild_frames()
                    self._refresh.clear()
                else:
                    self.check()
            except Exception:
                self._refresh.clear()
                logging.exception('[Strategy reload] 檢查失敗')
            self._refresh.wait(self.interval)

    # ------------------------------------------------------------- background
    def _notify_once(self, key, message):
        if key not in self._notified:
            self._notified.add(key)
            self.notify(message)

    def check(self):
        '''背景：偵測新 commit，準備新版策略與 K 棒'''
        # 平常 HEAD 沒變時只執行 rev-parse (讀 .git 內兩個小檔)，不掃描工作目錄
        head = self.repo.head()
        if head == self._handled:
            return
        if not self.repo.is_clean():
            self._candidate = None
            return
        if head != self._candidate:
            self._candidate = head     # 下一次檢查仍是同一個 HEAD 才處理，避開 commit 後立刻 amend
            return

        short = head[:7]
        names = self.repo.strategy_names(head)
        running = set(StrategyList.Config)
        if names != running:
            self._notify_once((head, 'names'), (
                f'【策略更新】{short} 新增或刪除了策略檔 '
                f'(新增 {sorted(names - running)}，刪除 {sorted(running - names)})，'
                f'需重新啟動監控才會套用'))

        others = [
            path for path in self.repo.changed_files(self.startup_head, head)
            if path.endswith('.py') and not (
                path.startswith('StrategySet/') and path.count('/') == 1)
            and not path.startswith('StrategySet/archive/')
        ]
        if others:
            self._notify_once((head, 'others'), (
                f'【策略更新】{short} 以下檔案在啟動時才載入，需重新啟動監控才會套用：{others}'))

        sources = {}
        for name in sorted(running & names):
            source = self.repo.show(head, f'StrategySet/{name}.py')
            if source_digest(source) != self.loaded.get(name):
                sources[name] = source

        if not sources:
            self._handled = head
            return

        modules, configs = {}, {}
        for name, source in sources.items():
            try:
                module = load_strategy_module(name, source, self.repo.path)
                conf = module.StrategyConfig(self.account_name, name)
            except Exception as exc:
                logging.exception(f'[Strategy reload] {name} 載入失敗')
                self._notify_once((head, name, 'error'), (
                    f'【策略更新失敗】{short} {name}：{type(exc).__name__}: {exc}，繼續使用目前版本'))
                continue

            old = StrategyList.Config[name]
            changed = [
                attr for attr in RESTART_ONLY_ATTRS
                if getattr(old, attr, None) != getattr(conf, attr, None)
            ]
            if changed:
                self._notify_once((head, name, 'attrs'), (
                    f'【策略更新】{short} {name} 的 {changed} 改變，需重新啟動監控才會套用'))
                continue

            modules[name] = module
            configs[name] = conf

        if not configs:
            self._handled = head
            return

        pending = dict(
            head=head,
            subject=self.repo.subject(head),
            modules=modules,
            configs=configs,
            digests={name: source_digest(sources[name]) for name in configs},
            frames={},
            prepared_at=time.time(),
        )
        self._prepare_frames(pending)
        with self._mutex:
            self._pending = pending
        self._handled = head
        logging.info(
            f'[Strategy reload] {short} 已準備 {list(configs)}，'
            f'K 棒 {list(pending["frames"])}，耗時 {time.time() - pending["prepared_at"]:.2f}s')

    def _merged_configs(self, configs: dict) -> dict:
        '''維持原本的策略順序，只替換有新版的策略'''
        return {name: configs.get(name, conf) for name, conf in StrategyList.Config.items()}

    def _prepare_frames(self, pending: dict):
        '''以當下 K 棒表的複本套用新版特徵；記住來源表，切換時確認沒被換過'''
        scales = set()
        for name, conf in pending['configs'].items():
            scales.update(getattr(conf, 'kbarScales', []))
            scales.update(getattr(StrategyList.Config[name], 'kbarScales', []))

        merged = self._merged_configs(pending['configs'])
        frames = {}
        for scale in sorted(scales):
            source = TradeData.KBars.Freq.get(scale)
            if source is None or source.empty:
                continue
            frames[scale] = (
                source,
                self.kbar_tool._apply_feature_by_scale(source.copy(), scale, merged))
        pending['frames'] = frames

    def _rebuild_frames(self):
        with self._mutex:
            pending = self._pending
        if pending is None:
            return
        started = time.time()
        self._prepare_frames(pending)
        logging.info(
            f'[Strategy reload] K 棒在準備期間已更新，重新計算 {list(pending["frames"])}，'
            f'耗時 {time.time() - started:.2f}s')

    # ------------------------------------------------------------ main thread
    def apply_if_ready(self, has_pending_orders: bool) -> bool:
        '''主迴圈：兩輪監控之間呼叫。只做指標替換，不在這裡計算'''
        if self._pending is None or has_pending_orders or self._refresh.is_set():
            return False

        started = time.perf_counter()
        with self._mutex:
            pending = self._pending
            if pending is None:
                return False
            with self.lock:
                stale = [
                    scale for scale, (source, _) in pending['frames'].items()
                    if TradeData.KBars.Freq.get(scale) is not source
                ]
                if stale:
                    self._refresh.set()
                    return False

                # 先在尚未上線的新物件上沿用狀態，再一次替換
                for name, conf in pending['configs'].items():
                    carry_state(StrategyList.Config[name], conf, pending['modules'][name])
                for name, conf in pending['configs'].items():
                    module = pending['modules'][name]
                    StrategyList.Config[name] = conf
                    sys.modules[module.__name__] = module
                for scale, (_, frame) in pending['frames'].items():
                    TradeData.KBars.Freq[scale] = frame
            self._pending = None
            self.loaded.update(pending['digests'])

        elapsed = (time.perf_counter() - started) * 1000
        self.version = {'head': pending['head'], 'subject': pending['subject']}
        self.last_switch = {
            'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'head': pending['head'][:7],
            'strategies': list(pending['configs']), 'elapsed_ms': round(elapsed, 1),
        }
        self.notify(
            f'【策略更新】{self.account_name} 已切換 {list(pending["configs"])} 至 '
            f'{pending["head"][:7]}（{pending["subject"]}），切換耗時 {elapsed:.1f} ms')
        return True
