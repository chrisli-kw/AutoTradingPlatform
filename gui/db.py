'''使用者專區與策略 max_qty 的 DB 存取

第一次用到時才載入 trader.utils.database (連帶載入 trader.config)。
金鑰欄位 (api_key / secret_key / ca_passwd) 只回傳「是否已設定」，內容不送到瀏覽器，
也不寫入任何偏好設定檔；更新時只有收到非空白的新值才寫入 DB。
'''
import threading

SECRET_FIELDS = ('api_key', 'secret_key', 'ca_passwd')
TEXT_FIELDS = ('account_id', 'mode', 'trading_period')
INT_FIELDS = ('init_balance', 'marging_trading_amount', 'short_selling_amount', 'margin_amount')
MODES = ('Simulation', 'All')
PERIODS = ('Day', 'Night', 'Both')

_lock = threading.Lock()
_state = {}


def _database():
    with _lock:
        if 'db' not in _state:
            from trader.utils.database import db
            from trader.utils.database.tables import UserSettings
            _state.update(db=db, UserSettings=UserSettings)
        return _state['db'], _state['UserSettings']


def _max_qty_table():
    '''max_quantity_list 以反射取得欄位，不必載入策略腳本'''
    db, _ = _database()
    with _lock:
        if 'max_qty' not in _state:
            from sqlalchemy import MetaData, Table, inspect
            if not db.engine or 'max_quantity_list' not in inspect(db.engine).get_table_names():
                return None
            _state['max_qty'] = Table('max_quantity_list', MetaData(), autoload_with=db.engine)
        return _state['max_qty']


def available() -> bool:
    try:
        db, _ = _database()
        return bool(db.HAS_DB)
    except Exception:
        return False


# ---------------------------------------------------------------- 使用者
def _clean_int(value):
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def list_users() -> list[dict]:
    db, UserSettings = _database()
    df = db.query(UserSettings)
    if df is None or df.empty:
        return []
    rows = []
    for record in df.to_dict('records'):
        row = {'account': str(record.get('account') or '')}
        row.update({k: str(record.get(k) or '') for k in TEXT_FIELDS})
        row.update({k: _clean_int(record.get(k)) for k in INT_FIELDS})
        row.update({k + '_set': bool(record.get(k)) for k in SECRET_FIELDS})
        rows.append(row)
    return sorted(rows, key=lambda r: r['account'])


def user_accounts() -> list[str]:
    try:
        return [r['account'] for r in list_users() if r['account']]
    except Exception:
        return []


def save_user(values: dict) -> str:
    db, UserSettings = _database()
    account = str(values.get('account') or '').strip()
    if not account:
        raise ValueError('帳戶代號不可為空')
    data = {'account': account}
    for key in TEXT_FIELDS:
        data[key] = str(values.get(key) or '').strip()
    if data['mode'] not in MODES:
        data['mode'] = 'Simulation'
    if data['trading_period'] not in PERIODS:
        data['trading_period'] = 'Day'
    for key in INT_FIELDS:
        data[key] = _clean_int(values.get(key))
    for key in SECRET_FIELDS:
        secret = values.get(key)
        if isinstance(secret, str) and secret.strip():
            data[key] = secret.strip()
    if db.check_exist(UserSettings, account=account):
        db.update(UserSettings, data, UserSettings.account == account)
    else:
        for key in ('api_key', 'secret_key'):
            data.setdefault(key, '')
        db.add_data(UserSettings, **data)
    return account


def delete_user(account: str):
    db, UserSettings = _database()
    db.delete(UserSettings, UserSettings.account == account)


# ---------------------------------------------------------------- max_qty
def list_max_qty(account: str) -> list[dict]:
    table = _max_qty_table()
    if table is None:
        return []
    db, _ = _database()
    from sqlalchemy import select
    with db.engine.connect() as conn:
        rows = conn.execute(select(table).where(table.c.account == account)).mappings().all()
    return [{
        'id': r.get('pk_id'),
        'strategy': r.get('strategy'), 'market': r.get('market'), 'target': r.get('target'),
        'max_quantity': r.get('max_quantity'),
        'updated_at': str(r.get('create_time') or '')[:19],
    } for r in rows]


def save_max_qty(account: str, strategy: str, market: str, target: str, max_qty: int, row_id=None) -> bool:
    '''row_id：編輯既有的一列 (可改市場、標的、max_qty)；沒有 row_id 時依 (帳號, 策略, 標的) 新增或更新'''
    table = _max_qty_table()
    if table is None:
        return False
    db, _ = _database()
    from sqlalchemy import select, insert, update, and_
    condition = and_(table.c.account == account, table.c.strategy == strategy, table.c.target == target)
    with db.engine.begin() as conn:
        if row_id is not None:
            mine = and_(table.c.pk_id == row_id, table.c.account == account)
            row = conn.execute(select(table.c.strategy).where(mine)).first()
            if row is None:
                raise ValueError('這一列已不存在，請重新整理')
            clash = conn.execute(select(table.c.pk_id).where(and_(
                table.c.account == account, table.c.strategy == row[0], table.c.target == target,
                table.c.pk_id != row_id))).first()
            if clash:
                raise ValueError(f'{row[0]} 已有標的 {target}，請直接修改那一列')
            conn.execute(update(table).where(mine).values(market=market, target=target, max_quantity=max_qty))
            return True
        exists = conn.execute(select(table.c.pk_id).where(condition)).first()
        if exists:
            conn.execute(update(table).where(condition).values(market=market, max_quantity=max_qty))
        else:
            conn.execute(insert(table).values(account=account, strategy=strategy, market=market,
                                              target=target, max_quantity=max_qty))
    return True
