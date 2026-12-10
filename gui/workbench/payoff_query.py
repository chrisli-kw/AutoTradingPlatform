'''期權獲利曲線模擬的「查詢庫存」：python -m gui.workbench.payoff_query <帳號>

獨立程序：從 DB 讀金鑰登入 API → 查股票、期貨選擇權庫存 → 用 Contracts 帶出名稱、履約價、到期日 →
查標的報價 (加權指數、近月台指期、價平買賣權) → 登出。結果以一行 MARK+JSON 印到 stdout
(API 本身也會印訊息到 stdout，網站只取這一行)。金鑰不會出現在輸出中。
'''
import json
import logging
import os
import sys
from datetime import date

MARK = '@@PAYOFF@@'
FUTURES_MULTIPLIER = {'TXF': 200, 'MXF': 50, 'TMF': 10}
INDEX_OPTION_MULTIPLIER = 50


def _value(x):
    return getattr(x, 'value', x)


def _iso(text) -> str:
    text = str(text or '').strip().replace('/', '-')
    return text[:10]


def option_kind(contract) -> str:
    right = _value(getattr(contract, 'option_right', ''))
    text = f"{right} {getattr(getattr(contract, 'option_right', ''), 'name', '')}".lower()
    if right == 'C' or 'call' in text:
        return 'call'
    if right == 'P' or 'put' in text:
        return 'put'
    return ''


def is_index_option(contract) -> bool:
    category = str(getattr(contract, 'category', '')).upper()
    return str(_value(getattr(contract, 'underlying_kind', 'I'))).upper() == 'I' and category.startswith('TX')


def futopt_leg(position, contract) -> dict:
    '''期貨選擇權庫存 + 合約 → 一個部位 (進場價：期貨 = 成交價、選擇權 = 權利金)'''
    side = _value(position.direction)
    leg = {
        'code': contract.code, 'symbol': getattr(contract, 'symbol', ''), 'name': getattr(contract, 'name', ''),
        'category': getattr(contract, 'category', ''), 'side': 'Buy' if str(side) == 'Buy' else 'Sell',
        'qty': abs(int(position.quantity)), 'entry': float(position.price),
        'last': float(getattr(position, 'last_price', 0) or 0), 'pnl': float(getattr(position, 'pnl', 0) or 0),
        'expiry': _iso(getattr(contract, 'delivery_date', '')), 'month': str(getattr(contract, 'delivery_month', '')),
    }
    kind = option_kind(contract)
    if kind:
        leg.update(kind=kind, strike=float(getattr(contract, 'strike_price', 0) or 0),
                   index=is_index_option(contract))
        leg['mult'] = INDEX_OPTION_MULTIPLIER if leg['index'] else float(getattr(contract, 'unit', 1) or 1)
    else:
        category = str(leg['category']).upper()
        leg.update(kind='fut', strike=leg['entry'], index=category in FUTURES_MULTIPLIER,
                   mult=FUTURES_MULTIPLIER.get(category, float(getattr(contract, 'unit', 1) or 1)))
    return leg


def stock_leg(position, name: str) -> dict:
    return {'code': position.code, 'name': name, 'kind': 'stk', 'side': 'Buy' if str(_value(position.direction)) == 'Buy' else 'Sell',
            'qty': abs(int(position.quantity)), 'entry': float(position.price),
            'last': float(getattr(position, 'last_price', 0) or 0), 'pnl': float(getattr(position, 'pnl', 0) or 0),
            'cond': str(_value(getattr(position, 'cond', '')))}


def attach_combos(legs: list, tags: list) -> None:
    '''SecurityInfo.combo_tag：平台下組合單時寫入的標籤；以合約代碼或 symbol 對應'''
    lookup = {}
    for code, tag in tags:
        if tag:
            lookup.setdefault(str(code), str(tag))
    for leg in legs:
        tag = lookup.get(leg.get('code')) or lookup.get(leg.get('symbol'))
        if tag:
            leg['combo'], leg['src'] = tag, 'tag'


def _mid(snap):
    buy, sell = float(getattr(snap, 'buy_price', 0) or 0), float(getattr(snap, 'sell_price', 0) or 0)
    return round((buy + sell) / 2, 2) if buy > 0 and sell > 0 else float(getattr(snap, 'close', 0) or 0)


def _quotes(api) -> dict:
    quotes = {}
    try:
        index = api.Contracts.Indexs.TSE['001']
        futures = api.Contracts.Futures.TXF.TXFR1
        snaps = api.snapshots([index, futures])
        if snaps:
            quotes['index'] = float(snaps[0].close or 0)
        if len(snaps) > 1:
            quotes['futures'] = {'code': getattr(futures, 'symbol', 'TXFR1'), 'price': float(snaps[1].close or 0),
                                 'expiry': _iso(getattr(futures, 'delivery_date', ''))}
    except Exception as error:
        quotes['error'] = f'報價：{error!r}'
    try:
        spot = quotes.get('index') or (quotes.get('futures') or {}).get('price')
        if spot:
            today = date.today().isoformat()
            options = [c for c in api.Contracts.Options.TXO if _iso(c.delivery_date) >= today]
            expiry = min(_iso(c.delivery_date) for c in options)
            near = [c for c in options if _iso(c.delivery_date) == expiry]
            strike = min({c.strike_price for c in near}, key=lambda k: abs(k - spot))
            call = next(c for c in near if c.strike_price == strike and option_kind(c) == 'call')
            put = next(c for c in near if c.strike_price == strike and option_kind(c) == 'put')
            snaps = api.snapshots([call, put])
            quotes['pcp'] = {'strike': float(strike), 'expiry': expiry, 'call': _mid(snaps[0]), 'put': _mid(snaps[1])}
    except Exception as error:
        quotes.setdefault('error', f'價平報價：{error!r}')
    return quotes


def _set_default_account(api, account: str):
    '''與交易程式相同：帳號名稱最後是數字 n 時用第 n 個證券帳戶'''
    if account[-1:].isdigit() and int(account[-1]) > 1:
        import shioaji as sj
        stocks = [a for a in api.list_accounts() if isinstance(a, sj.StockAccount)]
        if len(stocks) >= int(account[-1]):
            api.set_default_account(stocks[int(account[-1]) - 1])


def query(account: str) -> dict:
    import shioaji as sj
    from trader.config import API as api
    from trader.utils import get_contract
    from trader.utils.objects.env import UserEnv

    env = UserEnv(account)
    if not env.CONFIG or not env.api_key() or not env.secret_key():
        raise ValueError(f'找不到 {account} 的 API 金鑰設定 (使用者專區)')
    # force_refresh：一律向伺服器取新的 token，不沿用本機 token pool 快取 (避免拿到交易程式正在用的 token，
    # 登出時連帶作廢)；token pool、合約快取另放 ~/.shioaji_gui (見 payoff.query_positions 的 SJ_HOME_PATH)
    api.login(api_key=env.api_key(), secret_key=env.secret_key(), contracts_timeout=10000, force_refresh=True)
    try:
        try:
            loaded = sum(1 for _ in api.Contracts.Options.TXO)
        except Exception:
            loaded = 0
        if not loaded:
            raise ValueError('登入成功但合約沒有載入 (請看 logs/shioaji.log)，無法對應庫存')
        _set_default_account(api, account)
        legs, notes = [], []
        if getattr(api, 'futopt_account', None) is not None:
            for position in api.list_positions(api.futopt_account) or []:
                try:
                    legs.append(futopt_leg(position, get_contract(position.code, api=api)))
                except Exception as error:
                    notes.append(f'{position.code}：找不到合約 ({error})')
        if getattr(api, 'stock_account', None) is not None:
            for position in api.list_positions(api.stock_account, unit=sj.Unit.Share) or []:
                try:
                    name = api.Contracts.Stocks[position.code].name
                except Exception:
                    name = ''
                legs.append(stock_leg(position, name))
        try:
            from trader.utils.database import db
            from trader.utils.database.tables import SecurityInfo
            info = db.query(SecurityInfo, SecurityInfo.account == account)
            tags = list(zip(info.code, info.combo_tag.fillna(''))) if not info.empty and 'combo_tag' in info else []
            attach_combos(legs, tags)
        except Exception as error:
            notes.append(f'組合單標籤：{error!r}')
        return {'legs': legs, 'quotes': _quotes(api), 'notes': notes, 'mode': env.MODE or ''}
    finally:
        try:
            api.logout()
        except Exception:
            pass


def main():
    logging.disable(logging.CRITICAL)
    account = sys.argv[1] if len(sys.argv) > 1 else ''
    try:
        out = {'ok': True, **query(account)}
    except Exception as error:
        out = {'ok': False, 'error': f'{error}' or repr(error)}
    print(MARK + json.dumps(out, ensure_ascii=False, default=str), flush=True)
    os._exit(0)  # API 的背景執行緒不會自己結束


if __name__ == '__main__':
    main()
