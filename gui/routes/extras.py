'''② 策略編輯 & 測試的其餘功能：持倉／權益圖、策略版本、執行紀錄、統計列動作與交易抽屜'''
from urllib.parse import quote

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from ._common import bench, call, check_mode

router = APIRouter()


def _extras():
    from ..workbench import extras
    return extras


def _download(content, filename, media):
    return Response(content=content, media_type=media,
                    headers={'Content-Disposition': f"attachment; filename*=UTF-8''{quote(filename)}"})


def _costs(capital, point, fee, tax, slip):
    return {'capital': capital, 'point_value': point, 'fee': fee, 'tax': tax, 'slippage': slip}


@router.get('/api/bt/extras/exposure')
def exposure(mode: str, product: str = '', scope: str = '整日', capital: float = 1_000_000., point: float = 1.,
             fee: float = 0., tax: float = 0., slip: float = 0., compare: bool = False):
    return call(_extras().exposure, bench(), check_mode(mode), product, scope, _costs(capital, point, fee, tax, slip), compare)


@router.get('/api/bt/extras/exposure.csv')
def exposure_csv(mode: str, product: str = '', scope: str = '整日', capital: float = 1_000_000., point: float = 1.,
                 fee: float = 0., tax: float = 0., slip: float = 0.):
    content = call(_extras().exposure_csv, bench(), check_mode(mode), product, scope, _costs(capital, point, fee, tax, slip))
    return _download(content, 'exposure.csv', 'text/csv')


@router.get('/api/bt/extras/version')
def version(mode: str):
    return call(_extras().strategy_version, bench(), check_mode(mode))


@router.get('/api/bt/extras/version.py')
def version_source(mode: str):
    source, filename = call(_extras().strategy_source, bench(), check_mode(mode))
    return _download(source.encode('utf-8'), filename, 'text/x-python')


@router.get('/api/bt/extras/diagnostics')
def diagnostics():
    return _extras().diagnostics(bench())


@router.get('/api/bt/extras/statmeta')
def statmeta(mode: str, year: int = 0, month: int = 0):
    return call(_extras().statistics_meta, bench(), check_mode(mode), year, month)


def _column(column):
    if column not in ('open_reason', 'close_reason'):
        raise HTTPException(400, 'column 須為 open_reason 或 close_reason')
    return column


@router.get('/api/bt/extras/drawer')
def drawer(mode: str, column: str, reason: str, year: int = 0, month: int = 0):
    return call(_extras().drawer, bench(), check_mode(mode), _column(column), reason, year, month)


@router.get('/api/bt/extras/drawer.csv')
def drawer_csv(mode: str, column: str, reason: str, year: int = 0, month: int = 0):
    content = call(_extras().drawer_csv, bench(), check_mode(mode), _column(column), reason, year, month)
    return _download(content, 'drill-trades.csv', 'text/csv')


@router.get('/api/bt/extras/drawer/trade')
def drawer_trade(mode: str, id: int, column: str, reason: str, year: int = 0, month: int = 0):
    return call(_extras().drawer_trade, bench(), check_mode(mode), id, _column(column), reason, year, month)
