'''期權獲利曲線模擬：Delta 表、手動查詢庫存'''
import asyncio

from fastapi import APIRouter, Request

from ._common import body_of, call

router = APIRouter(prefix='/api/payoff')


def _payoff():
    from ..workbench import payoff
    return payoff


@router.get('/delta/dates')
def delta_dates():
    return _payoff().delta_dates()


@router.get('/delta')
def delta(date: str):
    return call(_payoff().delta_table, date)


@router.post('/delta/download')
async def delta_download():
    return await asyncio.to_thread(call, _payoff().download_delta)


@router.get('/positions')
def last_positions(account: str = ''):
    return call(_payoff().last_positions, account)


@router.post('/positions')
async def query_positions(request: Request):
    body = await body_of(request)
    return await asyncio.to_thread(call, _payoff().query_positions, body.get('account'))
