'''市場資訊：選擇權 Delta／未平倉量、P/C Ratio'''
import asyncio

from fastapi import APIRouter, Request

from ._common import body_of, call

router = APIRouter(prefix='/api/market')


def _market():
    from ..workbench import market
    return market


@router.get('/options/dates')
def option_dates():
    return _market().dates()


@router.get('/options')
def options(delta: str = '', oi: str = ''):
    return call(_market().options, delta, oi)


@router.post('/options/download')
async def download(request: Request):
    body = await body_of(request)
    return await asyncio.to_thread(call, _market().download, body.get('kind'))


@router.get('/pcr/history')
async def pcr_history():
    return await asyncio.to_thread(_market().pcr_history)


@router.get('/pcr')
async def pcr():
    return await asyncio.to_thread(_market().put_call_ratio)
