'''③ 回測結果分析：交易明細、走勢與進出場、特徵關聯、持倉拆解'''
import asyncio

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response

from ._common import body_of, call

router = APIRouter(prefix='/api/trades')


def _trades():
    from ..workbench import trades
    return trades


async def _run(name, request):
    body = await body_of(request)
    return await asyncio.to_thread(call, getattr(_trades(), name), body)


@router.post('/record')
async def record(request: Request):
    return await _run('record', request)


@router.post('/selection')
async def selection(request: Request):
    return await _run('save_selection', request)


@router.post('/filter')
async def trade_filter(request: Request):
    return await _run('trade_filter', request)


@router.post('/kbars')
async def kbars(request: Request):
    return await _run('kbars', request)


@router.post('/raw')
async def raw(request: Request):
    return await _run('raw_preview', request)


@router.post('/raw-csv')
async def raw_csv(request: Request):
    return await _run('raw_csv', request)


@router.get('/raw-csv/{token}')
def raw_csv_download(token: str):
    content = _trades().csv_download(token)
    if content is None:
        raise HTTPException(404, 'CSV 已過期，請重新產生')
    return Response(content, media_type='text/csv', headers={'Content-Disposition': 'attachment; filename="kbars.csv"'})


@router.post('/features')
async def features(request: Request):
    return await _run('features', request)


@router.post('/positions')
async def positions(request: Request):
    return await _run('positions', request)
