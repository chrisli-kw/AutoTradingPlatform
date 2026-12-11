'''① 資料研究 & 分析 的 API'''
import asyncio

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response

from ._common import body_of

router = APIRouter(prefix='/api/research')


def _service():
    from ..workbench.research import research
    return research()


async def _call(function, *args):
    try:
        return await asyncio.to_thread(function, *args)
    except ValueError as error:
        raise HTTPException(400, str(error))


def _csv(content: bytes, filename: str) -> Response:
    return Response(content, media_type='text/csv; charset=utf-8',
                    headers={'Content-Disposition': f'attachment; filename="{filename}"'})


@router.get('/context')
async def context(reference: str = '', source: str = '', scale: str = '', name: str = ''):
    params = {'reference': reference or None, 'source': source or None, 'scale': scale or None, 'name': name or None}
    return await _call(_service().context, params)


@router.get('/legacy')
async def legacy(key: str):
    return await _call(_service().legacy, key)


@router.post('/strategy-conditions')
async def strategy_conditions(request: Request):
    """把策略類別 check() 裡的條件 (c1、c2…) 轉成條件算式；source 為編輯器目前的類別程式 (含未存檔修改)"""
    body = await body_of(request)

    def convert():
        from ..workbench import service  # noqa: F401  載入回測平台的模組路徑
        from strategy_conditions import strategy_conditions as convert_source
        return convert_source(str(body.get('source') or ''), [str(c) for c in body.get('columns') or []])
    return await _call(convert)


@router.post('/check')
async def check(request: Request):
    return await _call(_service().check, await body_of(request))


@router.post('/run')
async def run(request: Request):
    return await _call(_service().run, await body_of(request))


@router.get('/state')
def state():
    return _service().state()


@router.get('/result')
async def result(id: str, tool: int):
    return await _call(_service().result, id, tool)


@router.post('/restore')
async def restore(request: Request):
    return await _call(_service().restore, str((await body_of(request)).get('id') or ''))


@router.get('/table.csv')
async def table_csv(id: str, tool: int, table: int):
    return _csv(await _call(_service().table_csv, id, tool, table), f'research-{table}.csv')


@router.get('/observations.csv')
async def observations_csv(id: str):
    return _csv(await _call(_service().observations_csv, id), 'research-observations.csv')


@router.post('/export/preview')
async def export_preview(request: Request):
    return await _call(_service().export_preview, await body_of(request))


@router.post('/export/save')
async def export_save(request: Request):
    return await _call(_service().export_save, await body_of(request))


@router.post('/validation')
async def validation(request: Request):
    return await _call(_service().validation_draft, await body_of(request))


@router.post('/release')
def release():
    _service().release()
    return {'ok': True}
