'''② 右側分析分頁「滾動評估」與總覽的「綜合評估」'''
import asyncio

from fastapi import APIRouter, Request

from ._common import body_of, call, check_mode

router = APIRouter(prefix='/api/rolling')


def _rolling():
    from ..workbench import rolling
    return rolling


def _settings(body):
    return (str(body.get('start') or ''), str(body.get('end') or ''), body.get('length', 3), body.get('step', 1))


@router.get('/context')
async def context():
    return await asyncio.to_thread(call, _rolling().context)


@router.get('/view')
async def view(mode: str, start: str = '', end: str = '', length: str = '3', step: str = '1', weights: str = ''):
    check_mode(mode)
    return {'view': await asyncio.to_thread(call, _rolling().rolling_view, mode, start, end, length, step, weights)}


@router.get('/score')
async def score(mode: str, weights: str = ''):
    check_mode(mode)
    return {'score': await asyncio.to_thread(call, _rolling().score_view, mode, weights)}


@router.put('/weights')
async def save_weights(request: Request):
    body = await body_of(request)
    weights = await asyncio.to_thread(call, _rolling().save_weights, body.get('weights'))
    return {'ok': True, 'weights': weights, 'message': '評分權重已儲存'}


@router.get('/job')
def job():
    return {'job': _rolling().job_state()}


@router.post('/restarts')
async def restarts(request: Request):
    body = await body_of(request)
    mode = check_mode(str(body.get('mode')))
    job = await asyncio.to_thread(call, _rolling().start_restarts, mode, *_settings(body))
    return {'ok': True, 'job': job}


@router.post('/restarts/stop')
def stop_restarts():
    stopped = _rolling().stop_restarts()
    return {'ok': True, 'message': '已送出停止指令' if stopped else '滾動回測沒有在執行'}


@router.post('/isolation')
async def isolation(request: Request):
    body = await body_of(request)
    mode = check_mode(str(body.get('mode')))
    await asyncio.to_thread(call, _rolling().start_isolation, mode, *_settings(body))
    return {'ok': True, 'message': '時間隔離檢查已開始'}


@router.post('/isolation/stop')
def stop_isolation():
    stopped = _rolling().stop_isolation()
    return {'ok': True, 'message': '已送出停止指令' if stopped else '時間隔離檢查沒有在執行'}


@router.get('/holdout')
async def holdout(mode: str):
    check_mode(mode)
    return await asyncio.to_thread(call, _rolling().holdout_view, mode)


@router.put('/periods')
async def periods(request: Request):
    body = await body_of(request)
    mode = check_mode(str(body.get('mode')))
    saved = await asyncio.to_thread(call, _rolling().save_periods, mode, body.get('start'), body.get('end'),
                                    body.get('holdout'))
    return {'ok': True, 'saved': saved}
