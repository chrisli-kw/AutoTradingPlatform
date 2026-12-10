'''② 策略工作區的補充 API：清除回測紀錄、紀錄預覽'''
from fastapi import APIRouter, Request

from ._common import bench, body_of, call, check_mode
from ..workbench import service  # noqa: F401  先把回測平台的模組資料夾放上 sys.path (perf-order 可能比其他 API 先被呼叫)

router = APIRouter(prefix='/api/bt')


@router.post('/clear')
async def clear(request: Request):
    body = await body_of(request)
    mode = check_mode(str(body.get('mode', 'short')))
    keeper = call(bench().clear_history, mode)
    return {'ok': True, 'keeper': keeper}


@router.get('/previews')
def previews(mode: str = 'short'):
    return {'items': bench().history_previews(check_mode(mode))}


@router.get('/latest')
def latest():
    '''導覽列 ② 的狀態：目前模式最新一筆回測紀錄的時間'''
    w = bench()
    return {'latest': w.history(w.mode()).get('latest')}


@router.get('/perf-order')
def perf_order():
    '''績效圖表順序：與舊版回測平台共用同一份偏好'''
    from preferences import load_performance_order
    return {'order': list(load_performance_order())}


@router.put('/perf-order')
async def save_perf_order(request: Request):
    from preferences import PERFORMANCE_PANELS, save_performance_order
    body = await body_of(request)
    order = [key for key in body.get('order') or [] if key in PERFORMANCE_PANELS]
    order += [key for key in PERFORMANCE_PANELS if key not in order]
    call(save_performance_order, order)
    return {'ok': True, 'order': order}
