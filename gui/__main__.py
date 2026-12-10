'''python -m gui [--port 8501] [--no-browser] [--keep-alive]'''
import os
import sys
import time
import socket
import logging
import argparse
import threading
import webbrowser


def port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(('127.0.0.1', port))
            return True
        except OSError:
            return False


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='python -m gui', description='AutoTradingPlatform 網站')
    parser.add_argument('--port', type=int, default=8501)
    # 舊版啟動器 (內嵌 Streamlit 時代) 會帶這個參數；已不使用，保留只為了相容
    parser.add_argument('--backtest-port', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--no-browser', action='store_true', help='啟動後不自動開啟瀏覽器')
    parser.add_argument('--keep-alive', action='store_true', help='網頁全部關閉後仍保持網站執行')
    parser.add_argument('--idle-grace', type=float, default=15, help='網頁全部關閉後幾秒結束網站')
    args = parser.parse_args(argv)

    from .core import PROJECT, GUI_RUNTIME
    os.chdir(PROJECT)  # trader.config 與 DB 設定以專案根目錄的相對路徑讀取
    if str(PROJECT) not in sys.path:
        sys.path.insert(0, str(PROJECT))
    GUI_RUNTIME.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')

    if not port_free(args.port):
        print(f'連接埠 {args.port} 已被使用', file=sys.stderr)
        return 2

    import uvicorn
    from .server import create_app, Lifecycle

    lifecycle = Lifecycle(grace=args.idle_grace, startup_grace=180)
    lifecycle.enabled = not args.keep_alive
    app = create_app(lifecycle)
    config = uvicorn.Config(app, host='127.0.0.1', port=args.port, log_level='warning', access_log=False,
                            timeout_graceful_shutdown=3)
    server = uvicorn.Server(config)
    address = f'http://127.0.0.1:{args.port}/'

    def watch():
        while not server.should_exit:
            time.sleep(1)
            if lifecycle.idle():
                logging.info('[gui] 網頁已全部關閉，結束網站與回測 worker (交易程式不受影響)')
                server.should_exit = True

    def open_browser():
        for _ in range(100):
            if server.started:
                # 已開著的分頁會自動重新連線：等一下，有分頁連上就不再開新分頁
                for _ in range(18):
                    if lifecycle.clients:
                        return
                    time.sleep(0.25)
                webbrowser.open(address)
                return
            time.sleep(0.1)

    threading.Thread(target=watch, daemon=True).start()
    if not args.no_browser:
        threading.Thread(target=open_browser, daemon=True).start()
    print(f'AutoTradingPlatform 網站：{address}', flush=True)
    try:
        server.run()
    finally:
        from .workbench import service
        if service._instance is not None:  # 結束網站內建回測的 worker 子程序
            service._instance.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
