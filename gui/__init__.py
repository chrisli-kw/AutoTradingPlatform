'''AutoTradingPlatform 網站：盤中即時監控 + 回測 & 資料分析

執行：python -m gui (或建置後的 GuiLauncher.exe)
- 盤中即時監控只讀交易程式寫在 runtime/<帳號>/ 的檔案，不呼叫券商 API
- 回測 & 資料分析第一階段內嵌既有的回測平台 (trader/backtester)
'''
