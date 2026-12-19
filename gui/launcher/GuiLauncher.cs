using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Windows.Automation;
using System.Windows.Forms;

internal static class GuiLauncher
{
    internal const string Title = "AutoTradingPlatform";
    internal const int ReservedPort = 8501;

    [STAThread]
    private static int Main(string[] args)
    {
        Application.EnableVisualStyles();
        try
        {
            int port = ReservedPort;
            bool openBrowser = true;
            bool stop = false;
            for (int i = 0; i < args.Length; i++)
            {
                switch (args[i])
                {
                    case "--no-browser":
                        openBrowser = false;
                        break;
                    case "--stop":
                        stop = true;
                        break;
                    case "--port":
                        if (++i >= args.Length || !Int32.TryParse(args[i], out port) || port < 1024 || port > 65535)
                            throw new ArgumentException("連接埠須介於 1024 至 65535。");
                        break;
                    default:
                        throw new ArgumentException("無法辨識的啟動參數：" + args[i]);
                }
            }

            string identity;
            using (SHA256 hash = SHA256.Create())
                identity = BitConverter.ToString(hash.ComputeHash(Encoding.UTF8.GetBytes(
                    LauncherPaths.Project.ToUpperInvariant() + "|" + port))).Replace("-", "");
            string prefix = @"Local\GuiLauncher-" + identity;
            using (var openSignal = new EventWaitHandle(false, EventResetMode.AutoReset, prefix + "-open"))
            using (var stopSignal = new EventWaitHandle(false, EventResetMode.AutoReset, prefix + "-stop"))
            {
                if (stop)
                {
                    stopSignal.Set();
                    return 0;
                }
                bool first;
                using (var instance = new Mutex(true, prefix, out first))
                {
                    if (!first && port != ReservedPort)
                    {
                        if (openBrowser)
                            openSignal.Set();
                        return 0;
                    }
                    if (!first)
                    {
                        stopSignal.Set();
                        try
                        {
                            if (!instance.WaitOne(TimeSpan.FromSeconds(15)))
                                throw new InvalidOperationException("上一個網站啟動器未在時限內停止。");
                        }
                        catch (AbandonedMutexException)
                        {
                            // Older launcher builds released the mutex by exiting.
                        }
                    }
                    try
                    {
                        stopSignal.Reset();
                        using (var session = new LauncherSession(port, openBrowser, openSignal, stopSignal))
                            Application.Run(session);
                    }
                    finally { instance.ReleaseMutex(); }
                }
            }
            return 0;
        }
        catch (Exception error)
        {
            MessageBox.Show(error.Message, Title, MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
}

internal sealed class LauncherSession : ApplicationContext
{
    private Process server;
    private ProcessTree processTree;
    private readonly Icon appIcon;
    private readonly NotifyIcon tray;
    private readonly ContextMenuStrip menu;
    private readonly ToolStripItem stopItem;
    private readonly LauncherWindow window;
    private readonly System.Windows.Forms.Timer timer;
    private readonly EventWaitHandle openSignal;
    private readonly EventWaitHandle stopSignal;
    private readonly int port;
    private readonly string address;
    private readonly string logPath;
    private readonly object logLock = new object();
    private DateTime deadline;
    private volatile bool healthy;
    private volatile bool cancelled;
    private volatile bool checkingPages;
    private int generation;
    private bool openPending;
    private bool explicitPending;
    private bool ready;
    private bool stopped;
    private bool everReady;
    private DateTime readyAt;

    // 關閉方式 (交易程式都不受影響，它不在啟動器的 job 內)：
    //   網頁全部關閉、「停止服務」：只關閉網站與回測平台，啟動器留在系統匣，可再「開啟網站」
    //   「退出程式」：關閉整個平台服務 (網站與啟動器)
    //   視窗按 X：只縮小到系統匣
    internal LauncherSession(int port, bool openBrowser, EventWaitHandle open, EventWaitHandle stop)
    {
        string app = Path.Combine(LauncherPaths.Project, "gui", "__main__.py");
        if (!File.Exists(app))
            throw new FileNotFoundException("找不到網站程式：" + app);
        if (!File.Exists(LauncherPaths.Python))
            throw new FileNotFoundException("找不到 Python 環境：" + LauncherPaths.Python);
        this.port = port;
        openSignal = open;
        stopSignal = stop;
        openPending = openBrowser;
        address = "http://127.0.0.1:" + port;
        string logDirectory = Path.Combine(LauncherPaths.Project, "runtime", "gui");
        Directory.CreateDirectory(logDirectory);
        logPath = Path.Combine(logDirectory, "launcher-" + port + ".log");
        File.WriteAllText(logPath, DateTime.Now.ToString("s") + " " + address + Environment.NewLine);
        if (port == GuiLauncher.ReservedPort)
        {
            LocalListener.StopOwners(port, Log);
        }
        StartSite();

        appIcon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
        Icon icon = appIcon ?? SystemIcons.Application;
        tray = new NotifyIcon { Icon = icon, Text = "網站啟動中", Visible = true };
        menu = new ContextMenuStrip();
        menu.Items.Add("開啟網站", null, (_, __) => RequestOpen(true));
        menu.Items.Add("顯示啟動器視窗", null, (_, __) => ShowWindow());
        menu.Items.Add("開啟啟動紀錄", null, (_, __) => Open(logPath));
        menu.Items.Add(new ToolStripSeparator());
        stopItem = menu.Items.Add("停止服務（關閉網站）", null, (_, __) => StopSite("Site stopped by user."));
        menu.Items.Add("退出程式（關閉平台服務）", null, (_, __) => ExitThread());
        tray.ContextMenuStrip = menu;
        tray.DoubleClick += (_, __) => RequestOpen(true);
        if (openBrowser)
        {
            window = new LauncherWindow(address, icon, () => RequestOpen(true), () => Open(logPath),
                                        () => StopSite("Site stopped by user."), ExitThread, tray);
            MainForm = window;
        }
        timer = new System.Windows.Forms.Timer { Interval = 200 };
        timer.Tick += (_, __) => CheckSession();
        timer.Start();
    }

    private void StartSite()
    {
        CheckPort(port);
        var start = new ProcessStartInfo {
            FileName = LauncherPaths.Python,
            Arguments = "-u -m gui --no-browser --port " + port,
            WorkingDirectory = LauncherPaths.Project,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8
        };
        start.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
        var tree = new ProcessTree();
        var process = new Process { StartInfo = start };
        try
        {
            process.OutputDataReceived += (_, eventArgs) => Log(eventArgs.Data);
            process.ErrorDataReceived += (_, eventArgs) => Log(eventArgs.Data);
            if (!process.Start())
                throw new InvalidOperationException("無法啟動網站。");
            tree.Add(process);
            process.BeginOutputReadLine();
            process.BeginErrorReadLine();
        }
        catch
        {
            try { if (!process.HasExited) process.Kill(); }
            catch (InvalidOperationException) { }
            tree.Dispose();
            process.Dispose();
            throw;
        }
        processTree = tree;
        server = process;
        ready = false;
        healthy = false;
        stopped = false;
        deadline = DateTime.UtcNow.AddSeconds(90);
        int current = ++generation;
        new Thread(() => WaitForServer(current)) { IsBackground = true }.Start();
        Log("Site started (PID " + process.Id + ").");
    }

    // 只關閉網站與回測 worker (同一個 job)；交易程式不在 job 內，不受影響
    private void StopSite(string reason)
    {
        if (stopped)
            return;
        stopped = true;
        ready = false;
        openPending = false;
        generation++;
        if (processTree != null)
            processTree.Dispose();
        if (server != null)
            server.Dispose();
        processTree = null;
        server = null;
        Log(reason);
        tray.Text = "AutoTradingPlatform · 網站已停止";
        stopItem.Enabled = false;
        if (window != null)
            window.ShowStopped();
    }

    private static void CheckPort(int port)
    {
        var listener = new TcpListener(IPAddress.Loopback, port) { ExclusiveAddressUse = true };
        try { listener.Start(); }
        catch (SocketException)
        {
            throw new InvalidOperationException("連接埠 " + port + " 已被使用。請先關閉原本的伺服器，或以 --port 選擇其他連接埠。");
        }
        finally { listener.Stop(); }
    }

    private void WaitForServer(int current)
    {
        while (!cancelled && current == generation && DateTime.UtcNow < deadline)
        {
            try
            {
                var request = (HttpWebRequest)WebRequest.Create(address + "/api/health");
                request.Proxy = null;
                request.Timeout = 700;
                request.ReadWriteTimeout = 700;
                using (var response = (HttpWebResponse)request.GetResponse())
                using (var reader = new StreamReader(response.GetResponseStream()))
                {
                    if (response.StatusCode == HttpStatusCode.OK && reader.ReadToEnd().Trim() == "ok")
                    {
                        if (current == generation)
                            healthy = true;
                        return;
                    }
                }
            }
            catch (WebException) { }
            catch (IOException) { }
            Thread.Sleep(200);
        }
    }

    private void CheckSession()
    {
        if (stopSignal.WaitOne(0))
        {
            ExitThread();
            return;
        }
        if (openSignal.WaitOne(0))
            RequestOpen(true);
        if (stopped)
            return;
        if (ready && server.HasExited && server.ExitCode == 0)
        {
            // 網頁全部關閉後網站自行結束 (回測平台一併結束；交易程式不受影響)
            StopSite("Site closed after all pages were closed.");
            return;
        }
        if (server.HasExited || (!ready && !healthy && DateTime.UtcNow >= deadline))
        {
            Log(server.HasExited ? "Site exit code: " + server.ExitCode : "Site startup timed out.");
            StopSite("Site stopped unexpectedly.");
            MessageBox.Show(window, "網站未能啟動或已停止。\n啟動紀錄：" + logPath, GuiLauncher.Title,
                            MessageBoxButtons.OK, MessageBoxIcon.Error);
            if (!everReady)
                ExitThread();  // 第一次就啟動失敗：直接結束啟動器
            return;
        }
        if (!ready && healthy)
        {
            ready = true;
            everReady = true;
            readyAt = DateTime.UtcNow;
            tray.Text = "AutoTradingPlatform · " + address;
            stopItem.Enabled = true;
            if (window != null)
                window.ShowReady();
            Log("Ready: " + address);
            if (openPending)
                RequestOpen(explicitPending);
        }
    }

    private void ShowWindow()
    {
        if (window == null || window.IsDisposed)
            return;
        window.Show();
        window.WindowState = FormWindowState.Normal;
        window.Activate();
    }

    // explicit：使用者按「開啟網站」(找不到已開的分頁時開新分頁)；false：啟動時自動開啟
    private void RequestOpen(bool explicitRequest)
    {
        if (stopped)
        {
            // 網站已停止：重新啟動網站後再開啟
            try { StartSite(); }
            catch (Exception error)
            {
                MessageBox.Show(window, "無法重新啟動網站：" + error.Message, GuiLauncher.Title, MessageBoxButtons.OK, MessageBoxIcon.Error);
                return;
            }
            tray.Text = "網站啟動中";
            if (window != null)
                window.ShowStarting();
        }
        openPending = !ready;
        explicitPending = explicitRequest;
        if (!ready || checkingPages)
            return;
        checkingPages = true;
        new Thread(() => OpenOrFocus(explicitRequest)) { IsBackground = true }.Start();
    }

    // 已開著網站分頁：切到該分頁並把瀏覽器視窗帶到前面；沒有才開新分頁。
    // 先依分頁標題找：瀏覽器的睡眠分頁 (Edge 預設閒置一段時間就睡眠)、或重開瀏覽器後還原但尚未載入的分頁
    // 都沒有連線，只看連線數會誤判成沒有分頁而多開一個；這些分頁的標題仍是網站標題，切過去就會重新載入並連線。
    // 找不到時，網站剛啟動的幾秒內舊分頁可能還在重新連線 (標題可能尚未出現)，等一下再判斷
    private void OpenOrFocus(bool explicitRequest)
    {
        try
        {
            if (BrowserTabs.Focus())
            {
                Log("Switched to the open page (" + ConnectedPages() + " connected).");
                return;
            }
            if (RestoreSession())
                return;
            DateTime until = readyAt.AddSeconds(4.5);
            int pages = ConnectedPages();
            while (!cancelled && pages == 0 && DateTime.UtcNow < until)
            {
                Thread.Sleep(250);
                pages = ConnectedPages();
            }
            if (cancelled)
                return;
            if (pages > 0)
            {
                if (BrowserTabs.Focus())
                {
                    Log("Switched to the open page.");
                    return;
                }
                Log("Open page found but its tab could not be selected.");
                if (!explicitRequest)
                    return;
            }
            Log("No open page found; opening a new tab.");
            Open(address);
        }
        finally { checkingPages = false; }
    }

    // 瀏覽器沒開、且設定為「繼續上次瀏覽」：用網址開瀏覽器會先還原上次的分頁 (含網站分頁) 再多開一個網址分頁。
    // 改成只啟動瀏覽器，等它還原後切到網站分頁；還原出來沒有網站分頁才回到開新分頁
    private bool RestoreSession()
    {
        DefaultBrowser browser = DefaultBrowser.Find();
        if (browser == null || !browser.RestoresSession || BrowserTabs.HasWindow(browser.Process))
            return false;
        Log("Starting " + browser.Process + " without the address to restore its last session.");
        try { Process.Start(new ProcessStartInfo(browser.Exe) { UseShellExecute = false }); }
        catch (Exception error)
        {
            Log("Browser start failed: " + error.Message);
            return false;
        }
        DateTime limit = DateTime.UtcNow.AddSeconds(15), shown = DateTime.MaxValue;
        while (!cancelled && DateTime.UtcNow < limit)
        {
            Thread.Sleep(400);
            if (BrowserTabs.Focus())
            {
                Log("Switched to the restored page.");
                return true;
            }
            // 視窗出現後再給 3 秒還原分頁；仍沒有網站分頁就是上次沒開著網站
            if (shown == DateTime.MaxValue && BrowserTabs.HasWindow(browser.Process))
                shown = DateTime.UtcNow;
            else if (DateTime.UtcNow > shown.AddSeconds(3))
                break;
        }
        Log("Restored session has no site page.");
        return false;
    }

    private int ConnectedPages()
    {
        try
        {
            var request = (HttpWebRequest)WebRequest.Create(address + "/api/clients");
            request.Proxy = null;
            request.Timeout = 700;
            request.ReadWriteTimeout = 700;
            using (var response = (HttpWebResponse)request.GetResponse())
            using (var reader = new StreamReader(response.GetResponseStream()))
            {
                int count;
                return Int32.TryParse(reader.ReadToEnd().Trim(), out count) ? count : 0;
            }
        }
        catch (WebException) { return 0; }
        catch (IOException) { return 0; }
    }

    private static void Open(string target)
    {
        try { Process.Start(new ProcessStartInfo(target) { UseShellExecute = true }); }
        catch (Exception error)
        {
            MessageBox.Show("無法開啟 " + target + "\n" + error.Message, GuiLauncher.Title,
                            MessageBoxButtons.OK, MessageBoxIcon.Warning);
        }
    }

    private void Log(string line)
    {
        if (String.IsNullOrEmpty(line))
            return;
        lock (logLock)
            try { File.AppendAllText(logPath, line + Environment.NewLine, Encoding.UTF8); }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
    }

    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            cancelled = true;
            timer.Dispose();
            tray.Visible = false;
            tray.Dispose();
            menu.Dispose();
            // 關閉 job 會結束網站與回測 worker；交易程式以 CREATE_BREAKAWAY_FROM_JOB 啟動，不在 job 內
            if (processTree != null)
                processTree.Dispose();
            if (server != null)
                server.Dispose();
        }
        base.Dispose(disposing);
        if (disposing && appIcon != null)
            appIcon.Dispose();
    }
}

// 預設瀏覽器 (http 的 UserChoice)：執行檔，以及啟動時是否「繼續上次瀏覽」(只判斷 Chromium 系列；其他瀏覽器視為否)
internal sealed class DefaultBrowser
{
    internal string Exe;
    internal string Process;
    internal bool RestoresSession;

    // ProgId → 使用者資料夾 (LOCALAPPDATA 下)、設定檔沒寫 restore_on_startup 時的預設 (Brave 預設繼續上次瀏覽)
    private static readonly Dictionary<string, KeyValuePair<string, bool>> Chromium = new Dictionary<string, KeyValuePair<string, bool>>(StringComparer.OrdinalIgnoreCase) {
        { "BraveHTML", new KeyValuePair<string, bool>(@"BraveSoftware\Brave-Browser\User Data", true) },
        { "ChromeHTML", new KeyValuePair<string, bool>(@"Google\Chrome\User Data", false) },
        { "MSEdgeHTM", new KeyValuePair<string, bool>(@"Microsoft\Edge\User Data", false) },
    };

    internal static DefaultBrowser Find()
    {
        try
        {
            string progId;
            using (var key = Microsoft.Win32.Registry.CurrentUser.OpenSubKey(@"Software\Microsoft\Windows\Shell\Associations\UrlAssociations\http\UserChoice"))
                progId = key == null ? null : key.GetValue("ProgId") as string;
            KeyValuePair<string, bool> info;
            if (String.IsNullOrEmpty(progId) || !Chromium.TryGetValue(progId, out info))
                return null;
            string command;
            using (var key = Microsoft.Win32.Registry.ClassesRoot.OpenSubKey(progId + @"\shell\open\command"))
                command = key == null ? null : key.GetValue("") as string;
            Match exe = Regex.Match(command ?? "", "^\\s*\"([^\"]+\\.exe)\"|^\\s*(\\S+\\.exe)", RegexOptions.IgnoreCase);
            string path = exe.Success ? (exe.Groups[1].Success ? exe.Groups[1].Value : exe.Groups[2].Value) : null;
            if (path == null || !File.Exists(path))
                return null;
            string data = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), info.Key);
            string profile = "Default";
            Match last = Regex.Match(File.ReadAllText(Path.Combine(data, "Local State"), Encoding.UTF8), "\"last_used\"\\s*:\\s*\"([^\"]+)\"");
            if (last.Success)
                profile = last.Groups[1].Value;
            Match restore = Regex.Match(File.ReadAllText(Path.Combine(data, profile, "Preferences"), Encoding.UTF8), "\"restore_on_startup\"\\s*:\\s*(\\d+)");
            bool restores = restore.Success ? restore.Groups[1].Value == "1" : info.Value;
            return new DefaultBrowser { Exe = path, Process = Path.GetFileNameWithoutExtension(path), RestoresSession = restores };
        }
        catch (Exception) { return null; }
    }
}

// 以 UI Automation 找出瀏覽器中標題為「… · AutoTradingPlatform」的分頁，選取並把視窗帶到前面
internal static class BrowserTabs
{
    private static readonly HashSet<string> Browsers = new HashSet<string>(StringComparer.OrdinalIgnoreCase) {
        "chrome", "msedge", "firefox", "brave", "opera", "vivaldi"
    };

    internal static bool Focus()
    {
        try
        {
            var pids = new HashSet<int>();
            foreach (Process process in Process.GetProcesses())
            {
                try { if (Browsers.Contains(process.ProcessName)) pids.Add(process.Id); }
                catch (InvalidOperationException) { }
                finally { process.Dispose(); }
            }
            if (pids.Count == 0)
                return false;
            var windows = AutomationElement.RootElement.FindAll(TreeScope.Children,
                new PropertyCondition(AutomationElement.ControlTypeProperty, ControlType.Window));
            var tabCondition = new PropertyCondition(AutomationElement.ControlTypeProperty, ControlType.TabItem);
            foreach (AutomationElement window in windows)
            {
                if (!pids.Contains(window.Current.ProcessId))
                    continue;
                foreach (AutomationElement tab in window.FindAll(TreeScope.Descendants, tabCondition))
                {
                    if (!IsSite(tab.Current.Name))
                        continue;
                    object pattern;
                    if (tab.TryGetCurrentPattern(SelectionItemPattern.Pattern, out pattern))
                        ((SelectionItemPattern)pattern).Select();
                    else if (tab.TryGetCurrentPattern(InvokePattern.Pattern, out pattern))
                        ((InvokePattern)pattern).Invoke();
                    var handle = new IntPtr(window.Current.NativeWindowHandle);
                    if (IsIconic(handle))
                        ShowWindow(handle, 9);  // SW_RESTORE
                    SetForegroundWindow(handle);
                    return true;
                }
            }
        }
        catch (Exception) { }
        return false;
    }

    // 這個瀏覽器是否有開著的視窗 (只剩背景程序、例如 Edge 啟動加速，不算)
    internal static bool HasWindow(string processName)
    {
        try
        {
            var pids = new HashSet<int>();
            foreach (Process process in Process.GetProcessesByName(processName))
            {
                pids.Add(process.Id);
                process.Dispose();
            }
            if (pids.Count == 0)
                return false;
            foreach (AutomationElement window in AutomationElement.RootElement.FindAll(TreeScope.Children,
                         new PropertyCondition(AutomationElement.ControlTypeProperty, ControlType.Window)))
                if (pids.Contains(window.Current.ProcessId))
                    return true;
        }
        catch (Exception) { }
        return false;
    }

    // 網站分頁標題：「頁面名稱 · AutoTradingPlatform」(載入中為「AutoTradingPlatform」)
    private static bool IsSite(string name)
    {
        if (String.IsNullOrEmpty(name))
            return false;
        return name.Contains("· " + GuiLauncher.Title) || name.Trim() == GuiLauncher.Title ||
               name.StartsWith(GuiLauncher.Title + " - ", StringComparison.Ordinal);
    }

    [DllImport("user32.dll")]
    private static extern bool SetForegroundWindow(IntPtr handle);
    [DllImport("user32.dll")]
    private static extern bool ShowWindow(IntPtr handle, int command);
    [DllImport("user32.dll")]
    private static extern bool IsIconic(IntPtr handle);
}

// 啟動器視窗：配色與網站相同 (深色／淺色跟隨網站的主題設定)
internal sealed class LauncherTheme
{
    internal bool Dark;
    internal Color Bg, Surface, Soft, Ink, Muted, Line, Accent, Up, Down;

    internal static LauncherTheme Load()
    {
        bool light = false;
        try
        {
            string prefs = File.ReadAllText(Path.Combine(LauncherPaths.Project, "runtime", "gui", "preferences.json"), Encoding.UTF8);
            light = Regex.IsMatch(prefs, "\"theme\"\\s*:\\s*\"light\"");
        }
        catch (Exception) { }
        return light
            ? new LauncherTheme { Dark = false, Bg = Hex("#f4f5f7"), Surface = Hex("#ffffff"), Soft = Hex("#f0f2f5"), Ink = Hex("#14181d"),
                                  Muted = Hex("#5d6670"), Line = Hex("#dfe3e8"), Accent = Hex("#1f6feb"), Up = Hex("#d9304a"), Down = Hex("#0f8a5f") }
            : new LauncherTheme { Dark = true, Bg = Hex("#000000"), Surface = Hex("#0d1014"), Soft = Hex("#13171c"), Ink = Hex("#e8eaed"),
                                  Muted = Hex("#8b939c"), Line = Hex("#232a31"), Accent = Hex("#4c9aff"), Up = Hex("#ff4d5e"), Down = Hex("#2bc48a") };
    }

    internal static Color Hex(string value)
    {
        return ColorTranslator.FromHtml(value);
    }

    internal static Color Mix(Color a, Color b, double weight)
    {
        return Color.FromArgb((int)(a.R + (b.R - a.R) * weight), (int)(a.G + (b.G - a.G) * weight), (int)(a.B + (b.B - a.B) * weight));
    }

    internal static GraphicsPath Round(RectangleF r, float radius)
    {
        var path = new GraphicsPath();
        float d = Math.Min(radius * 2, Math.Min(r.Width, r.Height));
        path.AddArc(r.X, r.Y, d, d, 180, 90);
        path.AddArc(r.Right - d, r.Y, d, d, 270, 90);
        path.AddArc(r.Right - d, r.Bottom - d, d, d, 0, 90);
        path.AddArc(r.X, r.Bottom - d, d, d, 90, 90);
        path.CloseFigure();
        return path;
    }
}

internal enum ButtonKind { Normal, Primary, Danger }

// 圓角按鈕 (同網站 .btn / .btn.primary / .btn.danger)
internal sealed class ThemedButton : Control
{
    private readonly LauncherTheme theme;
    private readonly ButtonKind kind;
    private bool hover, pressed;

    internal ThemedButton(string text, ButtonKind kind, LauncherTheme theme)
    {
        this.theme = theme;
        this.kind = kind;
        Text = text;
        SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer |
                 ControlStyles.ResizeRedraw | ControlStyles.Selectable, true);
        Cursor = Cursors.Hand;
        TabStop = true;
        Margin = new Padding(0, 0, 8, 0);
    }

    protected override void OnFontChanged(EventArgs e)
    {
        base.OnFontChanged(e);
        Size size = TextRenderer.MeasureText(Text, Font);
        Size = new Size(size.Width + 30, Math.Max(36, size.Height + 16));
    }

    protected override void OnMouseEnter(EventArgs e) { hover = true; Invalidate(); base.OnMouseEnter(e); }
    protected override void OnMouseLeave(EventArgs e) { hover = pressed = false; Invalidate(); base.OnMouseLeave(e); }
    protected override void OnMouseDown(MouseEventArgs e) { pressed = true; Focus(); Invalidate(); base.OnMouseDown(e); }
    protected override void OnMouseUp(MouseEventArgs e) { pressed = false; Invalidate(); base.OnMouseUp(e); }
    protected override void OnGotFocus(EventArgs e) { Invalidate(); base.OnGotFocus(e); }
    protected override void OnLostFocus(EventArgs e) { Invalidate(); base.OnLostFocus(e); }
    protected override void OnEnabledChanged(EventArgs e) { Cursor = Enabled ? Cursors.Hand : Cursors.Default; Invalidate(); base.OnEnabledChanged(e); }

    protected override void OnKeyUp(KeyEventArgs e)
    {
        if (e.KeyCode == Keys.Space || e.KeyCode == Keys.Enter)
            OnClick(EventArgs.Empty);
        base.OnKeyUp(e);
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        Graphics g = e.Graphics;
        g.SmoothingMode = SmoothingMode.AntiAlias;
        g.Clear(Parent != null ? Parent.BackColor : theme.Surface);
        Color fill = kind == ButtonKind.Primary ? theme.Accent : theme.Soft;
        Color border = kind == ButtonKind.Primary ? theme.Accent : theme.Line;
        Color ink = kind == ButtonKind.Primary ? Color.White : kind == ButtonKind.Danger ? theme.Up : theme.Ink;
        if (Enabled && (hover || pressed))
        {
            fill = LauncherTheme.Mix(fill, kind == ButtonKind.Primary ? Color.White : theme.Ink, pressed ? 0.16 : 0.08);
            if (kind != ButtonKind.Primary)
                border = LauncherTheme.Mix(border, theme.Ink, 0.2);
        }
        if (Focused && Enabled)
            border = theme.Accent;
        if (!Enabled)
        {
            Color back = Parent != null ? Parent.BackColor : theme.Surface;
            fill = LauncherTheme.Mix(fill, back, 0.5);
            border = LauncherTheme.Mix(border, back, 0.5);
            ink = LauncherTheme.Mix(ink, back, 0.55);
        }
        var rect = new RectangleF(0.5f, 0.5f, Width - 1.5f, Height - 1.5f);
        using (GraphicsPath path = LauncherTheme.Round(rect, 9))
        using (var brush = new SolidBrush(fill))
        using (var pen = new Pen(border))
        {
            g.FillPath(brush, path);
            g.DrawPath(pen, path);
        }
        TextRenderer.DrawText(g, Text, Font, ClientRectangle, ink,
                              TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
    }
}

// 狀態燈 (同網站 .pill)
internal sealed class StatusPill : Control
{
    private Color tone;

    internal StatusPill(LauncherTheme theme)
    {
        tone = theme.Muted;
        SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
        Margin = new Padding(10, 2, 0, 0);
    }

    internal void Set(string text, Color color)
    {
        Text = text;
        tone = color;
        Size size = TextRenderer.MeasureText(text, Font);
        Size = new Size(size.Width + 34, size.Height + 10);
        Invalidate();
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        Graphics g = e.Graphics;
        g.SmoothingMode = SmoothingMode.AntiAlias;
        Color back = Parent != null ? Parent.BackColor : Color.Black;
        g.Clear(back);
        using (GraphicsPath path = LauncherTheme.Round(new RectangleF(0, 0, Width - 1, Height - 1), Height / 2f))
        using (var brush = new SolidBrush(LauncherTheme.Mix(back, tone, 0.16)))
            g.FillPath(brush, path);
        using (var dot = new SolidBrush(tone))
            g.FillEllipse(dot, 11, Height / 2f - 3.5f, 7, 7);
        TextRenderer.DrawText(g, Text, Font, new Rectangle(24, 0, Width - 30, Height), tone,
                              TextFormatFlags.VerticalCenter | TextFormatFlags.Left | TextFormatFlags.NoPadding);
    }
}

// 說明區塊 (同網站的 card：圓角、細框)
internal sealed class NoteCard : Panel
{
    private readonly LauncherTheme theme;

    internal NoteCard(LauncherTheme theme)
    {
        this.theme = theme;
        BackColor = theme.Soft;
        Padding = new Padding(14, 11, 14, 11);
        SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        Graphics g = e.Graphics;
        g.SmoothingMode = SmoothingMode.AntiAlias;
        g.Clear(Parent != null ? Parent.BackColor : theme.Surface);
        using (GraphicsPath path = LauncherTheme.Round(new RectangleF(0.5f, 0.5f, Width - 1.5f, Height - 1.5f), 10))
        using (var brush = new SolidBrush(theme.Soft))
        using (var pen = new Pen(theme.Line))
        {
            g.FillPath(brush, path);
            g.DrawPath(pen, path);
        }
    }
}

internal sealed class LauncherWindow : Form
{
    private readonly LauncherTheme theme = LauncherTheme.Load();
    private readonly StatusPill pill;
    private readonly Label hint;
    private readonly ThemedButton openSite;
    private readonly ThemedButton stopSite;
    private readonly NotifyIcon tray;
    private bool hintShown;

    internal LauncherWindow(string address, Icon icon, Action openBrowser, Action openLog, Action stopService, Action exitApp, NotifyIcon trayIcon)
    {
        tray = trayIcon;
        Text = GuiLauncher.Title;
        Icon = icon;
        AutoScaleMode = AutoScaleMode.Dpi;
        Font = new Font("Microsoft JhengHei UI", 10f);
        BackColor = theme.Surface;
        ForeColor = theme.Ink;
        FormBorderStyle = FormBorderStyle.FixedSingle;
        MaximizeBox = false;
        StartPosition = FormStartPosition.CenterScreen;
        AutoSize = true;
        AutoSizeMode = AutoSizeMode.GrowAndShrink;

        var layout = new FlowLayoutPanel {
            AutoSize = true, AutoSizeMode = AutoSizeMode.GrowAndShrink,
            FlowDirection = FlowDirection.TopDown, WrapContents = false,
            Padding = new Padding(22, 18, 22, 20), BackColor = theme.Surface
        };

        var head = new FlowLayoutPanel { AutoSize = true, WrapContents = false, Margin = new Padding(0, 0, 0, 6), BackColor = theme.Surface };
        head.Controls.Add(new Label {
            AutoSize = true, Text = "AutoTradingPlatform", Font = new Font(Font.FontFamily, 13f, FontStyle.Bold),
            ForeColor = theme.Ink, Margin = new Padding(0, 0, 0, 0)
        });
        pill = new StatusPill(theme) { Font = new Font(Font.FontFamily, 9f, FontStyle.Bold) };
        pill.Set("啟動中", theme.Accent);
        head.Controls.Add(pill);
        layout.Controls.Add(head);

        var link = new LinkLabel {
            AutoSize = true, Text = address, LinkColor = theme.Accent, ActiveLinkColor = theme.Accent, VisitedLinkColor = theme.Accent,
            LinkBehavior = LinkBehavior.HoverUnderline, Margin = new Padding(1, 0, 0, 4)
        };
        link.LinkClicked += (_, __) => openBrowser();
        layout.Controls.Add(link);
        hint = new Label { AutoSize = true, ForeColor = theme.Muted, Margin = new Padding(1, 0, 0, 0), Text = "啟動本機網站中…" };
        layout.Controls.Add(hint);

        var note = new NoteCard(theme) { AutoSize = true, AutoSizeMode = AutoSizeMode.GrowAndShrink, Margin = new Padding(0, 12, 0, 16) };
        note.Controls.Add(new Label {
            AutoSize = true, ForeColor = theme.Muted, BackColor = theme.Soft, Font = new Font(Font.FontFamily, 9.5f),
            Text = "關閉所有網頁、按「停止服務」：關閉網站與回測平台\n按「退出程式」：關閉整個平台服務\n按 X：縮小到系統匣\n以上都不會停止交易程式",
            Location = new Point(14, 11)
        });
        layout.Controls.Add(note);

        var actions = new FlowLayoutPanel { AutoSize = true, WrapContents = false, Margin = new Padding(0), BackColor = theme.Surface };
        openSite = AddButton(actions, "開啟網站", ButtonKind.Primary, openBrowser);
        openSite.Enabled = false;
        AddButton(actions, "啟動紀錄", ButtonKind.Normal, openLog);
        stopSite = AddButton(actions, "停止服務", ButtonKind.Danger, stopService);
        stopSite.Enabled = false;
        AddButton(actions, "退出程式", ButtonKind.Normal, exitApp);
        layout.Controls.Add(actions);
        Controls.Add(layout);
    }

    // 標題列也用深色／淺色 (Windows 10 1809+、Windows 11)
    protected override void OnHandleCreated(EventArgs e)
    {
        base.OnHandleCreated(e);
        try
        {
            int dark = theme.Dark ? 1 : 0;
            DwmSetWindowAttribute(Handle, 20, ref dark, 4);
            int caption = ColorTranslator.ToWin32(theme.Surface);
            DwmSetWindowAttribute(Handle, 35, ref caption, 4);
        }
        catch (Exception) { }
    }

    [DllImport("dwmapi.dll")]
    private static extern int DwmSetWindowAttribute(IntPtr hwnd, int attribute, ref int value, int size);

    // 按 X 只把視窗收到系統匣，網站繼續執行
    protected override void OnFormClosing(FormClosingEventArgs e)
    {
        if (e.CloseReason == CloseReason.UserClosing)
        {
            e.Cancel = true;
            Hide();
            if (!hintShown)
            {
                hintShown = true;
                tray.ShowBalloonTip(4000, GuiLauncher.Title, "啟動器已縮小到系統匣。右鍵選單可「停止服務」或「退出程式」。", ToolTipIcon.Info);
            }
            return;
        }
        base.OnFormClosing(e);
    }

    internal void ShowReady()
    {
        pill.Set("網站運作中", theme.Down);
        hint.Text = "網站與回測平台運作中";
        openSite.Enabled = true;
        stopSite.Enabled = true;
    }

    internal void ShowStarting()
    {
        pill.Set("啟動中", theme.Accent);
        hint.Text = "啟動本機網站中…";
        stopSite.Enabled = false;
    }

    internal void ShowStopped()
    {
        pill.Set("已停止", theme.Muted);
        hint.Text = "網站已停止（交易程式不受影響），按「開啟網站」重新啟動";
        openSite.Enabled = true;
        stopSite.Enabled = false;
    }

    private ThemedButton AddButton(FlowLayoutPanel row, string label, ButtonKind kind, Action onClick)
    {
        var button = new ThemedButton(label, kind, theme) { Font = new Font(Font.FontFamily, 10f, FontStyle.Bold) };
        button.Click += (_, __) => onClick();
        row.Controls.Add(button);
        return button;
    }
}

internal static class LocalListener
{
    private const int InsufficientBuffer = 122;
    private const int NotSupported = 50;
    private const int OwnerPidListener = 3;

    internal static void StopOwners(int port, Action<string> log)
    {
        int launcherId;
        using (Process current = Process.GetCurrentProcess())
            launcherId = current.Id;
        var elapsed = Stopwatch.StartNew();
        while (elapsed.Elapsed < TimeSpan.FromSeconds(8))
        {
            var owners = FindOwners(port);
            if (owners.Count == 0)
                return;
            foreach (int pid in owners)
            {
                if (pid <= 4 || pid == launcherId)
                    throw new InvalidOperationException("無法安全停止連接埠 " + port + " 的系統程序（PID " + pid + "）。");
                try
                {
                    using (Process owner = Process.GetProcessById(pid))
                    {
                        // Pin the process identity and recheck the listener before termination.
                        IntPtr handle = owner.Handle;
                        if (owner.HasExited || !FindOwners(port).Contains(pid))
                            continue;
                        log("Stopping previous TCP listener on " + port + " (PID " + pid + ").");
                        owner.Kill();
                        if (!owner.WaitForExit(3000))
                            throw new TimeoutException("上一個 " + port + " 服務未在時限內停止（PID " + pid + "）。");
                    }
                }
                catch (ArgumentException) { } // The listener exited after enumeration.
                catch (InvalidOperationException)
                {
                    if (FindOwners(port).Contains(pid))
                        throw;
                }
                catch (Win32Exception error)
                {
                    if (FindOwners(port).Contains(pid))
                        throw new InvalidOperationException("無法停止 " + port + " 服務（PID " + pid + "）：" + error.Message, error);
                }
            }
            Thread.Sleep(100);
        }
        throw new TimeoutException("連接埠 " + port + " 仍被占用，可能有服務正在自動重啟。");
    }

    private static HashSet<int> FindOwners(int port)
    {
        var owners = new HashSet<int>();
        ReadTable(2, 24, 8, port, owners);   // AF_INET / MIB_TCPROW_OWNER_PID
        ReadTable(23, 56, 20, port, owners); // AF_INET6 / MIB_TCP6ROW_OWNER_PID
        return owners;
    }

    private static void ReadTable(int family, int rowSize, int portOffset, int port, HashSet<int> owners)
    {
        int size = 0;
        int status = GetExtendedTcpTable(IntPtr.Zero, ref size, false, family, OwnerPidListener, 0);
        for (int attempt = 0; status == InsufficientBuffer && attempt < 4; attempt++)
        {
            IntPtr buffer = Marshal.AllocHGlobal(size);
            try
            {
                status = GetExtendedTcpTable(buffer, ref size, false, family, OwnerPidListener, 0);
                if (status != 0)
                    continue;
                int count = Marshal.ReadInt32(buffer);
                for (int index = 0; index < count; index++)
                {
                    int row = sizeof(int) + index * rowSize;
                    if (Marshal.ReadInt32(buffer, row + (family == 2 ? 0 : rowSize - 2*sizeof(int))) != 2)
                        continue; // MIB_TCP_STATE_LISTEN
                    short encoded = unchecked((short)Marshal.ReadInt32(buffer, row + portOffset));
                    int localPort = unchecked((ushort)IPAddress.NetworkToHostOrder(encoded));
                    if (localPort == port)
                        owners.Add(Marshal.ReadInt32(buffer, row + rowSize - sizeof(int)));
                }
                return;
            }
            finally { Marshal.FreeHGlobal(buffer); }
        }
        if (status != 0 && status != NotSupported)
            throw new Win32Exception(status);
    }

    [DllImport("iphlpapi.dll")]
    private static extern int GetExtendedTcpTable(IntPtr table, ref int size, bool ordered, int family, int tableClass, uint reserved);
}

// 執行檔放在專案的 gui\launcher 內時，以所在位置找專案 (clone 到其他路徑也能用)；
// Python 優先用建置時記錄的路徑，找不到再用 PATH 上的 python.exe
internal static class LauncherPaths
{
    internal static readonly string Project = FindProject();
    internal static readonly string Python = FindPython();

    private static string FindProject()
    {
        try
        {
            var dir = new DirectoryInfo(AppDomain.CurrentDomain.BaseDirectory);
            for (int i = 0; dir != null && i < 4; i++, dir = dir.Parent)
                if (File.Exists(Path.Combine(dir.FullName, "run.py")) && File.Exists(Path.Combine(dir.FullName, "gui", "__main__.py")))
                    return dir.FullName;
        }
        catch (Exception) { }
        return LauncherBuild.Project;
    }

    private static string FindPython()
    {
        if (File.Exists(LauncherBuild.Python))
            return LauncherBuild.Python;
        foreach (string folder in (Environment.GetEnvironmentVariable("PATH") ?? "").Split(Path.PathSeparator))
        {
            try
            {
                string candidate = Path.Combine(folder.Trim().Trim('"'), "python.exe");
                // WindowsApps 內的是 Microsoft Store 的安裝捷徑，不是真的 Python
                if (File.Exists(candidate) && candidate.IndexOf("WindowsApps", StringComparison.OrdinalIgnoreCase) < 0)
                    return candidate;
            }
            catch (ArgumentException) { }
        }
        return LauncherBuild.Python;
    }
}

internal sealed class ProcessTree : IDisposable
{
    private IntPtr handle;

    internal ProcessTree()
    {
        handle = CreateJobObject(IntPtr.Zero, null);
        if (handle == IntPtr.Zero)
            throw Win32Failure();
        var limits = new ExtendedLimits();
        // KILL_ON_JOB_CLOSE：啟動器結束時一併結束網站；BREAKAWAY_OK：允許交易程式脫離 job 獨立執行
        limits.Basic.Flags = 0x2000 | 0x800; // JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_BREAKAWAY_OK
        if (!SetInformationJobObject(handle, 9, ref limits, Marshal.SizeOf(limits)))
        {
            Exception error = Win32Failure();
            Dispose();
            throw error;
        }
    }

    internal void Add(Process process)
    {
        if (!AssignProcessToJobObject(handle, process.Handle))
            throw Win32Failure();
    }

    public void Dispose()
    {
        if (handle != IntPtr.Zero)
        {
            CloseHandle(handle);
            handle = IntPtr.Zero;
        }
    }

    private static Exception Win32Failure()
    {
        return new System.ComponentModel.Win32Exception(Marshal.GetLastWin32Error());
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct BasicLimits
    {
        public long ProcessTime, JobTime;
        public uint Flags;
        public UIntPtr MinimumWorkingSet, MaximumWorkingSet;
        public uint ActiveProcessLimit;
        public UIntPtr Affinity;
        public uint PriorityClass, SchedulingClass;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct IoCounters
    {
        public ulong ReadOperations, WriteOperations, OtherOperations, ReadBytes, WriteBytes, OtherBytes;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct ExtendedLimits
    {
        public BasicLimits Basic;
        public IoCounters Io;
        public UIntPtr ProcessMemory, JobMemory, PeakProcessMemory, PeakJobMemory;
    }

    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    private static extern IntPtr CreateJobObject(IntPtr attributes, string name);
    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool SetInformationJobObject(IntPtr job, int kind, ref ExtendedLimits limits, int size);
    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool AssignProcessToJobObject(IntPtr job, IntPtr process);
    [DllImport("kernel32.dll")]
    private static extern bool CloseHandle(IntPtr handle);
}
