using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Windows.Forms;

internal static class BacktestLauncher
{
    internal const string Title = "策略回測工作區";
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
            string prefix = @"Local\BacktestLauncher-" + identity;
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
                                throw new InvalidOperationException("上一個回測啟動器未在時限內停止。");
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
    private readonly Process server;
    private readonly ProcessTree processTree;
    private readonly Icon appIcon;
    private readonly NotifyIcon tray;
    private readonly ContextMenuStrip menu;
    private readonly LauncherWindow window;
    private readonly System.Windows.Forms.Timer timer;
    private readonly EventWaitHandle openSignal;
    private readonly EventWaitHandle stopSignal;
    private readonly string address;
    private readonly string logPath;
    private readonly object logLock = new object();
    private readonly DateTime deadline = DateTime.UtcNow.AddSeconds(90);
    private volatile bool healthy;
    private volatile bool cancelled;
    private bool openPending;
    private bool ready;

    internal LauncherSession(int port, bool openBrowser, EventWaitHandle open, EventWaitHandle stop)
    {
        string app = Path.Combine(LauncherPaths.Project, "trader", "backtester", "app.py");
        if (!File.Exists(app))
            throw new FileNotFoundException("找不到回測網站：" + app);
        if (!File.Exists(LauncherPaths.Python))
            throw new FileNotFoundException("找不到 Python 環境：" + LauncherPaths.Python);
        openSignal = open;
        stopSignal = stop;
        openPending = openBrowser;
        address = "http://127.0.0.1:" + port;
        string logDirectory = Path.Combine(LauncherPaths.Project, "runtime", "backtester");
        Directory.CreateDirectory(logDirectory);
        logPath = Path.Combine(logDirectory, "launcher-" + port + ".log");
        File.WriteAllText(logPath, DateTime.Now.ToString("s") + " " + address + Environment.NewLine);
        if (port == BacktestLauncher.ReservedPort)
            LocalListener.StopOwners(port, Log);
        CheckPort(port);

        var start = new ProcessStartInfo {
            FileName = LauncherPaths.Python,
            Arguments = "-u -m streamlit run \"" + app + "\" --server.address=127.0.0.1 --server.port=" + port
                + " --server.headless=true --browser.gatherUsageStats=false",
            WorkingDirectory = LauncherPaths.Project,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8
        };
        start.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
        processTree = new ProcessTree();
        server = new Process { StartInfo = start };
        try
        {
            server.OutputDataReceived += (_, eventArgs) => Log(eventArgs.Data);
            server.ErrorDataReceived += (_, eventArgs) => Log(eventArgs.Data);
            if (!server.Start())
                throw new InvalidOperationException("無法啟動 Streamlit。");
            processTree.Add(server);
            server.BeginOutputReadLine();
            server.BeginErrorReadLine();
        }
        catch
        {
            try { if (!server.HasExited) server.Kill(); }
            catch (InvalidOperationException) { }
            processTree.Dispose();
            server.Dispose();
            throw;
        }

        appIcon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
        Icon icon = appIcon ?? SystemIcons.Application;
        tray = new NotifyIcon { Icon = icon, Text = "回測網站啟動中", Visible = true };
        menu = new ContextMenuStrip();
        menu.Items.Add("開啟回測網站", null, (_, __) => RequestOpen());
        menu.Items.Add("開啟啟動紀錄", null, (_, __) => Open(logPath));
        menu.Items.Add("停止網站並離開", null, (_, __) => ExitThread());
        tray.ContextMenuStrip = menu;
        tray.DoubleClick += (_, __) => RequestOpen();
        if (openBrowser)
        {
            window = new LauncherWindow(address, icon, RequestOpen, () => Open(logPath));
            MainForm = window;
        }
        timer = new System.Windows.Forms.Timer { Interval = 200 };
        timer.Tick += (_, __) => CheckSession();
        timer.Start();
        var probe = new Thread(WaitForServer) { IsBackground = true };
        probe.Start();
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

    private void WaitForServer()
    {
        while (!cancelled && DateTime.UtcNow < deadline)
        {
            try
            {
                var request = (HttpWebRequest)WebRequest.Create(address + "/_stcore/health");
                request.Proxy = null;
                request.Timeout = 700;
                request.ReadWriteTimeout = 700;
                using (var response = (HttpWebResponse)request.GetResponse())
                using (var reader = new StreamReader(response.GetResponseStream()))
                {
                    if (response.StatusCode == HttpStatusCode.OK && reader.ReadToEnd().Trim() == "ok")
                    {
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
            RequestOpen();
        if (server.HasExited || (!ready && !healthy && DateTime.UtcNow >= deadline))
        {
            timer.Stop();
            Log(server.HasExited ? "Streamlit exit code: " + server.ExitCode : "Streamlit startup timed out.");
            MessageBox.Show(window, "回測網站未能啟動或已停止。\n啟動紀錄：" + logPath, BacktestLauncher.Title,
                            MessageBoxButtons.OK, MessageBoxIcon.Error);
            ExitThread();
            return;
        }
        if (!ready && healthy)
        {
            ready = true;
            tray.Text = "策略回測工作區 · " + address;
            if (window != null)
                window.ShowReady();
            Log("Ready: " + address);
            if (openPending)
                RequestOpen();
        }
    }

    private void RequestOpen()
    {
        openPending = !ready;
        if (ready)
            Open(address);
    }

    private static void Open(string target)
    {
        try { Process.Start(new ProcessStartInfo(target) { UseShellExecute = true }); }
        catch (Exception error)
        {
            MessageBox.Show("無法開啟 " + target + "\n" + error.Message, BacktestLauncher.Title,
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
            // Closing the job also stops any workers started by Streamlit.
            processTree.Dispose();
            server.Dispose();
        }
        base.Dispose(disposing);
        if (disposing && appIcon != null)
            appIcon.Dispose();
    }
}

internal sealed class LauncherWindow : Form
{
    private readonly Label status;
    private readonly Button openSite;

    internal LauncherWindow(string address, Icon icon, Action openBrowser, Action openLog)
    {
        Text = BacktestLauncher.Title;
        Icon = icon;
        AutoScaleMode = AutoScaleMode.Font;
        Font = SystemFonts.MessageBoxFont;
        FormBorderStyle = FormBorderStyle.FixedDialog;
        MaximizeBox = false;
        StartPosition = FormStartPosition.CenterScreen;
        AutoSize = true;
        AutoSizeMode = AutoSizeMode.GrowAndShrink;

        var layout = new FlowLayoutPanel {
            AutoSize = true, AutoSizeMode = AutoSizeMode.GrowAndShrink,
            FlowDirection = FlowDirection.TopDown, WrapContents = false,
            Padding = new Padding(16)
        };
        status = new Label { AutoSize = true, Text = "啟動本機回測服務中…", Margin = new Padding(3, 3, 3, 6) };
        layout.Controls.Add(status);
        layout.Controls.Add(new Label { AutoSize = true, Text = address });
        layout.Controls.Add(new Label {
            AutoSize = true, Text = "關閉此視窗即可停止服務。", Margin = new Padding(3, 8, 3, 12)
        });
        var actions = new FlowLayoutPanel { AutoSize = true, WrapContents = false, Margin = new Padding(0) };
        openSite = AddButton(actions, "開啟回測網站", openBrowser);
        openSite.Enabled = false;
        AddButton(actions, "啟動紀錄", openLog);
        AddButton(actions, "停止服務", Close);
        layout.Controls.Add(actions);
        Controls.Add(layout);
    }

    internal void ShowReady()
    {
        status.Text = "本機回測服務運作中";
        openSite.Enabled = true;
    }

    private static Button AddButton(FlowLayoutPanel row, string label, Action onClick)
    {
        var button = new Button { Text = label, AutoSize = true, Padding = new Padding(6, 1, 6, 1) };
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
                            throw new TimeoutException("上一個 8501 服務未在時限內停止（PID " + pid + "）。");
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
                        throw new InvalidOperationException("無法停止 8501 服務（PID " + pid + "）：" + error.Message, error);
                }
            }
            Thread.Sleep(100);
        }
        throw new TimeoutException("連接埠 8501 仍被占用，可能有服務正在自動重啟。");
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

internal sealed class ProcessTree : IDisposable
{
    private IntPtr handle;

    internal ProcessTree()
    {
        handle = CreateJobObject(IntPtr.Zero, null);
        if (handle == IntPtr.Zero)
            throw Win32Failure();
        var limits = new ExtendedLimits();
        limits.Basic.Flags = 0x2000; // JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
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
