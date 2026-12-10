[CmdletBinding()]
param(
    [string]$PythonPath = (Get-Command python.exe -ErrorAction Stop).Source,
    [string]$OutputPath
)

$ErrorActionPreference = 'Stop'
$project = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
$python = (Resolve-Path -LiteralPath $PythonPath).Path
$compiler = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
if (-not (Test-Path -LiteralPath $compiler)) {
    $compiler = Join-Path $env:WINDIR 'Microsoft.NET\Framework\v4.0.30319\csc.exe'
}
if (-not (Test-Path -LiteralPath $compiler)) {
    throw 'The Windows .NET Framework C# compiler (csc.exe) was not found.'
}
if (-not $OutputPath) {
    $OutputPath = Join-Path $PSScriptRoot 'GuiLauncher.exe'
}
$OutputPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputPath)
$outputDirectory = Split-Path -Parent $OutputPath
[IO.Directory]::CreateDirectory($outputDirectory) | Out-Null
$generated = Join-Path ([IO.Path]::GetTempPath()) ("gui-launcher-" + [Guid]::NewGuid().ToString('N') + ".cs")
try {
    $paths = @"
internal static class LauncherBuild
{
    internal const string Project = @"$($project.Replace('"', '""'))";
    internal const string Python = @"$($python.Replace('"', '""'))";
}
"@
    [IO.File]::WriteAllText($generated, $paths, [Text.UTF8Encoding]::new($false))
    $icon = Join-Path $PSScriptRoot 'GuiLauncher.ico'
    # UI Automation：「開啟網站」時切到已開啟的網站分頁
    $wpf = Join-Path (Split-Path -Parent $compiler) 'WPF'
    $automation = @('UIAutomationClient.dll', 'UIAutomationTypes.dll', 'WindowsBase.dll') | ForEach-Object { '/reference:' + (Join-Path $wpf $_) }
    & $compiler /nologo /target:winexe /optimize+ /codepage:65001 /reference:System.Windows.Forms.dll /reference:System.Drawing.dll @automation "/win32icon:$icon" "/out:$OutputPath" (Join-Path $PSScriptRoot 'GuiLauncher.cs') $generated
    if ($LASTEXITCODE -ne 0) {
        throw "Launcher compilation failed with exit code $LASTEXITCODE."
    }
    Write-Output "Launcher created: $OutputPath"
}
finally {
    Remove-Item -LiteralPath $generated -ErrorAction SilentlyContinue
}
