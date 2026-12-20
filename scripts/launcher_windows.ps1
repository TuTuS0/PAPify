# Native WPF GUI launcher for PAPify on Windows (PowerShell 5.1+ STA).
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ForwardArgs
)

$ErrorActionPreference = "Stop"

Add-Type -AssemblyName PresentationFramework
Add-Type -AssemblyName PresentationCore
Add-Type -AssemblyName WindowsBase

# Compiled C# helper avoids PowerShell 5.1 runspace issues on async stdout/stderr events.
$csharpSource = @"
using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.Net.Sockets;
using System.Text;

namespace PapifyLauncher
{
    public sealed class ProcessRunner : IDisposable
    {
        private Process _process;
        private readonly ConcurrentQueue<string> _logs = new ConcurrentQueue<string>();

        public bool IsRunning
        {
            get
            {
                if (_process == null) return false;
                try { return !_process.HasExited; }
                catch { return false; }
            }
        }

        public int ExitCode
        {
            get
            {
                if (_process == null) return -1;
                try { return _process.HasExited ? _process.ExitCode : -1; }
                catch { return -1; }
            }
        }

        public int ProcessId
        {
            get
            {
                if (_process == null) return -1;
                try { return _process.Id; }
                catch { return -1; }
            }
        }

        public void Start(string fileName, string arguments, string workingDirectory)
        {
            StopTree();
            var psi = new ProcessStartInfo
            {
                FileName = fileName,
                Arguments = arguments ?? "",
                WorkingDirectory = workingDirectory,
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                StandardOutputEncoding = Encoding.UTF8,
                StandardErrorEncoding = Encoding.UTF8
            };
            psi.EnvironmentVariables["PYTHONUNBUFFERED"] = "1";
            psi.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";

            var proc = new Process { StartInfo = psi, EnableRaisingEvents = true };
            proc.OutputDataReceived += (s, e) => { if (e.Data != null) _logs.Enqueue(e.Data); };
            proc.ErrorDataReceived += (s, e) => { if (e.Data != null) _logs.Enqueue(e.Data); };
            proc.Start();
            proc.BeginOutputReadLine();
            proc.BeginErrorReadLine();
            _process = proc;
        }

        public string[] DrainLogs(int maxLines)
        {
            var lines = new List<string>();
            string line;
            while (lines.Count < maxLines && _logs.TryDequeue(out line))
            {
                lines.Add(line);
            }
            return lines.ToArray();
        }

        public void StopTree()
        {
            var proc = _process;
            _process = null;
            if (proc == null) return;
            try
            {
                if (!proc.HasExited)
                {
                    int pid = proc.Id;
                    try
                    {
                        var killInfo = new ProcessStartInfo
                        {
                            FileName = "taskkill.exe",
                            Arguments = "/T /F /PID " + pid.ToString(),
                            UseShellExecute = false,
                            CreateNoWindow = true
                        };
                        using (var killer = Process.Start(killInfo))
                        {
                            if (killer != null) killer.WaitForExit(3000);
                        }
                    }
                    catch
                    {
                        try { proc.Kill(); } catch { }
                    }
                }
            }
            catch { }
            finally
            {
                try { proc.Dispose(); } catch { }
            }
        }

        public void Dispose()
        {
            StopTree();
        }

        public static bool IsPortOpen(string host, int port, int timeoutMs)
        {
            try
            {
                using (var client = new TcpClient())
                {
                    var result = client.BeginConnect(host, port, null, null);
                    bool connected = result.AsyncWaitHandle.WaitOne(timeoutMs);
                    if (!connected) return false;
                    client.EndConnect(result);
                    return true;
                }
            }
            catch
            {
                return false;
            }
        }
    }
}
"@

if (-not ("PapifyLauncher.ProcessRunner" -as [type])) {
    Add-Type -TypeDefinition $csharpSource -Language CSharp
}

[xml]$xaml = @"
<Window xmlns="http://schemas.microsoft.com/winfx/2006/xaml/presentation"
        xmlns:x="http://schemas.microsoft.com/winfx/2006/xaml"
        Title="PAPify Launcher"
        Width="520"
        Height="270"
        ResizeMode="CanMinimize"
        WindowStartupLocation="CenterScreen"
        Background="#0F1224">
  <Window.Resources>
    <Style x:Key="PrimaryBtn" TargetType="Button">
      <Setter Property="Background" Value="#6366F1"/>
      <Setter Property="Foreground" Value="#FFFFFF"/>
      <Setter Property="FontWeight" Value="SemiBold"/>
      <Setter Property="FontSize" Value="12.5"/>
      <Setter Property="Padding" Value="14,8"/>
      <Setter Property="BorderThickness" Value="0"/>
      <Setter Property="Cursor" Value="Hand"/>
      <Setter Property="Template">
        <Setter.Value>
          <ControlTemplate TargetType="Button">
            <Border x:Name="border" Background="{TemplateBinding Background}" CornerRadius="8" Padding="{TemplateBinding Padding}">
              <ContentPresenter HorizontalAlignment="Center" VerticalAlignment="Center"/>
            </Border>
            <ControlTemplate.Triggers>
              <Trigger Property="IsMouseOver" Value="True">
                <Setter TargetName="border" Property="Background" Value="#818CF8"/>
              </Trigger>
              <Trigger Property="IsEnabled" Value="False">
                <Setter TargetName="border" Property="Background" Value="#2D3354"/>
                <Setter Property="Foreground" Value="#6D7599"/>
              </Trigger>
            </ControlTemplate.Triggers>
          </ControlTemplate>
        </Setter.Value>
      </Setter>
    </Style>

    <Style x:Key="SecondaryBtn" TargetType="Button">
      <Setter Property="Background" Value="#252B4A"/>
      <Setter Property="Foreground" Value="#E2E6FF"/>
      <Setter Property="FontWeight" Value="Medium"/>
      <Setter Property="FontSize" Value="12.5"/>
      <Setter Property="Padding" Value="12,8"/>
      <Setter Property="BorderThickness" Value="1"/>
      <Setter Property="BorderBrush" Value="#363E68"/>
      <Setter Property="Cursor" Value="Hand"/>
      <Setter Property="Template">
        <Setter.Value>
          <ControlTemplate TargetType="Button">
            <Border x:Name="border" Background="{TemplateBinding Background}" BorderBrush="{TemplateBinding BorderBrush}" BorderThickness="{TemplateBinding BorderThickness}" CornerRadius="8" Padding="{TemplateBinding Padding}">
              <ContentPresenter HorizontalAlignment="Center" VerticalAlignment="Center"/>
            </Border>
            <ControlTemplate.Triggers>
              <Trigger Property="IsMouseOver" Value="True">
                <Setter TargetName="border" Property="Background" Value="#303860"/>
              </Trigger>
            </ControlTemplate.Triggers>
          </ControlTemplate>
        </Setter.Value>
      </Setter>
    </Style>

    <Style x:Key="DangerBtn" TargetType="Button">
      <Setter Property="Background" Value="#2B1F2E"/>
      <Setter Property="Foreground" Value="#FCA5A5"/>
      <Setter Property="FontWeight" Value="Medium"/>
      <Setter Property="FontSize" Value="12.5"/>
      <Setter Property="Padding" Value="12,8"/>
      <Setter Property="BorderThickness" Value="1"/>
      <Setter Property="BorderBrush" Value="#5E2B39"/>
      <Setter Property="Cursor" Value="Hand"/>
      <Setter Property="Template">
        <Setter.Value>
          <ControlTemplate TargetType="Button">
            <Border x:Name="border" Background="{TemplateBinding Background}" BorderBrush="{TemplateBinding BorderBrush}" BorderThickness="{TemplateBinding BorderThickness}" CornerRadius="8" Padding="{TemplateBinding Padding}">
              <ContentPresenter HorizontalAlignment="Center" VerticalAlignment="Center"/>
            </Border>
            <ControlTemplate.Triggers>
              <Trigger Property="IsMouseOver" Value="True">
                <Setter TargetName="border" Property="Background" Value="#3F2433"/>
              </Trigger>
            </ControlTemplate.Triggers>
          </ControlTemplate>
        </Setter.Value>
      </Setter>
    </Style>
  </Window.Resources>

  <Grid Margin="16">
    <Border Background="#191E38"
            BorderBrush="#2C335A"
            BorderThickness="1"
            CornerRadius="14"
            Padding="18">
      <Grid>
        <Grid.RowDefinitions>
          <RowDefinition Height="Auto"/>
          <RowDefinition Height="Auto"/>
          <RowDefinition Height="Auto"/>
          <RowDefinition Height="Auto"/>
          <RowDefinition Height="*"/>
        </Grid.RowDefinitions>

        <!-- Header -->
        <DockPanel Grid.Row="0" Margin="0,0,0,14">
          <Border DockPanel.Dock="Right"
                  Background="#22294A"
                  BorderBrush="#353E6E"
                  BorderThickness="1"
                  CornerRadius="999"
                  Padding="10,4"
                  VerticalAlignment="Center">
            <TextBlock x:Name="tbGpu"
                       Text="Detecting GPU..."
                       Foreground="#9BA3C7"
                       FontSize="11"
                       FontWeight="Medium"/>
          </Border>
          <StackPanel Orientation="Horizontal" VerticalAlignment="Center">
            <TextBlock Text="PAPify"
                       Foreground="#F4F6FF"
                       FontSize="22"
                       FontWeight="Bold"
                       VerticalAlignment="Center"/>
            <Border Margin="10,2,0,0"
                    Background="#183A4E"
                    BorderBrush="#22D3EE"
                    BorderThickness="1"
                    CornerRadius="999"
                    Padding="8,2"
                    VerticalAlignment="Center">
              <TextBlock Text="V1 &#x2022; Text-to-Pixel-Art"
                         Foreground="#67E8F9"
                         FontSize="10.5"
                         FontWeight="SemiBold"/>
            </Border>
          </StackPanel>
        </DockPanel>

        <!-- Status -->
        <StackPanel Grid.Row="1" Margin="0,0,0,12">
          <StackPanel Orientation="Horizontal">
            <Ellipse x:Name="dotStatus"
                     Width="9"
                     Height="9"
                     Fill="#22D3EE"
                     Margin="0,1,8,0"
                     VerticalAlignment="Center"/>
            <TextBlock x:Name="tbStatus"
                       Text="Preparing PAPify..."
                       Foreground="#F4F6FF"
                       FontSize="14.5"
                       FontWeight="SemiBold"/>
          </StackPanel>
          <TextBlock x:Name="tbDetail"
                     Text="Checking environment and GPU configuration..."
                     Foreground="#9BA3C7"
                     FontSize="12"
                     Margin="17,4,0,0"
                     TextWrapping="Wrap"/>
        </StackPanel>

        <!-- Progress bar -->
        <ProgressBar x:Name="pbProgress"
                     Grid.Row="2"
                     Height="7"
                     Minimum="0"
                     Maximum="100"
                     Value="0"
                     IsIndeterminate="True"
                     Background="#262C4E"
                     Foreground="#22D3EE"
                     BorderThickness="0"
                     Margin="0,0,0,16"/>

        <!-- Action buttons -->
        <Grid Grid.Row="3">
          <Grid.ColumnDefinitions>
            <ColumnDefinition Width="Auto"/>
            <ColumnDefinition Width="8"/>
            <ColumnDefinition Width="Auto"/>
            <ColumnDefinition Width="*"/>
            <ColumnDefinition Width="Auto"/>
          </Grid.ColumnDefinitions>
          <Button x:Name="btnOpen"
                  Grid.Column="0"
                  Content="Open in Browser"
                  Style="{StaticResource PrimaryBtn}"
                  IsEnabled="False"/>
          <Button x:Name="btnLogs"
                  Grid.Column="2"
                  Content="Show Logs"
                  Style="{StaticResource SecondaryBtn}"/>
          <Button x:Name="btnStop"
                  Grid.Column="4"
                  Content="Stop &amp; Quit"
                  Style="{StaticResource DangerBtn}"/>
        </Grid>

        <!-- Collapsible logs -->
        <Border x:Name="panelLogs"
                Grid.Row="4"
                Visibility="Collapsed"
                Margin="0,14,0,0"
                Background="#0B0E1D"
                BorderBrush="#2C335A"
                BorderThickness="1"
                CornerRadius="8"
                Padding="8">
          <TextBox x:Name="txtLogs"
                   IsReadOnly="True"
                   AcceptsReturn="True"
                   TextWrapping="NoWrap"
                   VerticalScrollBarVisibility="Auto"
                   HorizontalScrollBarVisibility="Auto"
                   Background="Transparent"
                   Foreground="#CBD5E1"
                   BorderThickness="0"
                   FontFamily="Consolas"
                   FontSize="11"/>
        </Border>
      </Grid>
    </Border>
  </Grid>
</Window>
"@

function Format-CommandArg([string]$Arg) {
    if ($null -eq $Arg) { return '""' }
    if ($Arg.Length -eq 0) { return '""' }
    if ($Arg -notmatch '[\s"]') { return $Arg }
    return '"' + ($Arg -replace '(\\*)"', '$1$1\"' -replace '(\\+)$', '$1$1') + '"'
}

$reader = New-Object System.Xml.XmlNodeReader $xaml
$window = [Windows.Markup.XamlReader]::Load($reader)

$tbGpu = $window.FindName("tbGpu")
$dotStatus = $window.FindName("dotStatus")
$tbStatus = $window.FindName("tbStatus")
$tbDetail = $window.FindName("tbDetail")
$pbProgress = $window.FindName("pbProgress")
$btnOpen = $window.FindName("btnOpen")
$btnLogs = $window.FindName("btnLogs")
$btnStop = $window.FindName("btnStop")
$panelLogs = $window.FindName("panelLogs")
$txtLogs = $window.FindName("txtLogs")

$script:repoRoot = Split-Path -Parent $PSScriptRoot
$script:venvDir = Join-Path $script:repoRoot ".venv"
$script:venvPy = Join-Path $script:venvDir "Scripts\python.exe"
$script:runner = New-Object PapifyLauncher.ProcessRunner
$script:state = "INIT"
$script:logsExpanded = $false
$script:browserOpened = $false
$script:ownsServer = $false
$script:appStartTime = [datetime]::MinValue

# Parse --host / --port so the launcher polls the right endpoint while forwarding all args.
$script:serverHost = if ($env:PAPIFY_HOST) { $env:PAPIFY_HOST } else { "127.0.0.1" }
$script:serverPort = 7860
if ($env:PAPIFY_PORT -match '^\d+$') {
    $script:serverPort = [int]$env:PAPIFY_PORT
}

$argList = @()
if ($ForwardArgs) {
    for ($i = 0; $i -lt $ForwardArgs.Count; $i++) {
        $a = [string]$ForwardArgs[$i]
        if ($a -eq "--port" -and ($i + 1) -lt $ForwardArgs.Count -and ($ForwardArgs[$i + 1] -match '^\d+$')) {
            $script:serverPort = [int]$ForwardArgs[$i + 1]
        } elseif ($a -match '^--port=(\d+)$') {
            $script:serverPort = [int]$Matches[1]
        } elseif ($a -eq "--host" -and ($i + 1) -lt $ForwardArgs.Count) {
            $script:serverHost = [string]$ForwardArgs[$i + 1]
        } elseif ($a -match '^--host=(.+)$') {
            $script:serverHost = [string]$Matches[1]
        }
        $argList += $a
    }
}

$script:checkHost = if ($script:serverHost -in @("0.0.0.0", "::", "")) { "127.0.0.1" } else { $script:serverHost }
$script:uiUrl = "http://$($script:checkHost):$($script:serverPort)"

$script:forwardedArgString = ""
if ($argList -notcontains "--no-browser") {
    $argList = @("--no-browser") + $argList
}
$script:forwardedArgString = ($argList | ForEach-Object { Format-CommandArg $_ }) -join " "

function Set-BrushColor([object]$Control, [string]$Property, [string]$Hex) {
    $brush = (New-Object System.Windows.Media.BrushConverter).ConvertFromString($Hex)
    $Control.$Property = $brush
}

function Append-Log([string]$Line) {
    if ($null -eq $Line) { return }
    if ($txtLogs.Text.Length -gt 20000) {
        $txtLogs.Text = $txtLogs.Text.Substring($txtLogs.Text.Length - 14000)
    }
    $txtLogs.AppendText($Line + [Environment]::NewLine)
    $txtLogs.ScrollToEnd()
}

function Set-LogsExpanded([bool]$Expanded) {
    $script:logsExpanded = $Expanded
    if ($Expanded) {
        $panelLogs.Visibility = [Windows.Visibility]::Visible
        $window.Height = 470
        $btnLogs.Content = "Hide Logs"
    } else {
        $panelLogs.Visibility = [Windows.Visibility]::Collapsed
        $window.Height = 270
        $btnLogs.Content = "Show Logs"
    }
}

function Enter-Error([string]$Title, [string]$Detail) {
    $script:state = "ERROR"
    $pbProgress.IsIndeterminate = $false
    $pbProgress.Value = 100
    Set-BrushColor $pbProgress "Foreground" "#EF4444"
    Set-BrushColor $dotStatus "Fill" "#EF4444"
    $tbStatus.Text = $Title
    $tbDetail.Text = $Detail
    $btnOpen.IsEnabled = $false
    Set-LogsExpanded $true
}

function Enter-Ready([bool]$AlreadyRunning) {
    $script:state = "READY"
    $pbProgress.IsIndeterminate = $false
    $pbProgress.Value = 100
    Set-BrushColor $pbProgress "Foreground" "#10B981"
    Set-BrushColor $dotStatus "Fill" "#10B981"
    if ($AlreadyRunning) {
        $tbStatus.Text = "PAPify is already running!"
        $tbDetail.Text = "$($script:uiUrl) - Connected to existing server."
        $btnStop.Content = "Close"
    } else {
        $tbStatus.Text = "PAPify Web UI is running!"
        $tbDetail.Text = "$($script:uiUrl) - Keep this window open while generating."
    }
    $btnOpen.IsEnabled = $true
    if (-not $script:browserOpened) {
        $script:browserOpened = $true
        try { Start-Process $script:uiUrl | Out-Null } catch { Append-Log "Could not open browser: $($_.Exception.Message)" }
    }
}

function Detect-GpuLabel() {
    try {
        $nvsmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
        if ($nvsmi) {
            $psi = New-Object System.Diagnostics.ProcessStartInfo
            $psi.FileName = $nvsmi.Source
            $psi.Arguments = "--query-gpu=name,memory.total --format=csv,noheader"
            $psi.UseShellExecute = $false
            $psi.CreateNoWindow = $true
            $psi.RedirectStandardOutput = $true
            $p = [System.Diagnostics.Process]::Start($psi)
            $out = $p.StandardOutput.ReadToEnd()
            $p.WaitForExit(2000) | Out-Null
            if ($p.ExitCode -eq 0 -and $out.Trim()) {
                return ($out.Trim() -split "`r?`n")[0].Trim()
            }
        }
    } catch { }
    return "CPU Mode"
}

function Get-UvExe() {
    $cmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    return $null
}

function Start-LaunchApp() {
    $script:state = "WAIT_READY"
    $script:ownsServer = $true
    $script:appStartTime = [datetime]::UtcNow
    $tbStatus.Text = "Starting PAPify Web UI..."
    $tbDetail.Text = "First launch can take ~20-35s while Gradio initializes..."
    $pbProgress.IsIndeterminate = $true
    Set-BrushColor $pbProgress "Foreground" "#22D3EE"
    Set-BrushColor $dotStatus "Fill" "#22D3EE"
    $argsStr = "-u " + (Format-CommandArg (Join-Path $script:repoRoot "app.py")) + " " + $script:forwardedArgString
    Append-Log "[PAPify] Running: $($script:venvPy) $argsStr"
    $script:runner.Start($script:venvPy, $argsStr, $script:repoRoot)
}

function Start-InstallDeps() {
    $script:state = "INSTALL_DEPS"
    $tbStatus.Text = "Installing PAPify dependencies..."
    $tbDetail.Text = "One-time setup (may take a couple of minutes on first run)."
    $uvExe = Get-UvExe
    if ($uvExe) {
        $argsStr = "pip install --python " + (Format-CommandArg $script:venvPy) + " -e ."
        Append-Log "[PAPify] Running: uv $argsStr"
        $script:runner.Start($uvExe, $argsStr, $script:repoRoot)
    } else {
        $argsStr = "-m pip install -e ."
        Append-Log "[PAPify] Running: $($script:venvPy) $argsStr"
        $script:runner.Start($script:venvPy, $argsStr, $script:repoRoot)
    }
}

function Start-CheckDeps() {
    $script:state = "CHECK_DEPS"
    $tbStatus.Text = "Checking installed packages..."
    $tbDetail.Text = "Verifying papify and Gradio in .venv..."
    $script:runner.Start($script:venvPy, '-c "import papify, gradio"', $script:repoRoot)
}

function Start-CreateVenv() {
    $script:state = "CREATE_VENV"
    $tbStatus.Text = "Creating virtual environment..."
    $tbDetail.Text = "Setting up .venv inside the PAPify folder..."
    $uvExe = Get-UvExe
    if ($uvExe) {
        $argsStr = "venv " + (Format-CommandArg $script:venvDir)
        Append-Log "[PAPify] Running: uv $argsStr"
        $script:runner.Start($uvExe, $argsStr, $script:repoRoot)
    } else {
        $pyCmd = Get-Command python -ErrorAction SilentlyContinue
        if (-not $pyCmd) {
            Enter-Error "Python not found" "Install Python 3.10+ or uv, then run PAPify again."
            return
        }
        $argsStr = "-m venv " + (Format-CommandArg $script:venvDir)
        Append-Log "[PAPify] Running: python $argsStr"
        $script:runner.Start($pyCmd.Source, $argsStr, $script:repoRoot)
    }
}

$btnOpen.Add_Click({
    try { Start-Process $script:uiUrl | Out-Null } catch { Append-Log "Failed to open URL: $($_.Exception.Message)" }
})

$btnLogs.Add_Click({
    Set-LogsExpanded (-not $script:logsExpanded)
})

$btnStop.Add_Click({
    $window.Close()
})

$timer = New-Object System.Windows.Threading.DispatcherTimer
$timer.Interval = [TimeSpan]::FromMilliseconds(200)

$timer.Add_Tick({
    $lines = $script:runner.DrainLogs(80)
    foreach ($line in $lines) {
        Append-Log $line
    }

    switch ($script:state) {
        "INIT" {
            $gpu = Detect-GpuLabel
            $tbGpu.Text = $gpu
            Append-Log "[PAPify] Repo: $($script:repoRoot)"
            Append-Log "[PAPify] Compute: $gpu"

            if ([PapifyLauncher.ProcessRunner]::IsPortOpen($script:checkHost, $script:serverPort, 150)) {
                Enter-Ready $true
                return
            }
            if (-not (Test-Path $script:venvPy)) {
                Start-CreateVenv
            } else {
                Start-CheckDeps
            }
        }
        "CREATE_VENV" {
            if (-not $script:runner.IsRunning) {
                if ($script:runner.ExitCode -eq 0 -and (Test-Path $script:venvPy)) {
                    Start-InstallDeps
                } else {
                    Enter-Error "Failed to create .venv" "See logs below for details (exit code $($script:runner.ExitCode))."
                }
            }
        }
        "CHECK_DEPS" {
            if (-not $script:runner.IsRunning) {
                if ($script:runner.ExitCode -eq 0) {
                    Start-LaunchApp
                } else {
                    Start-InstallDeps
                }
            }
        }
        "INSTALL_DEPS" {
            if (-not $script:runner.IsRunning) {
                if ($script:runner.ExitCode -eq 0) {
                    Start-LaunchApp
                } else {
                    Enter-Error "Dependency install failed" "See logs below for details (exit code $($script:runner.ExitCode))."
                }
            }
        }
        "WAIT_READY" {
            if ([PapifyLauncher.ProcessRunner]::IsPortOpen($script:checkHost, $script:serverPort, 150)) {
                Enter-Ready $false
                return
            }
            if (-not $script:runner.IsRunning) {
                Enter-Error "PAPify exited unexpectedly" "Web UI stopped before opening $($script:uiUrl) (exit code $($script:runner.ExitCode))."
                return
            }
            $elapsed = [int]([datetime]::UtcNow - $script:appStartTime).TotalSeconds
            if ($elapsed -ge 4) {
                $tbDetail.Text = "Initializing Gradio ($($elapsed)s elapsed) - first launch can take ~20-35s..."
            }
        }
        "READY" {
            if ($script:ownsServer -and (-not $script:runner.IsRunning)) {
                Enter-Error "PAPify server stopped" "Process exited with code $($script:runner.ExitCode). See logs below."
            }
        }
    }
})

$window.Add_Closing({
    $timer.Stop()
    if ($script:ownsServer) {
        $script:runner.StopTree()
    }
})

$window.Add_Loaded({
    $timer.Start()
})

$null = $window.ShowDialog()
