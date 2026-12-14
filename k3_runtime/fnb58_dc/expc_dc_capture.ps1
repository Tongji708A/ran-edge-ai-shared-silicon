# Synchronized FNB58 USB-HID + K3 Exp. C joint-window capture (PowerShell 7).
param(
    [ValidateSet("smoke","full")][string]$Mode = "full",
    [int]$Seconds = 210
)
$ErrorActionPreference = 'Stop'
$dev = @(Get-CimInstance Win32_PnPEntity -Filter "PNPClass='HIDClass'" | Where-Object { $_.DeviceID -like 'HID\VID_2E3C&PID_5558&MI_03\*' -and $_.Status -eq 'OK' })
if ($dev.Count -ne 1) { throw "Need one connected FNB58 HID interface (found $($dev.Count))" }
$path = '\\?\' + $dev[0].DeviceID.Replace('\','#') + '#{4d1e55b2-f16f-11cf-88cb-001111000030}'

$dest = '<REPO_ROOT>\notes\k3_validation_20261215'
$run = "k3expc_dc_" + $Mode + "_" + (Get-Date -Format yyyyMMdd_HHmmss)
$runDir = Join-Path $dest $run
[void][IO.Directory]::CreateDirectory($runDir)
$out = Join-Path $runDir ($run + '.csv')
$events = Join-Path $runDir ($run + '.txt')
$runnerPy = Join-Path $dest 'expc_dc_runner.py'

$k3Timeout = $Seconds - 10
$psi = [Diagnostics.ProcessStartInfo]::new(
    "ssh.exe",
    "-T -o BatchMode=yes -o StrictHostKeyChecking=yes -o BindAddress=<HOST_USB_NCM_IP> -o ConnectTimeout=5 -o ServerAliveInterval=4 -o ServerAliveCountMax=2 root@<K3_USB_NCM_IP> timeout -k 3 $k3Timeout python3 -Bu - $run $Mode"
)
$psi.UseShellExecute = $false
$psi.CreateNoWindow = $true
$psi.RedirectStandardOutput = $true
$psi.RedirectStandardError = $true
$psi.RedirectStandardInput = $true

$proc = $null
$done = $false
$clock = [Diagnostics.Stopwatch]::new()

function Send-MeterPoll([byte]$op) {
    $cmd = [byte[]]::new(65)
    $cmd[1] = 0xaa
    $cmd[2] = $op
    $cmd[64] = if ($op -eq 0x83) { 0x9e } elseif ($op -eq 0x82) { 0x96 } else { throw 'Invalid request' }
    $cancel = [Threading.CancellationTokenSource]::new(800)
    try { $stream.WriteAsync($cmd, 0, 65, $cancel.Token).GetAwaiter().GetResult() | Out-Null } finally { $cancel.Dispose() }
}

$stream = [IO.FileStream]::new($path, [IO.FileMode]::Open, [IO.FileAccess]::ReadWrite, [IO.FileShare]::ReadWrite, 1, [IO.FileOptions]::Asynchronous)
try {
    $writer = [IO.StreamWriter]::new([IO.FileStream]::new($out, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write))
    $ew = [IO.StreamWriter]::new([IO.FileStream]::new($events, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::Read))
    $ew.AutoFlush = $true
    $writer.WriteLine('received_utc,elapsed_ms,hid_hex')
    $buf = [byte[]]::new(65)
    $n = 0
    $started = $false
    $clock.Start()
    Send-MeterPoll 0x83
    $next = 500
    while ($clock.ElapsedMilliseconds -lt $Seconds * 1000) {
        $ms = $clock.ElapsedMilliseconds
        if ($ms -gt 4000 -and !$proc) { throw "No initial meter data (frames=$n)" }
        if (!$proc -and $n -ge 8) {
            $proc = [Diagnostics.Process]::Start($psi)
            $proc.StandardInput.Write(([IO.File]::ReadAllText($runnerPy)).Replace("`r`n", "`n"))
            $proc.StandardInput.Close()
            $line = $proc.StandardOutput.ReadLineAsync()
        }
        while ($proc -and $line.IsCompleted) {
            $msg = $line.GetAwaiter().GetResult()
            if ($null -eq $msg) { $done = $true; break }
            $ew.WriteLine("$ms $msg")
            Write-Output "$ms $msg"
            $line = $proc.StandardOutput.ReadLineAsync()
        }
        if ($done) { break }
        if (!$started -and $ms -gt 500 -and !$n) {
            Send-MeterPoll 0x82
            Start-Sleep -Milliseconds 100
            Send-MeterPoll 0x82
            $started = $true
        } elseif ($ms -ge $next) {
            Send-MeterPoll 0x83
            $next = $ms + 500
        }
        $cancel = [Threading.CancellationTokenSource]::new(250)
        try { $len = $stream.ReadAsync($buf, 0, 65, $cancel.Token).GetAwaiter().GetResult() }
        catch [OperationCanceledException] { continue }
        finally { $cancel.Dispose() }
        if ($len -ne 65 -or $buf[1] -ne 170 -or $buf[2] -ne 4) { continue }
        $writer.WriteLine([DateTime]::UtcNow.ToString('o') + ',' + $clock.ElapsedMilliseconds + ',' + [Convert]::ToHexString($buf))
        $n++
        if ($n -eq 1) { Write-Output "FIRST_HID_FRAME=$([Convert]::ToHexString($buf))" }
    }
    if (!$done -or !$proc.WaitForExit(3000) -or $proc.ExitCode -ne 0) {
        $errTxt = if ($proc) { $proc.StandardError.ReadToEnd() } else { "" }
        throw "K3 job incomplete (exit=$($proc.ExitCode)): $errTxt"
    }
    if (!$n) { throw 'No FNB58 data frames' }
    Write-Output "CAPTURE_OK run=$run frames=$n dir=$runDir"
} finally {
    if ($ew) { $ew.Dispose() }
    if ($proc) { if (!$proc.HasExited) { $proc.Kill($true) }; $proc.Dispose() }
    $stream.Dispose()
    if ($writer) { $writer.Dispose() }
}
