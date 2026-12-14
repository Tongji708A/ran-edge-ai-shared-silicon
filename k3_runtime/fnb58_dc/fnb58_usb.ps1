# FNB58 input-rail connectivity log, PowerShell 7. No protocol negotiation.
# HID framing reference https://github.com/yeckel/OpenFNB58
param([ValidateRange(2,120)][int]$Seconds=6)
$ErrorActionPreference='Stop'
$dev=@(Get-CimInstance Win32_PnPEntity -Filter "PNPClass='HIDClass'" | Where-Object { $_.DeviceID -like 'HID\VID_2E3C&PID_5558&MI_03\*' -and $_.Status -eq 'OK' })
if($dev.Count -ne 1){throw "Need one connected FNB58 HID interface"}
$path='\\?\'+$dev[0].DeviceID.Replace('\','#')+'#{4d1e55b2-f16f-11cf-88cb-001111000030}'
$dir=Join-Path $PSScriptRoot '../notes/logs'
[void][IO.Directory]::CreateDirectory($dir)
$out=Join-Path $dir ('FNB58_'+$env:COMPUTERNAME+'_'+(Get-Date -Format yyyyMMdd_HHmmss_fff)+'.csv')
$clock=[Diagnostics.Stopwatch]::new()
function Send-MeterPoll([byte]$op){
    $cmd=[byte[]]::new(65)
    $cmd[1]=0xaa
    $cmd[2]=$op
    $cmd[64]=if($op -eq 0x83){0x9e}elseif($op -eq 0x82){0x96}else{throw 'Invalid request'}
    $cancel=[Threading.CancellationTokenSource]::new(800)
    try{$stream.WriteAsync($cmd,0,65,$cancel.Token).GetAwaiter().GetResult() | Out-Null}finally{$cancel.Dispose()}
}
$stream=[IO.FileStream]::new($path,[IO.FileMode]::Open,[IO.FileAccess]::ReadWrite,[IO.FileShare]::ReadWrite,1,[IO.FileOptions]::Asynchronous)
try {
    $writer=[IO.StreamWriter]::new([IO.FileStream]::new($out,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write))
    $writer.WriteLine('received_utc,elapsed_ms,hid_hex')
    $buf=[byte[]]::new(65)
    $n=0
    $started=$false
    $clock.Start()
    Send-MeterPoll 0x83
    $next=500
    while($clock.ElapsedMilliseconds -lt $Seconds*1000){
        $ms=$clock.ElapsedMilliseconds
        if(!$started -and $ms -gt 500 -and !$n){
            Send-MeterPoll 0x82
            Start-Sleep -Milliseconds 100
            Send-MeterPoll 0x82
            $started=$true
        }elseif($ms -ge $next){
            Send-MeterPoll 0x83
            $next=$ms+500
        }
        $cancel=[Threading.CancellationTokenSource]::new(250)
        try{$len=$stream.ReadAsync($buf,0,65,$cancel.Token).GetAwaiter().GetResult()}
        catch [OperationCanceledException]{continue}
        finally{$cancel.Dispose()}
        if($len -ne 65 -or $buf[1] -ne 170 -or $buf[2] -ne 4){continue}
        $writer.WriteLine([DateTime]::UtcNow.ToString('o')+','+$clock.ElapsedMilliseconds+','+[Convert]::ToHexString($buf))
        $n++
        if($n -eq 1){[Convert]::ToHexString($buf)}
    }
    if(!$n){throw 'No FNB58 data frames'}
    "frames=$n path=$out"
}finally{
    $stream.Dispose()
    if($writer){$writer.Dispose()}
}