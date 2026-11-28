#Requires -Version 5.1
<#
.SYNOPSIS
    Windows Forms front end for a local Ollama server.
#>
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
[System.Windows.Forms.Application]::EnableVisualStyles()

$script:History    = New-Object System.Collections.ArrayList
$script:ModelNames = @()
$script:ChatJob    = $null

# ---------- Helpers ----------
function Get-BaseUrl { "http://127.0.0.1:$([int]$numPort.Value)" }

function Write-Log([string]$Text) {
    $line = "[{0:HH:mm:ss}] {1}`r`n" -f (Get-Date), $Text
    $txtLog.AppendText($line)
    $stLabel.Text = $Text
}

function Test-Server {
    try { Invoke-RestMethod -Uri "$(Get-BaseUrl)/api/version" -TimeoutSec 2 | Out-Null; $true }
    catch { $false }
}

function Update-Status {
    if (Test-Server) {
        $lblServer.Text = 'Server: running'
        $lblServer.ForeColor = [System.Drawing.Color]::DarkGreen
    }
    else {
        $lblServer.Text = 'Server: stopped'
        $lblServer.ForeColor = [System.Drawing.Color]::Firebrick
    }
}

function Update-Models {
    $lstModels.Items.Clear()
    $script:ModelNames = @()
    try {
        $tags = Invoke-RestMethod -Uri "$(Get-BaseUrl)/api/tags" -TimeoutSec 5
        foreach ($m in $tags.models) {
            $script:ModelNames += $m.name
            [void]$lstModels.Items.Add(("{0}  ({1:N1} GB)" -f $m.name, ($m.size / 1GB)))
        }
        if ($lstModels.Items.Count -gt 0) { $lstModels.SelectedIndex = 0 }
        Write-Log "Found $($lstModels.Items.Count) model(s)."
    }
    catch { Write-Log 'Could not read the model list. Start the server first.' }
}

function Format-ChatStats($r) {
    # Ollama reports durations in nanoseconds.
    $outTok  = [int]$r.eval_count
    $outSec  = [double]$r.eval_duration / 1e9
    $inTok   = [int]$r.prompt_eval_count
    $inSec   = [double]$r.prompt_eval_duration / 1e9
    $loadSec = [double]$r.load_duration / 1e9
    $totSec  = [double]$r.total_duration / 1e9
    $outRate = if ($outSec -gt 0) { $outTok / $outSec } else { 0 }
    $inRate  = if ($inSec -gt 0) { $inTok / $inSec } else { 0 }

    $item = New-Object System.Windows.Forms.ListViewItem((Get-Date).ToString('HH:mm:ss'))
    foreach ($v in @('GUI', $r.model, $inTok, ('{0:N0}' -f $inRate), $outTok, ('{0:N1}' -f $outRate),
                     ('{0:N2}' -f $loadSec), ('{0:N2}' -f $totSec))) {
        [void]$item.SubItems.Add([string]$v)
    }
    $lvPerf.Items.Insert(0, $item)

    '{0:N1} tok/s | {1} tokens out | prompt {2} tok @ {3:N0} tok/s | load {4:N2} s | total {5:N2} s' -f `
        $outRate, $outTok, $inTok, $inRate, $loadSec, $totSec
}

function Get-SelectedModel {
    if ($lstModels.SelectedIndex -ge 0) { $script:ModelNames[$lstModels.SelectedIndex] }
}

function Read-ModelName {
    $dlg = New-Object System.Windows.Forms.Form
    $dlg.Text = 'Pull a model'; $dlg.Size = '360,150'; $dlg.StartPosition = 'CenterParent'
    $dlg.FormBorderStyle = 'FixedDialog'; $dlg.MaximizeBox = $false; $dlg.MinimizeBox = $false
    $lbl = New-Object System.Windows.Forms.Label
    $lbl.Text = 'Model name (for example llama3.2):'; $lbl.Location = '12,12'; $lbl.AutoSize = $true
    $txt = New-Object System.Windows.Forms.TextBox
    $txt.Location = '12,36'; $txt.Width = 320
    $ok = New-Object System.Windows.Forms.Button
    $ok.Text = 'Pull'; $ok.Location = '176,72'; $ok.DialogResult = 'OK'
    $cancel = New-Object System.Windows.Forms.Button
    $cancel.Text = 'Cancel'; $cancel.Location = '257,72'; $cancel.DialogResult = 'Cancel'
    $dlg.AcceptButton = $ok; $dlg.CancelButton = $cancel
    $dlg.Controls.AddRange(@($lbl, $txt, $ok, $cancel))
    if ($dlg.ShowDialog($form) -eq 'OK') { return $txt.Text.Trim() }
}

function Start-OllamaServer {
    $btnStart.Enabled = $false
    try {
        # GPU
        if ($chkGpu.Checked) { $env:OLLAMA_VULKAN = '1'; $env:OLLAMA_IGPU_ENABLE = '1' }
        else { Remove-Item Env:\OLLAMA_VULKAN, Env:\OLLAMA_IGPU_ENABLE -ErrorAction SilentlyContinue }

        # Tuning
        $ctx = if ($cmbCtx.SelectedItem -ne 'Default') { [string]$cmbCtx.SelectedItem }
        $par = if ($numPar.Value -gt 0) { [string][int]$numPar.Value }
        $max = if ($numMax.Value -gt 0) { [string][int]$numMax.Value }
        $kv  = if ($chkFlash.Checked -and $cmbKv.SelectedItem -ne 'f16') { [string]$cmbKv.SelectedItem }
        if (-not $chkFlash.Checked -and $cmbKv.SelectedItem -ne 'f16') {
            Write-Log 'KV cache type is ignored because flash attention is off.'
        }
        $settings = [ordered]@{
            OLLAMA_KEEP_ALIVE         = $script:KeepAliveMap[[string]$cmbKeep.SelectedItem]
            OLLAMA_CONTEXT_LENGTH     = $ctx
            OLLAMA_NUM_PARALLEL       = $par
            OLLAMA_MAX_LOADED_MODELS  = $max
            OLLAMA_FLASH_ATTENTION    = if ($chkFlash.Checked) { '1' }
            OLLAMA_KV_CACHE_TYPE      = $kv
            OLLAMA_DEBUG              = if ($chkDebug.Checked) { '1' }
        }
        foreach ($k in $settings.Keys) {
            if ($settings[$k]) {
                Set-Item -Path "Env:\$k" -Value $settings[$k]
                Write-Log "$k=$($settings[$k])"
            }
            else { Remove-Item -Path "Env:\$k" -ErrorAction SilentlyContinue }
        }

        # Network
        $port = [int]$numPort.Value
        if ($chkNet.Checked) {
            $env:OLLAMA_HOST = "0.0.0.0:$port"; $env:OLLAMA_ORIGINS = '*'
            $admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
                ).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
            $rule = "Ollama $port (OllamaRunner)"
            if (-not (Get-NetFirewallRule -DisplayName $rule -ErrorAction SilentlyContinue)) {
                if ($admin) {
                    New-NetFirewallRule -DisplayName $rule -Direction Inbound -Protocol TCP `
                        -LocalPort $port -Action Allow -Profile Private | Out-Null
                    Write-Log "Firewall rule added for TCP $port (Private profile)."
                }
                else { Write-Log 'No firewall rule exists. Run this tool as administrator once to add it.' }
            }
            $ip = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
                Where-Object { $_.IPAddress -notmatch '^(127|169\.254)\.' } |
                Select-Object -First 1 -ExpandProperty IPAddress
            if ($ip) { Write-Log "Other devices connect to http://${ip}:$port" }
            Write-Log 'WARNING: Ollama has no authentication. Anyone on the network can use it.'
        }
        else {
            $env:OLLAMA_HOST = "127.0.0.1:$port"
            Remove-Item Env:\OLLAMA_ORIGINS -ErrorAction SilentlyContinue
        }

        # A running server keeps its old settings, so stop it first.
        Get-Process -Name 'ollama', 'ollama app' -ErrorAction SilentlyContinue | Stop-Process -Force
        Start-Sleep -Seconds 1
        Write-Log 'Starting server...'
        # Send server output to a file so the "Server output" tab can show it live.
        New-Item -ItemType Directory -Force -Path (Split-Path $script:OurLog) | Out-Null
        $script:LogFile = $script:OurLog
        $script:LogPos = 0
        $script:LogRest = ''
        $txtServer.Clear()
        Start-Process -FilePath 'cmd.exe' -ArgumentList '/c', "ollama serve > `"$script:OurLog`" 2>&1" `
            -WindowStyle Hidden | Out-Null

        for ($i = 0; $i -lt 30; $i++) {
            [System.Windows.Forms.Application]::DoEvents()
            if (Test-Server) { break }
            Start-Sleep -Milliseconds 500
        }
        if (Test-Server) { Write-Log 'Server is ready.'; Update-Models }
        else { Write-Log 'The server did not start in 15 seconds.' }
    }
    catch { Write-Log "Error: $($_.Exception.Message)" }
    finally { $btnStart.Enabled = $true; Update-Status }
}

function Send-Chat {
    $model = Get-SelectedModel
    $text = $txtInput.Text.Trim()
    if (-not $model) { [void][System.Windows.Forms.MessageBox]::Show('Select a model first.'); return }
    if (-not $text -or $script:ChatJob) { return }

    $txtChat.AppendText("You: $text`r`n`r`n")
    $txtInput.Clear()
    [void]$script:History.Add(@{ role = 'user'; content = $text })
    $body = @{ model = $model; messages = $script:History.ToArray(); stream = $false } |
        ConvertTo-Json -Depth 5
    $btnSend.Enabled = $false
    $lblBusy.Text = "$model is thinking..."
    $script:ChatJob = Start-Job -ArgumentList (Get-BaseUrl), $body -ScriptBlock {
        param($url, $json)
        Invoke-RestMethod -Uri "$url/api/chat" -Method Post -ContentType 'application/json' `
            -Body ([Text.Encoding]::UTF8.GetBytes($json)) -TimeoutSec 900
    }
    $timer.Start()
}

# ---------- Form ----------
$form = New-Object System.Windows.Forms.Form
$form.Text = 'Ollama Runner'; $form.Size = '920,720'; $form.MinimumSize = '780,560'
$form.StartPosition = 'CenterScreen'
$form.Font = New-Object System.Drawing.Font('Segoe UI', 9)

# Settings group
$grpSet = New-Object System.Windows.Forms.GroupBox
$grpSet.Text = 'Server'; $grpSet.Size = '860,146'; $grpSet.Dock = 'Top'

$chkGpu = New-Object System.Windows.Forms.CheckBox
$chkGpu.Text = 'Intel Arc GPU (Vulkan)'; $chkGpu.Location = '14,22'; $chkGpu.AutoSize = $true; $chkGpu.Checked = $true

$chkNet = New-Object System.Windows.Forms.CheckBox
$chkNet.Text = 'Allow network access'; $chkNet.Location = '14,50'; $chkNet.AutoSize = $true

$lblPort = New-Object System.Windows.Forms.Label
$lblPort.Text = 'Port:'; $lblPort.Location = '210,24'; $lblPort.AutoSize = $true
$numPort = New-Object System.Windows.Forms.NumericUpDown
$numPort.Minimum = 1024; $numPort.Maximum = 65535; $numPort.Value = 11434
$numPort.Location = '248,21'; $numPort.Width = 70

$btnStart = New-Object System.Windows.Forms.Button
$btnStart.Text = 'Apply && Start'; $btnStart.Location = '340,18'; $btnStart.Size = '110,28'
$btnStop = New-Object System.Windows.Forms.Button
$btnStop.Text = 'Stop'; $btnStop.Location = '456,18'; $btnStop.Size = '70,28'

$lblPs = New-Object System.Windows.Forms.Label
$lblPs.Text = "PowerShell: $($PSVersionTable.PSVersion)"; $lblPs.Location = '340,54'; $lblPs.AutoSize = $true
$lblOllama = New-Object System.Windows.Forms.Label
$lblOllama.Location = '500,54'; $lblOllama.AutoSize = $true
$lblServer = New-Object System.Windows.Forms.Label
$lblServer.Location = '640,24'; $lblServer.AutoSize = $true
$lblServer.Font = New-Object System.Drawing.Font('Segoe UI', 10, [System.Drawing.FontStyle]::Bold)

# Tuning options (each maps to an OLLAMA_* environment variable)
$script:KeepAliveMap = [ordered]@{
    'Default (5 min)' = $null; 'Immediately' = '0'; '1 minute' = '1m'; '5 minutes' = '5m'
    '15 minutes' = '15m'; '30 minutes' = '30m'; '1 hour' = '1h'; '4 hours' = '4h'; 'Never' = '-1'
}
$tips = New-Object System.Windows.Forms.ToolTip

function New-Combo([string[]]$Items, [string]$Selected, [string]$Location, [int]$Width) {
    $c = New-Object System.Windows.Forms.ComboBox
    $c.DropDownStyle = 'DropDownList'; $c.Location = $Location; $c.Width = $Width
    $c.Items.AddRange($Items); $c.SelectedItem = $Selected
    $c
}
function New-Label([string]$Text, [string]$Location) {
    $l = New-Object System.Windows.Forms.Label
    $l.Text = $Text; $l.Location = $Location; $l.AutoSize = $true
    $l
}
function New-Num([int]$Max, [string]$Location) {
    $n = New-Object System.Windows.Forms.NumericUpDown
    $n.Minimum = 0; $n.Maximum = $Max; $n.Value = 0; $n.Location = $Location; $n.Width = 50
    $n
}

$sep = New-Object System.Windows.Forms.Label
$sep.BorderStyle = 'Fixed3D'; $sep.Location = '14,76'; $sep.Size = '830,2'; $sep.Anchor = 'Top,Left,Right'

$lblKeep = New-Label 'Unload after:' '14,88'
$cmbKeep = New-Combo ([string[]]$script:KeepAliveMap.Keys) 'Default (5 min)' '98,85' 120
$tips.SetToolTip($cmbKeep, 'OLLAMA_KEEP_ALIVE: how long an idle model stays in memory.')

$lblCtx = New-Label 'Context:' '232,88'
$cmbCtx = New-Combo @('Default', '2048', '4096', '8192', '16384', '32768', '65536', '131072') 'Default' '290,85' 80
$tips.SetToolTip($cmbCtx, 'OLLAMA_CONTEXT_LENGTH: tokens of context. More context uses more memory.')

$lblPar = New-Label 'Parallel:' '384,88'
$numPar = New-Num 16 '442,85'
$tips.SetToolTip($numPar, 'OLLAMA_NUM_PARALLEL: requests each model serves at once. 0 = automatic.')

$lblMax = New-Label 'Max loaded:' '506,88'
$numMax = New-Num 8 '582,85'
$tips.SetToolTip($numMax, 'OLLAMA_MAX_LOADED_MODELS: models held in memory at once. 0 = automatic.')

$chkFlash = New-Object System.Windows.Forms.CheckBox
$chkFlash.Text = 'Flash attention'; $chkFlash.Location = '14,116'; $chkFlash.AutoSize = $true
$tips.SetToolTip($chkFlash, 'OLLAMA_FLASH_ATTENTION: less memory for long context. Needed for a quantized KV cache.')

$lblKv = New-Label 'KV cache:' '140,119'
$cmbKv = New-Combo @('f16', 'q8_0', 'q4_0') 'f16' '204,116' 70
$tips.SetToolTip($cmbKv, 'OLLAMA_KV_CACHE_TYPE: q8_0 halves cache memory with little quality loss. Needs flash attention.')

$chkDebug = New-Object System.Windows.Forms.CheckBox
$chkDebug.Text = 'Debug logging'; $chkDebug.Location = '290,116'; $chkDebug.AutoSize = $true
$tips.SetToolTip($chkDebug, 'OLLAMA_DEBUG: verbose server logs in %LOCALAPPDATA%\Ollama.')

$lblNote = New-Label 'Changes apply when you click Apply && Start.' '506,119'
$lblNote.ForeColor = [System.Drawing.Color]::Gray

$grpSet.Controls.AddRange(@($chkGpu, $chkNet, $lblPort, $numPort, $btnStart, $btnStop, $lblPs, $lblOllama, $lblServer,
    $sep, $lblKeep, $cmbKeep, $lblCtx, $cmbCtx, $lblPar, $numPar, $lblMax, $numMax,
    $chkFlash, $lblKv, $cmbKv, $chkDebug, $lblNote))

# Models group
$grpMod = New-Object System.Windows.Forms.GroupBox
$grpMod.Text = 'Models'; $grpMod.Size = '260,420'; $grpMod.Dock = 'Left'
$lstModels = New-Object System.Windows.Forms.ListBox
$lstModels.Location = '10,22'; $lstModels.Size = '240,300'; $lstModels.Anchor = 'Top,Bottom,Left,Right'
$btnRefresh = New-Object System.Windows.Forms.Button
$btnRefresh.Text = 'Refresh'; $btnRefresh.Location = '10,326'; $btnRefresh.Size = '75,28'; $btnRefresh.Anchor = 'Bottom,Left'
$btnPull = New-Object System.Windows.Forms.Button
$btnPull.Text = 'Pull...'; $btnPull.Location = '90,326'; $btnPull.Size = '75,28'; $btnPull.Anchor = 'Bottom,Left'
$btnTerm = New-Object System.Windows.Forms.Button
$btnTerm.Text = 'Terminal'; $btnTerm.Location = '170,326'; $btnTerm.Size = '80,28'; $btnTerm.Anchor = 'Bottom,Left'
$btnUnload = New-Object System.Windows.Forms.Button
$btnUnload.Text = 'Unload'; $btnUnload.Location = '10,360'; $btnUnload.Size = '115,28'; $btnUnload.Anchor = 'Bottom,Left'
$btnUnloadAll = New-Object System.Windows.Forms.Button
$btnUnloadAll.Text = 'Unload all'; $btnUnloadAll.Location = '135,360'; $btnUnloadAll.Size = '115,28'; $btnUnloadAll.Anchor = 'Bottom,Left'
$grpMod.Controls.AddRange(@($lstModels, $btnRefresh, $btnPull, $btnTerm, $btnUnload, $btnUnloadAll))

# Chat group
$grpChat = New-Object System.Windows.Forms.GroupBox
$grpChat.Text = 'Chat'; $grpChat.Size = '592,420'; $grpChat.Dock = 'Fill'
$txtChat = New-Object System.Windows.Forms.TextBox
$txtChat.Multiline = $true; $txtChat.ReadOnly = $true; $txtChat.ScrollBars = 'Vertical'
$txtChat.Location = '10,22'; $txtChat.Size = '572,300'; $txtChat.Anchor = 'Top,Bottom,Left,Right'
$txtChat.BackColor = [System.Drawing.Color]::White
$txtInput = New-Object System.Windows.Forms.TextBox
$txtInput.Multiline = $true; $txtInput.ScrollBars = 'Vertical'
$txtInput.Location = '10,330'; $txtInput.Size = '492,56'; $txtInput.Anchor = 'Bottom,Left,Right'
$btnSend = New-Object System.Windows.Forms.Button
$btnSend.Text = 'Send'; $btnSend.Location = '510,330'; $btnSend.Size = '72,26'; $btnSend.Anchor = 'Bottom,Right'
$btnClear = New-Object System.Windows.Forms.Button
$btnClear.Text = 'New chat'; $btnClear.Location = '510,360'; $btnClear.Size = '72,26'; $btnClear.Anchor = 'Bottom,Right'
$lblBusy = New-Object System.Windows.Forms.Label
$lblBusy.Location = '10,392'; $lblBusy.AutoSize = $true; $lblBusy.Anchor = 'Bottom,Left'
$grpChat.Controls.AddRange(@($txtChat, $txtInput, $btnSend, $btnClear, $lblBusy))

# Activity tabs
$tabs = New-Object System.Windows.Forms.TabControl
$tabs.Dock = 'Fill'

# Runner page: settings on top, models on the left, chat fills the rest.
$tabMain = New-Object System.Windows.Forms.TabPage; $tabMain.Text = 'Runner'; $tabMain.Padding = '8,8,8,8'
$pnlBody = New-Object System.Windows.Forms.Panel; $pnlBody.Dock = 'Fill'; $pnlBody.Padding = '0,8,0,0'
$pnlGap  = New-Object System.Windows.Forms.Panel; $pnlGap.Dock = 'Left'; $pnlGap.Width = 8
# Docking order: the Fill control is added first, the edge controls after it.
$pnlBody.Controls.Add($grpChat)
$pnlBody.Controls.Add($pnlGap)
$pnlBody.Controls.Add($grpMod)
$tabMain.Controls.Add($pnlBody)
$tabMain.Controls.Add($grpSet)

# Status bar shows the last log message on every tab.
$status = New-Object System.Windows.Forms.StatusStrip
$stLabel = New-Object System.Windows.Forms.ToolStripStatusLabel
$stLabel.Spring = $true; $stLabel.TextAlign = 'MiddleLeft'
[void]$status.Items.Add($stLabel)

function New-LogBox {
    $t = New-Object System.Windows.Forms.TextBox
    $t.Multiline = $true; $t.ReadOnly = $true; $t.ScrollBars = 'Both'; $t.WordWrap = $false
    $t.Dock = 'Fill'; $t.BackColor = [System.Drawing.Color]::White
    $t.Font = New-Object System.Drawing.Font('Consolas', 9)
    $t
}

$tabLog = New-Object System.Windows.Forms.TabPage; $tabLog.Text = 'App log'
$txtLog = New-LogBox
$tabLog.Controls.Add($txtLog)

$tabSrv = New-Object System.Windows.Forms.TabPage; $tabSrv.Text = 'Server output (live)'
$txtServer = New-LogBox
$pnlSrvBar = New-Object System.Windows.Forms.Panel; $pnlSrvBar.Dock = 'Top'; $pnlSrvBar.Height = 28
$chkHidePoll = New-Object System.Windows.Forms.CheckBox
$chkHidePoll.Text = 'Hide GUI polling (GET /api/ps, /api/tags, /api/version from this PC)'
$chkHidePoll.Location = '4,5'; $chkHidePoll.AutoSize = $true; $chkHidePoll.Checked = $true
$pnlSrvBar.Controls.Add($chkHidePoll)
$tabSrv.Controls.Add($txtServer)
$tabSrv.Controls.Add($pnlSrvBar)

$tabReq = New-Object System.Windows.Forms.TabPage; $tabReq.Text = 'Requests'
$lvReq = New-Object System.Windows.Forms.ListView
$lvReq.View = 'Details'; $lvReq.FullRowSelect = $true; $lvReq.Dock = 'Fill'
foreach ($col in @(@('Time', 70), @('Client', 120), @('Method', 60), @('Path', 220), @('Status', 55),
                   @('Duration', 90), @('Output tok/s', 90))) {
    [void]$lvReq.Columns.Add($col[0], $col[1])
}
$tabReq.Controls.Add($lvReq)

$tabRun = New-Object System.Windows.Forms.TabPage; $tabRun.Text = 'Loaded models (live)'
$lvRun = New-Object System.Windows.Forms.ListView
$lvRun.View = 'Details'; $lvRun.FullRowSelect = $true; $lvRun.Dock = 'Fill'
foreach ($col in @(@('Model', 220), @('Size', 80), @('VRAM', 80), @('On GPU', 70), @('Context', 80), @('Unloads at', 100))) {
    [void]$lvRun.Columns.Add($col[0], $col[1])
}
$tabRun.Controls.Add($lvRun)

$tabPerf = New-Object System.Windows.Forms.TabPage; $tabPerf.Text = 'Performance'
$lvPerf = New-Object System.Windows.Forms.ListView
$lvPerf.View = 'Details'; $lvPerf.FullRowSelect = $true; $lvPerf.Dock = 'Fill'
foreach ($col in @(@('Time', 70), @('Source', 110), @('Model', 180), @('Prompt tok', 80), @('Prompt tok/s', 90),
                   @('Output tok', 80), @('Output tok/s', 90), @('Load (s)', 70), @('Total (s)', 70))) {
    [void]$lvPerf.Columns.Add($col[0], $col[1])
}
$tabPerf.Controls.Add($lvPerf)

$tabs.TabPages.AddRange(@($tabMain, $tabLog, $tabSrv, $tabReq, $tabRun, $tabPerf))

$form.Controls.Add($tabs)
$form.Controls.Add($status)

# ---------- Live activity ----------
$script:OurLog     = Join-Path $env:LOCALAPPDATA 'OllamaRunner\server.log'
$script:TrayLog    = Join-Path $env:LOCALAPPDATA 'Ollama\server.log'
$script:LogFile    = if (Test-Path $script:TrayLog) { $script:TrayLog } else { $null }
$script:LogPos     = 0
$script:LastRunKey = ''

$script:LogRest     = ''     # Partial last line from the previous read
$script:Pending     = $null  # Timing lines seen before the matching [GIN] line
$script:RemoteCount = 0
$script:LoadedModel = '?'
$script:GenPaths    = '^/(api/(chat|generate)|v1/(chat/)?completions|v1/responses)'

function ConvertTo-Seconds([string]$Duration) {
    $total = 0.0
    foreach ($m in [regex]::Matches($Duration, '([\d.]+)(h|ms|µs|us|ns|m|s)')) {
        $v = [double]$m.Groups[1].Value
        switch ($m.Groups[2].Value) {
            'h' { $total += $v * 3600 } 'm' { $total += $v * 60 } 's' { $total += $v }
            'ms' { $total += $v / 1000 } default { $total += $v / 1e6 }
        }
    }
    $total
}

function Add-RequestRow($Req, $Timing, [bool]$Notify) {
    $isLocal = $Req.Client -in '127.0.0.1', '::1'
    $rate = if ($Timing -and $Timing.OutRate) { '{0:N1}' -f $Timing.OutRate } else { '' }

    $item = New-Object System.Windows.Forms.ListViewItem($Req.Time)
    foreach ($v in @($Req.Client, $Req.Method, $Req.Path, $Req.Status, $Req.Duration, $rate)) {
        [void]$item.SubItems.Add([string]$v)
    }
    if (-not $isLocal) { $item.ForeColor = [System.Drawing.Color]::RoyalBlue }
    if ($Req.Status -ge 400) { $item.ForeColor = [System.Drawing.Color]::Firebrick }
    $lvReq.Items.Insert(0, $item)
    while ($lvReq.Items.Count -gt 500) { $lvReq.Items.RemoveAt(500) }

    if ($isLocal) { return }
    $script:RemoteCount++
    $tabReq.Text = "Requests ($script:RemoteCount remote)"

    if ($Timing) {
        $p = New-Object System.Windows.Forms.ListViewItem($Req.Time)
        foreach ($v in @($Req.Client, $script:LoadedModel, $Timing.InTok, ('{0:N0}' -f $Timing.InRate),
                         $Timing.OutTok, ('{0:N1}' -f $Timing.OutRate), '', ('{0:N2}' -f (ConvertTo-Seconds $Req.Duration)))) {
            [void]$p.SubItems.Add([string]$v)
        }
        $p.ForeColor = [System.Drawing.Color]::RoyalBlue
        $lvPerf.Items.Insert(0, $p)
    }
    if ($Notify) {
        $msg = "Remote request from $($Req.Client): $($Req.Method) $($Req.Path) -> $($Req.Status) in $($Req.Duration)"
        if ($rate) { $msg += " ($rate tok/s)" }
        Write-Log $msg
    }
}

function Update-ServerOutput {
    if (-not $script:LogFile -or -not (Test-Path $script:LogFile)) { return }
    $backfill = $false
    try {
        $fs = [System.IO.File]::Open($script:LogFile, 'Open', 'Read', 'ReadWrite')
        try {
            if ($fs.Length -lt $script:LogPos) { $script:LogPos = 0; $script:LogRest = ''; $txtServer.Clear() }
            if ($fs.Length -eq $script:LogPos) { return }
            if ($script:LogPos -eq 0) {
                # First read: load recent history, but do not announce old requests.
                $backfill = $true
                if ($fs.Length -gt 256KB) { $script:LogPos = $fs.Length - 256KB }
            }
            [void]$fs.Seek($script:LogPos, 'Begin')
            $sr = New-Object System.IO.StreamReader($fs, [Text.Encoding]::UTF8)
            $new = $sr.ReadToEnd()
            $script:LogPos = $fs.Length
        }
        finally { $fs.Dispose() }
    }
    catch { return }

    $lines = ($script:LogRest + ($new -replace '\x1b\[[0-9;]*m', '')) -split "\r?\n"
    $script:LogRest = $lines[-1]
    $show = New-Object System.Text.StringBuilder

    for ($i = 0; $i -lt $lines.Count - 1; $i++) {
        $line = $lines[$i]
        if ($line -match 'prompt eval time =\s*[\d.]+ ms /\s*(\d+) tokens.*?([\d.]+) tokens per second') {
            $script:Pending = @{ InTok = [int]$Matches[1]; InRate = [double]$Matches[2] }
        }
        elseif ($line -match '\|\s+eval time =\s*[\d.]+ ms /\s*(\d+) tokens.*?([\d.]+) tokens per second') {
            if ($script:Pending) { $script:Pending.OutTok = [int]$Matches[1]; $script:Pending.OutRate = [double]$Matches[2] }
        }
        elseif ($line -match '^\[GIN\] \S+ - (\S+) \|\s*(\d+) \|\s*(\S+) \|\s*(\S+) \| (\w+)\s+"([^"]+)"') {
            $req = [pscustomobject]@{
                Time = $Matches[1]; Status = [int]$Matches[2]; Duration = $Matches[3]
                Client = $Matches[4]; Method = $Matches[5]; Path = $Matches[6]
            }
            $isPoll = $req.Client -in '127.0.0.1', '::1' -and $req.Method -eq 'GET' -and
                      $req.Path -match '^/api/(ps|tags|version)$'
            if ($isPoll) {
                if ($chkHidePoll.Checked) { continue }
            }
            else {
                $timing = if ($req.Path -match $script:GenPaths) { $script:Pending } else { $null }
                Add-RequestRow $req $timing (-not $backfill)
                if ($timing) { $script:Pending = $null }
            }
        }
        [void]$show.Append($line).Append("`r`n")
    }

    if ($show.Length -gt 0) {
        if ($txtServer.TextLength -gt 200000) { $txtServer.Text = $txtServer.Text.Substring(100000) }
        $txtServer.AppendText($show.ToString())
    }
}

function Update-LoadedModels {
    try { $ps = Invoke-RestMethod -Uri "$(Get-BaseUrl)/api/ps" -TimeoutSec 1 }
    catch {
        $lblServer.Text = 'Server: stopped'; $lblServer.ForeColor = [System.Drawing.Color]::Firebrick
        if ($lvRun.Items.Count) { $lvRun.Items.Clear() }
        $script:LastRunKey = ''
        $tabRun.Text = 'Loaded models (live)'
        return
    }
    $lblServer.Text = 'Server: running'; $lblServer.ForeColor = [System.Drawing.Color]::DarkGreen
    $models = @($ps.models)
    $script:LoadedModel = if ($models.Count -eq 1) { $models[0].name } else { '?' }
    $tabRun.Text = "Loaded models ($($models.Count))"
    $key = ($models | ForEach-Object { "$($_.name)|$($_.size_vram)|$($_.expires_at)" }) -join ';'
    if ($key -eq $script:LastRunKey) { return }   # No change, so no redraw.
    $script:LastRunKey = $key
    $lvRun.BeginUpdate()
    $lvRun.Items.Clear()
    foreach ($m in $models) {
        $gpu = if ($m.size -gt 0) { '{0:N0} %' -f (100 * $m.size_vram / $m.size) } else { '-' }
        $until = if ($m.expires_at) {
            $t = ([datetime]$m.expires_at).ToLocalTime()
            if ($t.Year -gt 2200) { 'Never' } else { $t.ToString('HH:mm:ss') }
        } else { '-' }
        $ctx = if ($m.context_length) { [string]$m.context_length } else { '-' }
        $item = New-Object System.Windows.Forms.ListViewItem($m.name)
        [void]$item.SubItems.Add(('{0:N1} GB' -f ($m.size / 1GB)))
        [void]$item.SubItems.Add(('{0:N1} GB' -f ($m.size_vram / 1GB)))
        [void]$item.SubItems.Add($gpu)
        [void]$item.SubItems.Add($ctx)
        [void]$item.SubItems.Add($until)
        [void]$lvRun.Items.Add($item)
    }
    $lvRun.EndUpdate()
}

$liveTimer = New-Object System.Windows.Forms.Timer
$liveTimer.Interval = 2000
$liveTimer.Add_Tick({ Update-ServerOutput; Update-LoadedModels })

# Timer polls the chat job so the window stays responsive.
$timer = New-Object System.Windows.Forms.Timer
$timer.Interval = 300

# ---------- Events ----------
$btnStart.Add_Click({ Start-OllamaServer })
$btnStop.Add_Click({
    Get-Process -Name 'ollama', 'ollama app' -ErrorAction SilentlyContinue | Stop-Process -Force
    Start-Sleep -Milliseconds 800
    Write-Log 'Server stopped.'
    Update-Status
})
$btnRefresh.Add_Click({ Update-Status; Update-Models })
$btnPull.Add_Click({
    $name = Read-ModelName
    if (-not $name) { return }
    if ($name -notmatch '^[\w\.\-:/]+$') { Write-Log 'Invalid model name.'; return }
    $cmd = "`$env:OLLAMA_HOST='127.0.0.1:$([int]$numPort.Value)'; ollama pull '$name'"
    Start-Process powershell -ArgumentList '-NoExit', '-Command', $cmd
    Write-Log "Pull of $name started in a new window. Click Refresh when it ends."
})
$btnTerm.Add_Click({
    $m = Get-SelectedModel
    if (-not $m) { return }
    $cmd = "`$env:OLLAMA_HOST='127.0.0.1:$([int]$numPort.Value)'; ollama run '$m' --verbose"
    Start-Process powershell -ArgumentList '-NoExit', '-Command', $cmd
})
function Invoke-Unload([string]$Name) {
    $body = @{ model = $Name; keep_alive = 0 } | ConvertTo-Json
    Invoke-RestMethod -Uri "$(Get-BaseUrl)/api/generate" -Method Post -ContentType 'application/json' `
        -Body $body -TimeoutSec 30 | Out-Null
    Write-Log "Unloaded $Name."
}
$btnUnload.Add_Click({
    $m = Get-SelectedModel
    if (-not $m) { return }
    try { Invoke-Unload $m } catch { Write-Log "Unload failed: $($_.Exception.Message)" }
})
$btnUnloadAll.Add_Click({
    try {
        $ps = Invoke-RestMethod -Uri "$(Get-BaseUrl)/api/ps" -TimeoutSec 5
        if (-not $ps.models) { Write-Log 'No models are loaded in memory.'; return }
        foreach ($m in $ps.models) { Invoke-Unload $m.name }
    }
    catch { Write-Log "Unload failed: $($_.Exception.Message)" }
})
$btnSend.Add_Click({ Send-Chat })
$txtInput.Add_KeyDown({
    if ($_.KeyCode -eq 'Enter' -and $_.Control) { $_.SuppressKeyPress = $true; Send-Chat }
})
$btnClear.Add_Click({ $txtChat.Clear(); $script:History.Clear() })

$timer.Add_Tick({
    if (-not $script:ChatJob -or $script:ChatJob.State -eq 'Running') { return }
    $timer.Stop()
    $stats = ''
    try {
        $r = Receive-Job $script:ChatJob -ErrorAction Stop
        $reply = $r.message.content
        [void]$script:History.Add(@{ role = 'assistant'; content = $reply })
        $stats = Format-ChatStats $r
        $txtChat.AppendText("$($r.model): $reply`r`n    [ $stats ]`r`n`r`n")
        Write-Log "$($r.model): $stats"
    }
    catch {
        $txtChat.AppendText("[Error] $($_.Exception.Message)`r`n`r`n")
        if ($script:History.Count -gt 0) { $script:History.RemoveAt($script:History.Count - 1) }
    }
    Remove-Job $script:ChatJob -Force
    $script:ChatJob = $null
    $lblBusy.Text = $stats
    $btnSend.Enabled = $true
})

$form.Add_FormClosing({
    $timer.Stop()
    $liveTimer.Stop()
    if ($script:ChatJob) { Remove-Job $script:ChatJob -Force }
})

$form.Add_Shown({
    $cmd = Get-Command ollama -ErrorAction SilentlyContinue
    if ($cmd) {
        $lblOllama.Text = "Ollama: $((& ollama --version 2>&1) -join ' ' -replace '^.*version is\s*','')"
    }
    else {
        $lblOllama.Text = 'Ollama: NOT FOUND'
        $btnStart.Enabled = $false
        Write-Log 'ollama.exe is not in PATH. Install it from https://ollama.com/download'
    }
    Update-Status
    if (Test-Server) { Update-Models }
    Update-ServerOutput
    Update-LoadedModels
    $liveTimer.Start()
})

[void]$form.ShowDialog()
