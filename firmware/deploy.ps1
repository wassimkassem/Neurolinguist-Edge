# Flash the NeuroLinguist Edge firmware to the board (PowerShell, from this folder).
#
#   First time (setup.sh on the VM prints this exact line with your IP and key):
#     powershell -ExecutionPolicy Bypass -File .\deploy.ps1 -Port COM3 -Ssid "hotspot" -Password "pass" -BridgeUrl "http://IP:5000" -DeviceKey "KEY"
#   Later updates (secrets.py already written):
#     powershell -ExecutionPolicy Bypass -File .\deploy.ps1 -Port COM3
#   Hardware bring-up first, without starting the app on boot:
#     powershell -ExecutionPolicy Bypass -File .\deploy.ps1 -Port COM3 -NoMain ;  mpremote connect COM3 run bringup.py
param(
    [string]$Port = "COM3",
    [string]$Ssid, [string]$Password, [string]$BridgeUrl, [string]$DeviceKey,
    [switch]$NoMain
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Get-Command mpremote -ErrorAction SilentlyContinue)) {
    Write-Host "Installing mpremote..."
    python -m pip install --quiet mpremote
}

function Py-Str([string]$s) { '"' + $s.Replace('\', '\\').Replace('"', '\"') + '"' }

if ($Ssid -and $BridgeUrl -and $DeviceKey) {
    $lines = @(
        "WIFI_SSID = $(Py-Str $Ssid)",
        "WIFI_PASSWORD = $(Py-Str $Password)",
        "BRIDGE_URL = $(Py-Str $BridgeUrl.TrimEnd('/'))",
        "DEVICE_KEY = $(Py-Str $DeviceKey)"
    )
    # UTF-8 without a BOM: iPhone hotspot names often contain a curly apostrophe.
    [System.IO.File]::WriteAllLines((Join-Path $PSScriptRoot "secrets.py"), $lines,
                                    (New-Object System.Text.UTF8Encoding $false))
    Write-Host "wrote secrets.py"
} elseif (-not (Test-Path "secrets.py")) {
    Write-Error "First run needs -Ssid, -Password, -BridgeUrl and -DeviceKey (setup.sh prints them)."
}

# Run mpremote through python.exe: Windows Smart App Control can block the unsigned
# mpremote.exe launcher that pip installs. A function beats an .exe in name lookup.
function mpremote { & python -m mpremote @args }

$ErrorActionPreference = "Continue"
foreach ($d in @("lib", "fonts")) { mpremote connect $Port fs mkdir ":$d" 2>$null | Out-Null }

$files = @(
    "lib/ili9341.py", "lib/xglcd_font.py", "lib/sdcard.py", "lib/ssd1306.py",
    "fonts/IBMPlexMono12x24.c",
    "fonts/label.aaf", "fonts/body.aaf", "fonts/strong.aaf", "fonts/title.aaf", "fonts/num.aaf",
    "config.py", "secrets.py", "audio.py", "storage.py", "aafont.py", "display.py", "net.py", "bringup.py"
)
if ($NoMain) { mpremote connect $Port fs rm ":main.py" 2>$null | Out-Null } else { $files += "main.py" }

foreach ($f in $files) {
    Write-Host "-> $f"
    mpremote connect $Port fs cp $f ":$f"
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Copy failed: $f. Close any other serial window (mpfshell, PuTTY) holding $Port."
        exit 1
    }
}
mpremote connect $Port reset | Out-Null
if ($NoMain) {
    Write-Host "Bring-up files copied. Next: mpremote connect $Port run bringup.py"
} else {
    Write-Host "Done. The board restarted into NeuroLinguist Edge."
}
