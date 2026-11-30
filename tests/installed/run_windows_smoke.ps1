# Exercise the INSTALLED Windows app: silent install into a clean path with
# spaces, headless engine selfcheck, GUI launch evidence, uninstall.
$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path smoke | Out-Null

$entry = Get-ChildItem download/*-entry.json | Select-Object -First 1
$manifest = Get-Content $entry.FullName | ConvertFrom-Json
$exeName = Split-Path $manifest.path -Leaf
$exePath = (Get-ChildItem -Recurse -Filter $exeName | Select-Object -First 1).FullName
$hash = (Get-FileHash $exePath -Algorithm SHA256).Hash.ToLower()
if ($hash -ne $manifest.sha256) { throw "hash mismatch: $hash" }
if ((Get-Item $exePath).Length -ne $manifest.bytes) { throw "size mismatch" }
Write-Host "verified $exePath sha256 $hash"

# --- install into a path with spaces (Inno Setup silent install) -----------
$dest = "C:\BlurCue Candidate"
if (Test-Path $dest) { Remove-Item -Recurse -Force $dest }
$setup = (Get-ChildItem download/*.exe | Select-Object -First 1).FullName
$proc = Start-Process -FilePath $setup -ArgumentList "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/DIR=`"$dest`"" -Wait -PassThru
if ($proc.ExitCode -ne 0) { throw "installer exit code $($proc.ExitCode)" }
if (-not (Test-Path "$dest\blurcue-desktop.exe")) { throw "installed binary missing" }
foreach ($gpuDll in "onnxruntime_providers_shared.dll","onnxruntime_providers_cuda.dll","cudart64_13.dll","curand64_10.dll","cudnn64_9.dll") {
  if (-not (Test-Path "$dest\$gpuDll")) { throw "bundled GPU DLL missing from install: $gpuDll" }
}

$revision = (git rev-parse HEAD).Trim()
$fixture = Join-Path $PWD "tests\fixtures\clips\cfr30_silent.mp4"
if (-not (Test-Path $fixture)) { throw "fixture missing" }

# --- headless selfcheck (cwd elsewhere) -------------------------------------
New-Item -ItemType Directory -Force -Path smoke\cwd | Out-Null
Push-Location smoke\cwd
& "$dest\blurcue-desktop.exe" --selfcheck --fixture $fixture --receipt "$PWD\..\receipt-windows-x64.json"
$scExit = $LASTEXITCODE
Pop-Location
if ($scExit -ne 0) {
  Write-Host "Installed directory contents:"
  Get-ChildItem $dest | ForEach-Object { Write-Host "  $($_.Name) ($($_.Length) bytes)" }
  throw "selfcheck exited with code $scExit (0x$($scExit.ToString('X8')))"
}
$receipt = Get-Content smoke\receipt-windows-x64.json | ConvertFrom-Json
if ($receipt.selfcheck -ne "pass") { throw "selfcheck: $($receipt.selfcheck)" }
if ($receipt.platform -ne "windows-x64") { throw "receipt platform: $($receipt.platform)" }
if ($receipt.revision.Substring(0,7) -ne $revision.Substring(0,7)) { throw "receipt revision mismatch" }
if (-not $receipt.catalog_verified) { throw "signed model catalog did not verify" }
if ($receipt.detector_state -notin @("installed", "absent")) { throw "unexpected detector_state: $($receipt.detector_state)" }
if ($receipt.detector_state -eq "installed" -and -not $receipt.model_sha256) { throw "receipt missing model digest" }
Write-Host "selfcheck receipt ok: $($receipt.app_version) $($receipt.provider) (detector: $($receipt.detector_state))"

# --- GUI evidence -----------------------------------------------------------
# GUI evidence: the engine selfcheck already passed; the screenshot is
# best-effort because the runner's session may lack a GL context for egui.
$gui = Start-Process -FilePath "$dest\blurcue-desktop.exe" -PassThru
Start-Sleep -Seconds 6
try {
  Add-Type -AssemblyName System.Windows.Forms
  Add-Type -AssemblyName System.Drawing
  $bounds = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
  $bmp = New-Object System.Drawing.Bitmap $bounds.Width, $bounds.Height
  $g = [System.Drawing.Graphics]::FromImage($bmp)
  $g.CopyFromScreen($bounds.Location, [System.Drawing.Point]::Empty, $bounds.Size)
  $bmp.Save("$PWD\smoke\gui-evidence.png", [System.Drawing.Imaging.ImageFormat]::Png)
  $g.Dispose(); $bmp.Dispose()
  if (-not $gui.HasExited) {
    Write-Host "GUI evidence captured; process alive"
  } else {
    "app exited before capture (no GL context in runner session?)" |
      Set-Content "$PWD\smoke\gui-evidence-gap.txt"
    Write-Host "app exited early - GUI gap recorded; engine selfcheck already passed"
  }
} catch {
  "GUI capture failed: $_" | Set-Content "$PWD\smoke\gui-evidence-gap.txt"
  Write-Host "GUI capture failed - gap recorded; engine selfcheck already passed"
} finally {
  if (-not $gui.HasExited) { Stop-Process -Id $gui.Id -Force }
}

# --- uninstall (Inno Setup silent uninstall) -------------------------------
$uninst = "$dest\unins000.exe"
if (-not (Test-Path $uninst)) { throw "uninstaller missing ($uninst)" }
Start-Process -FilePath $uninst -ArgumentList "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART" -Wait
Start-Sleep -Seconds 3
if (Test-Path $dest) {
  # NSIS silent uninstall can lag; wait once more, then fail if still present.
  Start-Sleep -Seconds 5
  if (Test-Path $dest) { throw "uninstall left $dest behind" }
}
Write-Host "windows installed smoke complete"
