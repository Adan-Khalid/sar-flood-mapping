# Records the versions of every tool this project uses in reports/env/tool_versions.txt.
# Run from the repository root:  powershell -ExecutionPolicy Bypass -File scripts/record_tool_versions.ps1

$ErrorActionPreference = "Continue"
$out = "reports/env/tool_versions.txt"
New-Item -ItemType Directory -Force (Split-Path $out) | Out-Null

$lines = @()
$lines += "Recorded: $(Get-Date -Format 'yyyy-MM-dd HH:mm')"
$lines += "OS: $((Get-CimInstance Win32_OperatingSystem).Caption) $((Get-CimInstance Win32_OperatingSystem).Version)"
$lines += "CPU: $((Get-CimInstance Win32_Processor).Name)"
$lines += "RAM (GB): $([math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1))"
$lines += ""
$lines += "== Python environment (uv) =="
$lines += (uv --version)
$lines += (uv run python -c "import sys, rasterio, geopandas, numpy, pyproj, matplotlib; print('Python', sys.version.split()[0]); print('rasterio', rasterio.__version__, '(GDAL', rasterio.__gdal_version__ + ')'); print('geopandas', geopandas.__version__); print('numpy', numpy.__version__); print('pyproj', pyproj.__version__, '(PROJ', pyproj.proj_version_str + ')'); print('matplotlib', matplotlib.__version__)")
$lines += ""

$lines += "== QGIS =="
$qgis = Get-ChildItem "C:\Program Files\QGIS*\bin\qgis_process-qgis-ltr.bat" -ErrorAction SilentlyContinue | Select-Object -First 1
if ($qgis) { $lines += (& $qgis.FullName --version 2>$null | Select-Object -First 7) } else { $lines += "not found" }
$lines += ""

$lines += "== ESA SNAP =="
$gpt = Get-ChildItem "C:\Program Files\esa-snap*\bin\gpt.exe", "$env:USERPROFILE\esa-snap*\bin\gpt.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
if ($gpt) {
    $lines += "gpt: $($gpt.FullName)"
    $lines += (& $gpt.FullName --diag 2>&1 | ForEach-Object { "$_" } | Where-Object { $_ -notmatch "^(INFO|WARNING):|^At line|^\+|CategoryInfo|FullyQualifiedErrorId|^\s*$" })
    $lines += ""
    $lines += "Sentinel-1 operators used by the processing graph:"
    $help = & $gpt.FullName -h 2>&1 | Out-String
    foreach ($op in 'Apply-Orbit-File', 'Remove-GRD-Border-Noise', 'ThermalNoiseRemoval', 'Calibration', 'Speckle-Filter', 'Terrain-Correction', 'LinearToFromdB', 'Subset', 'SliceAssembly') {
        $found = $help -match "(?m)^\s+$([regex]::Escape($op))\s"
        $lines += ("  {0,-26} {1}" -f $op, $(if ($found) { "available" } else { "MISSING" }))
    }
} else { $lines += "not found" }

# keep the user folder out of the saved file
$lines = $lines | ForEach-Object { "$_" -ireplace [regex]::Escape($env:USERPROFILE), "~" }
$lines | Out-File -FilePath $out -Encoding utf8
Write-Output "Wrote $out"
