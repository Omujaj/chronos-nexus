param(
    [string]$Tier = "small",
    [int]$Seed = 2026,
    [string]$Output = "",
    [switch]$NoPaths
)
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $here
if (-not $Output) { $Output = "results/run_$Tier`_$Seed.json" }
$argsList = @("-m", "chronos", "run", "--tier", $Tier, "--seed", "$Seed", "--output", $Output)
if ($NoPaths) { $argsList += "--no-paths" }
python @argsList
