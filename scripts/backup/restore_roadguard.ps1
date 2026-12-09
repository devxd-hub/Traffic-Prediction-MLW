param([Parameter(ValueFromRemainingArguments = $true)][string[]]$ArgsList)
python -B "$PSScriptRoot\backup_roadguard.py" restore @ArgsList
