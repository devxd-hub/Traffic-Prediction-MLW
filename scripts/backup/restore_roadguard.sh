#!/usr/bin/env sh
set -eu
python -B scripts/backup/backup_roadguard.py restore "$@"
