#!/usr/bin/env bash
# Northflank job "upload-help" — keeps the container alive so you can upload parquet
# from your PC with the Northflank CLI:
#
#   northflank upload job file \
#     --projectId PRINCESSA \
#     --job upload-help \
#     --localPath "C:\...\quant-hack-mp\data\history\" \
#     --remotePath "/app/data/history/"
#
# Job source: External image docker.io/library/alpine:3.19
# Run command:  bash scripts/northflank/upload_help.sh
# Volume mount: quanthack-data -> /app/data/history
set -euo pipefail

echo "upload-help: waiting for northflank upload (volume /app/data/history)..."
exec sleep 3600
