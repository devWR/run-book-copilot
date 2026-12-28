#!/usr/bin/env bash
# Builds the five images in the registry. Run from anywhere; it builds from the repository root.
set -euo pipefail

if [ "$#" -ne 2 ]; then
  echo "usage: $0 <registry-name> <image-tag>" >&2
  exit 2
fi
registry="$1"
tag="$2"
cd "$(dirname "$0")/.."

# "image dockerfile" pairs. The image names must match infra/apps.bicep.
images=(
  "api api/Dockerfile"
  "ingestion ingestion/Dockerfile"
  "demo demo_system/Dockerfile"
  "mcp-runbook-search mcp_servers/runbook_search/Dockerfile"
  "mcp-telemetry mcp_servers/telemetry/Dockerfile"
)

for entry in "${images[@]}"; do
  read -r image dockerfile <<<"$entry"
  az acr build --registry "$registry" --image "$image:$tag" --file "$dockerfile" .
done
