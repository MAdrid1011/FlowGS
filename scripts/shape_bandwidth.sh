#!/usr/bin/env bash
set -euo pipefail
# Apply or reset Linux tc token-bucket Ethernet rate shaping on each cluster node (e.g., 5 GbE sweep).
# Usage:
#   sudo bash scripts/shape_bandwidth.sh eth0 5gbit
#   sudo bash scripts/shape_bandwidth.sh eth0 reset
IFACE="${1:-eth0}"
RATE="${2:-reset}"

if [ "${RATE}" = "reset" ]; then
  tc qdisc del dev "${IFACE}" root 2>/dev/null || true
  echo "[tc] Reset egress rate shaping on ${IFACE} (native line rate restored)."
else
  tc qdisc replace dev "${IFACE}" root tbf rate "${RATE}" burst 256kb latency 5ms
  echo "[tc] Applied egress shaping ${RATE} on ${IFACE}."
fi
