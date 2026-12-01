#!/usr/bin/env bash
# Convert the Markdown reports to PDF (needs pandoc and LibreOffice).
# Usage: bash tools/build_reports.sh
set -euo pipefail
cd "$(dirname "$0")/.."
for md in part1_data_analytics/insights_report.md \
          part2_python/report.md \
          part3_machine_learning/responsible_ai_report.md \
          final_capstone_report.md; do
  [ -f "$md" ] || continue
  dir=$(dirname "$md"); base=$(basename "$md" .md)
  pandoc "$md" -o "$dir/$base.docx" --resource-path="$dir"
  soffice --headless --convert-to pdf --outdir "$dir" "$dir/$base.docx" >/dev/null
  rm -f "$dir/$base.docx"
  echo "built $dir/$base.pdf"
done
