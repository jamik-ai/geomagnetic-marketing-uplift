#!/usr/bin/env bash
# Сборка статьи из reports/article.md в DOCX, два PDF (одно- и двухколоночный) и LaTeX-исходник
# для Overleaf (reports/article_latex.zip: article.tex + figures/, компилятор XeLaTeX).
# Нужны: pandoc и Chrome/Chromium (путь можно задать переменной CHROME).
set -euo pipefail
cd "$(dirname "$0")/../reports"

CHROME="${CHROME:-$(command -v google-chrome || command -v chromium || command -v chromium-browser || true)}"
[ -n "$CHROME" ] || { echo "не найден Chrome/Chromium: задайте CHROME=/путь/к/chrome" >&2; exit 1; }
command -v pandoc >/dev/null || { echo "не найден pandoc" >&2; exit 1; }

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

pandoc article.md -o article.docx --resource-path=.

# формулы выводятся как MathML, поэтому PDF строится через браузер
pandoc article.md -s --mathml --css style_1col.css --embed-resources \
    -o "$TMP/article_1col.html" --resource-path=.
"$CHROME" --headless --no-sandbox --disable-gpu --no-pdf-header-footer \
    --print-to-pdf=article.pdf "file://$TMP/article_1col.html" >/dev/null 2>&1

pandoc article.md -s --mathml --lua-filter=wide_tables.lua --css style_2col.css --embed-resources \
    -o "$TMP/article_2col.html" --resource-path=.
"$CHROME" --headless --no-sandbox --disable-gpu --no-pdf-header-footer \
    --print-to-pdf=article_2col.pdf "file://$TMP/article_2col.html" >/dev/null 2>&1

# LaTeX-препринт: компилируется в Overleaf (Menu -> Compiler: XeLaTeX)
mkdir -p "$TMP/latex/figures"
pandoc article.md -s -o "$TMP/latex/article.tex" --resource-path=. \
    -V documentclass=article -V fontsize=11pt -V geometry:a4paper,margin=2.3cm \
    -V mainfont="CMU Serif" -V sansfont="CMU Sans Serif" -V monofont="CMU Typewriter Text" \
    -V linestretch=1.15 -V colorlinks=true -V linkcolor=blue -V urlcolor=blue \
    --include-in-header=latex_header.tex
cp figures/*.png "$TMP/latex/figures/"
rm -f article_latex.zip
python3 -c 'import shutil, sys; shutil.make_archive(sys.argv[1], "zip", sys.argv[2])' \
    "$PWD/article_latex" "$TMP/latex"

echo "готово: reports/article.docx, article.pdf, article_2col.pdf, article_latex.zip"
