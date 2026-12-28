#!/usr/bin/env bash
# Сборка статьи из reports/article.md в DOCX, два PDF (одно- и двухколоночный) и LaTeX-исходник
# для Overleaf (reports/article_latex.zip: article.tex + figures/, компилятор XeLaTeX).
# С аргументом preprint собирает препринт в журнальном шаблоне elsarticle: PDF, DOCX и LaTeX-исходник.
# Нужны: pandoc и Chrome/Chromium (путь можно задать переменной CHROME); для препринта — pandoc и
# tectonic (переменная TECTONIC).
set -euo pipefail
cd "$(dirname "$0")/../reports"

if [ "${1:-article}" = preprint ]; then
    command -v pandoc >/dev/null || { echo "не найден pandoc" >&2; exit 1; }
    TECTONIC="${TECTONIC:-$(command -v tectonic || true)}"
    [ -n "$TECTONIC" ] || { echo "не найден tectonic: задайте TECTONIC=/путь" >&2; exit 1; }
    TMP="$(mktemp -d)"
    trap 'rm -rf "$TMP"' EXIT
    mkdir "$TMP/figures"
    grep -o 'figures/[a-z_0-9]*\.png' preprint.md | sort -u | xargs -I{} cp {} "$TMP/figures/"
    pandoc preprint.md -o preprint.docx --resource-path=.
    pandoc preprint.md -t latex --template journal_template.tex --lua-filter journal.lua \
        -o "$TMP/preprint.tex"
    (cd "$TMP" && "$TECTONIC" --chatter minimal preprint.tex)
    mv "$TMP/preprint.pdf" preprint.pdf
    rm -f preprint_latex.zip
    python3 -c 'import shutil, sys; shutil.make_archive(sys.argv[1], "zip", sys.argv[2])' \
        "$PWD/preprint_latex" "$TMP"
    echo "готово: reports/preprint.pdf, preprint.docx, preprint_latex.zip"
    exit 0
fi

CHROME="${CHROME:-$(command -v google-chrome || command -v chromium || command -v chromium-browser || true)}"
[ -n "$CHROME" ] || { echo "не найден Chrome/Chromium: задайте CHROME=/путь/к/chrome" >&2; exit 1; }
command -v pandoc >/dev/null || { echo "не найден pandoc" >&2; exit 1; }

NAME=article
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

pandoc $NAME.md -o $NAME.docx --resource-path=.

# формулы выводятся как MathML, поэтому PDF строится через браузер
pandoc $NAME.md -s --mathml --css style_1col.css --embed-resources \
    -o "$TMP/article_1col.html" --resource-path=.
"$CHROME" --headless --no-sandbox --disable-gpu --disable-pdf-tagging --no-pdf-header-footer \
    --print-to-pdf=$NAME.pdf "file://$TMP/article_1col.html" >/dev/null 2>&1

pandoc $NAME.md -s --mathml --lua-filter=wide_tables.lua --css style_2col.css --embed-resources \
    -o "$TMP/article_2col.html" --resource-path=.
"$CHROME" --headless --no-sandbox --disable-gpu --disable-pdf-tagging --no-pdf-header-footer \
    --print-to-pdf=${NAME}_2col.pdf "file://$TMP/article_2col.html" >/dev/null 2>&1

# LaTeX-препринт: компилируется в Overleaf (Menu -> Compiler: XeLaTeX)
mkdir -p "$TMP/latex/figures"
pandoc $NAME.md -s -o "$TMP/latex/$NAME.tex" --resource-path=. \
    -V documentclass=article -V fontsize=11pt -V geometry:a4paper,margin=2.3cm \
    -V mainfont="CMU Serif" -V sansfont="CMU Sans Serif" -V monofont="CMU Typewriter Text" \
    -V linestretch=1.15 -V colorlinks=true -V linkcolor=blue -V urlcolor=blue \
    --include-in-header=latex_header.tex
cp figures/*.png "$TMP/latex/figures/"
rm -f ${NAME}_latex.zip
python3 -c 'import shutil, sys; shutil.make_archive(sys.argv[1], "zip", sys.argv[2])' \
    "$PWD/${NAME}_latex" "$TMP/latex"

echo "готово: reports/$NAME.docx, $NAME.pdf, ${NAME}_2col.pdf, ${NAME}_latex.zip"
