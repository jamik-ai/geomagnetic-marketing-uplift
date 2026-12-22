-- Journal layout: a paragraph "**Таблица N. ...**" followed by a table becomes a LaTeX table with a
-- caption, an image paragraph becomes a figure. Tables of 6+ columns and images of class "wide"
-- span both columns. LaTeX numbers the floats itself, so the numbers typed in the text are dropped.
local function latex(inlines)
  return (pandoc.write(pandoc.Pandoc({ pandoc.Plain(inlines) }), "latex"):gsub("%s+$", ""))
end

local function cells(row, bold)
  local out = {}
  for _, cell in ipairs(row.cells) do
    local text = latex(pandoc.utils.blocks_to_inlines(cell.contents))
    out[#out + 1] = bold and ("\\textbf{" .. text .. "}") or text
  end
  return table.concat(out, " & ") .. " \\\\"
end

local function table_float(caption, tbl)
  local n = #tbl.colspecs
  local wide = n >= 6
  local env = wide and "table*" or "table"
  local width = wide and "\\textwidth" or "\\columnwidth"
  -- pandoc takes relative widths from the dashes of the Markdown separator row
  local spec = {}
  for i = 1, n do
    local share = tbl.colspecs[i][2] or 1 / n
    spec[i] = string.format(
      ">{\\raggedright\\arraybackslash}p{\\dimexpr %.4f%s-2\\tabcolsep\\relax}", share, width)
  end
  local lines = { "\\begin{" .. env .. "}[t]", "\\caption{" .. caption .. "}", "\\footnotesize",
    "\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{@{}" .. table.concat(spec) .. "@{}}",
    "\\toprule" }
  for _, row in ipairs(tbl.head.rows) do lines[#lines + 1] = cells(row, true) end
  lines[#lines + 1] = "\\midrule"
  for _, body in ipairs(tbl.bodies) do
    for _, row in ipairs(body.body) do lines[#lines + 1] = cells(row, false) end
  end
  lines[#lines + 1] = "\\bottomrule\n\\end{tabular}\n\\end{" .. env .. "}"
  return pandoc.RawBlock("latex", table.concat(lines, "\n"))
end

local function figure_float(image, caption)
  local wide = image.classes:includes("wide")
  local env = wide and "figure*" or "figure"
  local width = wide and "0.86\\textwidth" or "\\columnwidth"
  return pandoc.RawBlock("latex", string.format(
    "\\begin{%s}[t]\n\\centering\n\\includegraphics[width=%s]{%s}\n\\caption{%s}\n\\end{%s}",
    env, width, image.src, caption, env))
end

local function strip(text, label)
  return (text:gsub("^" .. label .. "[%s~]*%d+%.%s*", ""))
end

function Blocks(blocks)
  local out, i = {}, 1
  while i <= #blocks do
    local block, following = blocks[i], blocks[i + 1]
    if block.t == "Para" and following and following.t == "Table" then
      local inlines = block.content
      if #inlines == 1 and inlines[1].t == "Strong" then inlines = inlines[1].content end
      out[#out + 1] = table_float(strip(latex(inlines), "Таблица"), following)
      i = i + 2
    elseif block.t == "Figure" then
      local image
      block:walk({ Image = function(img) image = img end })
      local caption = latex(pandoc.utils.blocks_to_inlines(block.caption.long))
      out[#out + 1] = figure_float(image, strip(caption, "Рис%."))
      i = i + 1
    else
      if block.t == "Header" and pandoc.utils.stringify(block) == "Литература" then
        out[#out + 1] = block
        block = pandoc.RawBlock("latex", "\\small\\raggedright")
      end
      out[#out + 1] = block
      i = i + 1
    end
  end
  return out
end
