-- Двухколоночная вёрстка: широкие таблицы (6 столбцов и больше) вместе с подписью
-- оборачиваются в <div class="wide"> и занимают обе колонки (см. style_2col.css).
function Blocks(blocks)
  local out = {}
  local i = 1
  while i <= #blocks do
    local block, following = blocks[i], blocks[i + 1]
    if block.t == "Para" and following and following.t == "Table" and #following.colspecs >= 6 then
      out[#out + 1] = pandoc.Div({ block, following }, pandoc.Attr("", { "wide" }))
      i = i + 2
    else
      out[#out + 1] = block
      i = i + 1
    end
  end
  return out
end

