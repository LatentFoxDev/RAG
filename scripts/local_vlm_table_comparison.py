"""核验原表列中的每个印刷数值，再计算有限集合上的最大值、最小值和极差。"""

import re
from decimal import Decimal

from scripts.local_vlm_pdf_tables import table_views

NUMBER = re.compile(r"([+−-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+))(%?)")


def numeric_columns(table):
    rows = table["printed_rows"]
    if not 4 <= len(rows) <= 24 or not 2 <= len(rows[0]) <= 14:
        return []
    headers = rows[0]
    if any(len(row) != len(headers) for row in rows):
        return []
    labels = [r[0] for r in rows[1:]]
    if any(not v or len(v) > 64 or "\n" in v for v in labels) or len(set(labels)) != len(labels):
        return []
    result = []
    for col, header in enumerate(headers[1:], 1):
        if not header or len(header) > 48 or "\n" in header or headers.count(header) != 1:
            continue
        texts = [row[col] for row in rows[1:]]
        matches = [NUMBER.fullmatch(s.strip()) if s else None for s in texts]
        if not all(matches) or len({m[2] for m in matches}) != 1:
            continue
        numbers = [Decimal(m[1].replace("−", "-").replace(",", "")) for m in matches]
        bottom, top = min(numbers), max(numbers)
        if bottom == top:
            continue
        result.append(
            {
                "column": header,
                "row_count": len(labels),
                "lowest": {
                    "number": texts[numbers.index(bottom)],
                    "rows": [s for s, n in zip(labels, numbers, strict=True) if n == bottom],
                },
                "highest": {
                    "number": texts[numbers.index(top)],
                    "rows": [s for s, n in zip(labels, numbers, strict=True) if n == top],
                },
                "max_minus_min": format(top - bottom, "f"),
                "difference_unit": "percentage_points" if matches[0][2] == "%" else "printed_numeric_units",
            }
        )
    return result


def measurement_views(source):
    if source.get("numeric_column_summary") != "original-table-columns-v1":
        raise ValueError("未知的表格数值输入格式")
    return [
        {"table": table["table"], "columns": columns}
        for table in table_views(source)
        if (columns := numeric_columns(table))
    ]
