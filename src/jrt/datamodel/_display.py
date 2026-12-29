"""Format declaration facts without importing a notebook or touching data."""

from collections import Counter
from html import escape
from itertools import islice


PREVIEW = 5
HEADERS = ("Attribute", "Meaning", "Type", "Ordering", "Unit", "Role")


def html_table(headers, rows):
    """Escape all cells, including strings supplied by dataset authors."""
    head = "".join(f'<th scope="col">{escape(name)}</th>' for name in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(cell))}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return ('<div style="overflow-x:auto"><table style="text-align:left;width:100%">'
            f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>")


def _axes(attribute):
    return f" ({', '.join(attribute.axes)})" if attribute.axes else ""


def dimension_summary(table):
    """List shared lengths separately from the order within each value."""
    return "Dimensions · " + ", ".join(f"{k}={v}" for k, v in table.dimensions.items())


def attribute_rows(attributes, keys=(), *, preview=False):
    """Use the same role and ordering vocabulary in previews and full reports."""
    items = attributes.items()
    if preview:
        items = islice(items, PREVIEW)
    for name, attribute in items:
        role = "key" if name in keys else "value"
        if attribute.temporal:
            role = "temporal " + role
        order = attribute.ordering or ("unordered" if attribute.value_type == "categorical"
                                       else "unspecified")
        if attribute.period is not None:
            order += f" (period {attribute.period})"
        if attribute.centre is not None:
            order += f" (centre {attribute.centre})"
        kind = attribute.value_type
        if attribute.levels:
            if preview and len(attribute.levels) > 10:
                kind += f" ({len(attribute.levels)} levels)"
            else:
                kind += " " + repr(attribute.levels)
        yield name, attribute.meaning, kind + _axes(attribute), order, attribute.unit or "—", role


def preview(attributes, keys=(), *, html):
    counts = Counter(a.value_type for a in attributes.values())
    types = ", ".join(f"{counts[k]:,} {k}" for k in ("categorical", "ordinal", "quantitative"))
    size = len(attributes)
    summary = f"{size:,} {'attribute' if size == 1 else 'attributes'} · {types}"
    if size > PREVIEW:
        summary += f" · Showing {PREVIEW} of {size:,}"
    if html:
        rows = attribute_rows(attributes, keys, preview=True)
        return f"<p>{summary}</p>" + html_table(HEADERS, rows)
    names = (name + _axes(attributes[name]) for name in islice(attributes, PREVIEW))
    return summary + "\n" + ", ".join(names)


def table_facts(table):
    """Keep declared row counts separate from the number of attributes."""
    keys = table.key_names
    identity = f"key ({', '.join(keys)})" if keys else "implicit row index"
    if table.time_keys:
        identity += " (time-varying)"
    count = "unknown" if table.cardinality is None else f"{table.cardinality:,}"
    return identity, count


def tables(named_tables, *, html):
    """Keep counts per part and share previews only across identical ordered schemas."""
    rows = []
    groups = []
    for name, table in named_tables:
        identity, count = table_facts(table)
        rows.append((name, table.item, identity, count, len(table.attributes)))
        # Mapping equality alone loses column order. Keep the original
        # declaration so inspection never requires hashing attribute values.
        for other, names in groups:
            if (table.key == other.key and table.dimensions == other.dimensions
                    and table.attributes == other.attributes
                    and tuple(table.attributes) == tuple(other.attributes)):
                names.append(name)
                break
        else:
            groups.append((table, [name]))

    if html:
        headers = ("Table", "Item", "Identity", "Declared items", "Attributes")
        if not rows[0][0]:  # Inspecting a standalone table without a part name.
            headers = headers[1:]
            rows = [row[1:] for row in rows]
        result = [html_table(headers, rows)]
    else:
        result = [
            f"Table {name}".rstrip() + f" · {item} · {identity} · Declared items {count}"
            for name, item, identity, count, _ in rows
        ]

    for table, names in groups:
        if len(groups) > 1:
            title = ", ".join(names)
            result.append(f"<strong>{escape(title)}</strong>" if html else title)
        if table.dimensions:
            summary = dimension_summary(table)
            result.append(f"<p>{escape(summary)}</p>" if html else summary)
        result.append(preview(table.attributes, table.key_names, html=html))
    return "\n".join(result)
