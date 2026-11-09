from __future__ import annotations


def format_report(res: dict) -> str:
    sides = list(res)
    keys = sorted({k for s in sides for k in res[s]})
    lines = ["metric".ljust(18) + "".join(s.rjust(12) for s in sides)]
    for k in keys:
        cells = []
        for s in sides:
            v = res[s].get(k)
            cells.append("-".rjust(12) if v is None else (f"{v:12.3f}" if isinstance(v, float) else f"{v:12d}"))
        lines.append(k.ljust(18) + "".join(cells))
    return "\n".join(lines)
