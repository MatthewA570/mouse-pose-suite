from .labels import SCHEMA_9

KPT_CSV_HEADER = [
    f"kp{i}_{field}"
    for i in range(SCHEMA_9.count)
    for field in ("x", "y", "conf")
]


def keypoint_csv_values(kxy, kcf):
    values = []
    for i in range(SCHEMA_9.count):
        if kxy is not None and i < len(kxy):
            x, y = kxy[i][:2]
            confidence = float(kcf[i]) if kcf is not None and i < len(kcf) else 1.0
            values.extend((float(x), float(y), confidence))
        else:
            values.extend((float("nan"),) * 3)
    return values


def spreadsheet_cell(value):
    if isinstance(value, str) and value.lstrip(" ").startswith(("=", "+", "-", "@", "\t", "\r", "\n")):
        # DictReader returns numbers as strings too.
        if value.startswith(("+", "-")):
            try:
                float(value)
                return value
            except ValueError:
                pass
        return "'" + value
    return value
