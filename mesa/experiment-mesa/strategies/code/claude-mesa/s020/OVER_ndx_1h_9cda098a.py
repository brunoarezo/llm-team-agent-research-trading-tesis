import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_pct": (0.3, 3.0, "float"),
    "hold_bars": (5, 40, "int"),
}


def indicators(df, drop_pct, hold_bars):
    hour = df.index.hour
    day = df.index.normalize()

    # Ancla de apertura del contado (NY 09:00 = hora de broker 16).
    # Solo se conoce desde que esa barra ocurre; antes de eso queda NaN.
    ap_raw = df["open"].where(hour == 16)
    ap = ap_raw.groupby(day).ffill()

    # Cierre de la hora del reajuste (NY 15:00-16:00 = hora de broker 22).
    # Solo se conoce desde que esa barra ocurre; antes de eso queda NaN,
    # por lo que no se propaga informacion futura hacia horas previas del dia.
    cl_raw = df["close"].where(hour == 22)
    cl = cl_raw.groupby(day).ffill()

    d_ret = cl / ap - 1.0

    out = pd.DataFrame(index=df.index)
    out["ap"] = ap
    out["cl"] = cl
    out["d_ret"] = d_ret
    return out


def generate_signals(df, drop_pct, hold_bars):
    ind = indicators(df, drop_pct, hold_bars)
    hours = df.index.hour.values
    d_ret = ind["d_ret"].values
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    threshold = -drop_pct / 100.0

    in_position = False
    exit_idx_pending = None

    for i in range(n):
        if in_position and exit_idx_pending is not None and i == exit_idx_pending:
            exits.iloc[i] = True
            in_position = False
            exit_idx_pending = None

        if (
            (not in_position)
            and hours[i] == 22
            and not np.isnan(d_ret[i])
            and d_ret[i] <= threshold
        ):
            entries.iloc[i] = True
            in_position = True

            target = i + int(hold_bars)
            if target >= n:
                target = None
            else:
                while target < n and hours[target] == 0:
                    target += 1
                if target >= n:
                    target = None
            exit_idx_pending = target

    return entries, exits