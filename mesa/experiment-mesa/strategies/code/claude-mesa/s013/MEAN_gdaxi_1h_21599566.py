import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_pct": (0.5, 3.0, "float"),
    "hold_bars": (12, 21, "int"),
}


def indicators(df, drop_pct, hold_bars):
    hour = df.index.hour
    is_ref_bar = (hour == 18)

    # close_ref: close de la barra anterior (inclusive) cuya hora es 18
    close_at_ref = df["close"].where(is_ref_bar)
    close_ref = close_at_ref.ffill()
    # close_ref debe ser estrictamente anterior a la barra actual cuando la
    # barra actual es la de referencia: desplazamos 1 para no usar el propio
    # cierre de la barra actual como su propia referencia.
    close_ref_prev = close_ref.shift(1).where(is_ref_bar).ffill()

    r24 = df["close"] / close_ref_prev - 1.0

    out = pd.DataFrame(index=df.index)
    out["is_ref_bar"] = is_ref_bar
    out["close_ref"] = close_ref_prev
    out["r24"] = r24
    return out


def generate_signals(df, drop_pct, hold_bars):
    ind = indicators(df, drop_pct, hold_bars)
    hour = df.index.hour
    is_ref_bar = ind["is_ref_bar"].to_numpy()
    close_ref = ind["close_ref"].to_numpy()
    r24 = ind["r24"].to_numpy()
    close = df["close"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    threshold = -drop_pct / 100.0

    in_position = False
    entry_close_ref = np.nan
    operable_count = 0

    for i in range(n):
        is_midnight = (hour[i] == 0)

        if in_position:
            if not is_midnight:
                operable_count += 1
                reverted = close[i] >= entry_close_ref
                timed_out = operable_count >= hold_bars
                if reverted or timed_out:
                    exits[i] = True
                    in_position = False
                    entry_close_ref = np.nan
                    operable_count = 0
            # si es barra de medianoche: no se evalua salida, no cuenta como tenencia
            continue

        # solo se evalua entrada en barras de referencia (hora de broker 18)
        if is_ref_bar[i] and not np.isnan(close_ref[i]):
            if r24[i] <= threshold:
                entries[i] = True
                in_position = True
                entry_close_ref = close_ref[i]
                operable_count = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits