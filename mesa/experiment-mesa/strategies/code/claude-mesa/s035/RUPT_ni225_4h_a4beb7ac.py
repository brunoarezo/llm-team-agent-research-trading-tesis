import numpy as np
import pandas as pd

PARAM_SPACE = {
    "w_cap": (0.3, 2.0, "float"),
    "buf": (0.05, 0.6, "float"),
    "k_stop": (0.5, 3.0, "float"),
    "hold_bars": (1, 8, "int"),
}


def _session_range_columns(df):
    """
    Construye, sin agregación por día de calendario ni mirar el futuro,
    las columnas del rango de la sesión de contado de Tokio fijado en la
    barra de hora de bróker 04, desplazadas una barra y propagadas hacia
    adelante (ffill) hasta la siguiente actualización.
    """
    hour = pd.Series(df.index.hour, index=df.index)
    mask4 = hour == 4

    high = df["high"]
    low = df["low"]
    high_prev = high.shift(1)
    low_prev = low.shift(1)

    ra_hi_raw = pd.Series(np.nan, index=df.index)
    ra_lo_raw = pd.Series(np.nan, index=df.index)
    ra_raw = pd.Series(np.nan, index=df.index)

    ra_hi_raw[mask4] = np.maximum(high[mask4], high_prev[mask4])
    ra_lo_raw[mask4] = np.minimum(low[mask4], low_prev[mask4])
    ra_raw[mask4] = ra_hi_raw[mask4] - ra_lo_raw[mask4]

    # mediana rodante de los 20 valores anteriores SOLO sobre la subserie
    # de barras de hora 04, excluyendo el valor del propio día (shift(1)
    # dentro de la subserie, antes de volver a mapearla a la grilla completa).
    sub = ra_raw[mask4]
    med_sub = sub.rolling(20, min_periods=20).median().shift(1)
    med_raw = pd.Series(np.nan, index=df.index)
    med_raw[mask4] = med_sub

    # desplazar una barra y propagar hacia adelante el último valor válido:
    # las barras 00 y 04 heredan el valor del día de bróker anterior, y
    # desde la barra 08 del día d llevan el valor fijado en la barra 04 de d.
    RA_hi = ra_hi_raw.shift(1).ffill()
    RA_lo = ra_lo_raw.shift(1).ffill()
    RA = ra_raw.shift(1).ffill()
    med20 = med_raw.shift(1).ffill()

    return RA_hi, RA_lo, RA, med20, hour


def _atr20(df):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_raw = tr.rolling(20, min_periods=20).mean()
    # ATR(20) tomado desplazado una barra: nunca usa la barra actual.
    return atr_raw.shift(1)


def indicators(df, w_cap, buf, k_stop, hold_bars):
    RA_hi, RA_lo, RA, med20, hour = _session_range_columns(df)
    atr20 = _atr20(df)

    breakout_level = RA_hi + buf * atr20
    breakout_margin = df["close"] - breakout_level

    out = pd.DataFrame(
        {
            "RA_hi": RA_hi,
            "RA_lo": RA_lo,
            "RA": RA,
            "med20": med20,
            "atr20": atr20,
            "breakout_level": breakout_level,
            "breakout_margin": breakout_margin,
        },
        index=df.index,
    )
    return out


def generate_signals(df, w_cap, buf, k_stop, hold_bars):
    ind = indicators(df, w_cap, buf, k_stop, hold_bars)
    RA = ind["RA"]
    RA_hi = ind["RA_hi"]
    med20 = ind["med20"]
    atr20 = ind["atr20"]
    breakout_margin = ind["breakout_margin"]

    hour = pd.Series(df.index.hour, index=df.index)
    eval_hours = hour.isin([8, 12, 16])

    cond = (
        (RA <= w_cap * med20)
        & (breakout_margin > 0)
        & RA_hi.notna()
        & med20.notna()
        & atr20.notna()
        & eval_hours
    )
    cond = cond.fillna(False)

    # la orden se ejecuta en la apertura de la barra siguiente al cierre
    # evaluado (8->12, 12->16, 16->20): nunca cae en la barra de hora 00.
    candidate = cond.shift(1).fillna(False).to_numpy()

    open_arr = df["open"].to_numpy(dtype=float)
    low_arr = df["low"].to_numpy(dtype=float)
    atr_arr = atr20.to_numpy(dtype=float)
    hour_arr = df.index.hour.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    stop_level = np.nan
    exit_due_idx = -1
    pending_h0_breach = False

    for i in range(n):
        if in_position:
            if pending_h0_breach:
                # perforamiento ocurrido dentro de una barra de hora 00:00:
                # se liquida en la apertura de la barra de hora 04:00.
                exits[i] = True
                in_position = False
                pending_h0_breach = False
                continue

            low_i = low_arr[i]
            breached = (
                not np.isnan(low_i) and not np.isnan(stop_level) and low_i <= stop_level
            )
            if breached:
                if hour_arr[i] == 0:
                    pending_h0_breach = True
                else:
                    exits[i] = True
                    in_position = False
                continue

            if i == exit_due_idx:
                exits[i] = True
                in_position = False
                continue
        else:
            if candidate[i] and not np.isnan(atr_arr[i]):
                entries[i] = True
                in_position = True
                entry_price = open_arr[i]
                stop_level = entry_price - k_stop * atr_arr[i]
                target = i + int(hold_bars)
                if target < n and hour_arr[target] == 0:
                    target += 1
                exit_due_idx = target

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s