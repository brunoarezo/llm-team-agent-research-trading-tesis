import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "comp_window": (3, 15, "int"),
    "comp_pct": (10, 50, "float"),
    "atr_mult": (0.5, 3.0, "float"),
    "hold_bars": (4, 30, "int"),
}


def indicators(df, comp_window, comp_pct, atr_mult, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    comp_window = int(comp_window)

    roll_high = high.rolling(comp_window).max()
    roll_low = low.rolling(comp_window).min()
    rango_comp = roll_high - roll_low

    # percentil móvil de rango_comp sobre las últimas 200 barras (solo pasado)
    rango_pct_rank = rango_comp.rolling(200, min_periods=comp_window).apply(
        lambda x: (pd.Series(x).rank(pct=True).iloc[-1]) * 100.0, raw=False
    )

    # máximo de las comp_window barras PREVIAS a la actual (sin incluir la actual)
    prev_max = high.shift(1).rolling(comp_window).max()

    # ATR(14) clásico, usando solo datos pasados
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["rango_comp"] = rango_comp
    out["rango_pct_rank"] = rango_pct_rank
    out["prev_max"] = prev_max
    out["atr"] = atr
    out["close"] = close
    return out


def generate_signals(df, comp_window, comp_pct, atr_mult, hold_bars):
    comp_window = int(comp_window)
    hold_bars = int(hold_bars)

    ind = indicators(df, comp_window, comp_pct, atr_mult, hold_bars)
    close = df["close"]

    # compresión válida: el rango_comp de la barra PREVIA (ya cerrada antes del quiebre)
    # está por debajo del percentil comp_pct de su propia distribución reciente
    comp_valida = (ind["rango_pct_rank"].shift(1) <= comp_pct)

    # quiebre al alza confirmado a cierre: close actual supera el máximo de las
    # comp_window barras anteriores a la actual
    quiebre = close > ind["prev_max"]

    entries = (comp_valida & quiebre).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    atr = ind["atr"]
    in_pos = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_pos = 0

    entries_arr = entries.values
    close_arr = close.values
    atr_arr = atr.values

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            target = entry_price + atr_mult * entry_atr
            stop = entry_price - (atr_mult * entry_atr) / 2.0
            price = close_arr[i]
            hit_target = (not np.isnan(target)) and price >= target
            hit_stop = (not np.isnan(stop)) and price <= stop
            hit_time = bars_in_pos >= hold_bars

            if hit_target or hit_stop or hit_time:
                exits_arr[i] = True
                in_pos = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_pos = 0
                # no permitir reentrada en la misma barra de salida
                continue

        if (not in_pos) and entries_arr[i]:
            a = atr_arr[i]
            if not np.isnan(a) and a > 0:
                in_pos = True
                entry_price = close_arr[i]
                entry_atr = a
                bars_in_pos = 0
            else:
                entries_arr[i] = False

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits