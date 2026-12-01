import pandas as pd
import numpy as np

PARAM_SPACE = {
    "break_bars": (15, 100, "int"),
    "hold_above_bars": (1, 6, "int"),
    "tp_atr_mult": (1.5, 9.0, "float"),
    "atr_len": (10, 55, "int"),
}


def _atr(df, atr_len):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(atr_len, min_periods=atr_len).mean()


def indicators(df, break_bars, hold_above_bars, tp_atr_mult, atr_len):
    high = df["high"]
    close = df["close"]

    # Nivel de ruptura: máximo de los break_bars previos, excluyendo la barra actual.
    level = high.shift(1).rolling(break_bars, min_periods=break_bars).max()

    atr = _atr(df, atr_len)

    # Barra de quiebre: cierre actual supera el nivel calculado con datos previos,
    # y la barra anterior cerró por debajo o igual (evita marcar cada barra tras el quiebre).
    breakout = (close > level) & (close.shift(1) <= level.shift(1))

    # Para cada barra, verificar si se mantiene por encima de level (el nivel vigente
    # en el momento del quiebre) durante hold_above_bars barras consecutivas posteriores.
    above_level = close > level

    out = pd.DataFrame(index=df.index)
    out["level"] = level
    out["atr"] = atr
    out["breakout"] = breakout.astype(float)
    out["above_level"] = above_level.astype(float)
    return out


def generate_signals(df, break_bars, hold_above_bars, tp_atr_mult, atr_len):
    close = df["close"]
    high = df["high"]
    n = len(df)

    level = high.shift(1).rolling(break_bars, min_periods=break_bars).max()
    atr = _atr(df, atr_len)
    above_level = close > level
    breakout = (close > level) & (close.shift(1) <= level.shift(1))

    level_vals = level.values
    above_vals = above_level.values
    breakout_vals = breakout.values
    close_vals = close.values
    atr_vals = atr.values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_level = np.nan
    tp_price = np.nan

    for t in range(n):
        if in_position:
            # Salida: objetivo alcanzado o se perdió la aceptación por debajo del nivel.
            if close_vals[t] >= tp_price or close_vals[t] < entry_level:
                exits[t] = True
                in_position = False
                entry_price = np.nan
                entry_level = np.nan
                tp_price = np.nan
            continue

        # Buscar señal de quiebre confirmada hold_above_bars barras atrás,
        # cuyas barras posteriores (incluyendo la actual) cerraron todas por encima del nivel.
        # La barra de quiebre ocurrió en t - hold_above_bars; se confirma en t,
        # y la entrada se ejecuta en la apertura de la barra siguiente -> señal en t,
        # entries representa "entrar en la siguiente barra" vía el motor de backtest estándar
        # (entries en t se interpreta como entrada en apertura de t+1 o cierre de t según motor;
        # aquí usamos la convención close[t] confirmado -> señal en t).
        bk_idx = t - hold_above_bars
        if bk_idx < 0:
            continue
        if not breakout_vals[bk_idx]:
            continue
        if np.isnan(level_vals[bk_idx]) or np.isnan(atr_vals[t]):
            continue

        lvl_at_breakout = level_vals[bk_idx]

        # Verificar que las hold_above_bars barras posteriores al quiebre (bk_idx+1 .. t)
        # cerraron todas por encima del nivel vigente en el momento del quiebre.
        hold_ok = True
        for j in range(bk_idx + 1, t + 1):
            if np.isnan(close_vals[j]) or close_vals[j] <= lvl_at_breakout:
                hold_ok = False
                break
            if j != t and not above_vals[j]:
                hold_ok = False
                break

        # También exigimos que la propia barra de quiebre cerrara por encima del nivel.
        if hold_ok and close_vals[bk_idx] > lvl_at_breakout:
            entries[t] = True
            in_position = True
            entry_price = close_vals[t]
            entry_level = lvl_at_breakout
            tp_price = entry_price + tp_atr_mult * atr_vals[t]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s