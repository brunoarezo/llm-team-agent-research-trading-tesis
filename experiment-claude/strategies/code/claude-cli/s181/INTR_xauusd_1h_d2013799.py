import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_atr": (5, 30, "int"),
    "pct_vol_max": (0.2, 0.9, "float"),
    "n_estructura": (5, 60, "int"),
    "hold_bars": (4, 48, "int"),
    "stop_atr": (0.5, 5.0, "float"),
}

# Barra de 1h (índice en UTC) cuyo cierre cubre la ventana de tarde de Londres
# (fixing PM del oro). No es un parámetro libre: es una característica fija
# del mercado, no un valor a optimizar.
HORA_ENTRADA_UTC = 16


def indicators(df, ventana_atr, pct_vol_max, n_estructura, hold_bars, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = true_range.rolling(window=ventana_atr, min_periods=ventana_atr).mean()

    # Ventana sobre la que se construye la distribución propia del ATR.
    # Ligada a ventana_atr (no es un parámetro adicional): a mayor ventana_atr,
    # más historia se usa para juzgar si el ATR actual es "bajo".
    lookback = max(ventana_atr * 10, 50)
    min_periods_pct = max(ventana_atr, 20)

    def _rank_last(x):
        # Fracción de observaciones del propio ATR (dentro de la ventana)
        # que quedan por debajo del valor más reciente. Solo usa datos
        # pasados y el dato actual, nunca futuros.
        last = x[-1]
        if np.isnan(last):
            return np.nan
        valid = x[~np.isnan(x)]
        if len(valid) == 0:
            return np.nan
        return (valid < last).sum() / len(valid)

    atr_percentile = atr.rolling(window=lookback, min_periods=min_periods_pct).apply(
        _rank_last, raw=True
    )

    # Mínimo de las últimas n_estructura barras cerradas (incluye la barra
    # actual, que ya está cerrada en el momento de evaluar la señal).
    structural_low = low.rolling(window=n_estructura, min_periods=n_estructura).min()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["atr_percentile"] = atr_percentile
    out["structural_low"] = structural_low
    return out


def generate_signals(df, ventana_atr, pct_vol_max, n_estructura, hold_bars, stop_atr):
    ind = indicators(df, ventana_atr, pct_vol_max, n_estructura, hold_bars, stop_atr)
    atr = ind["atr"]
    atr_percentile = ind["atr_percentile"]
    structural_low = ind["structural_low"]
    close = df["close"]

    hora_ok = df.index.hour == HORA_ENTRADA_UTC
    vol_ok = atr_percentile <= pct_vol_max
    estructura_ok = close > structural_low

    entry_signal = pd.Series(hora_ok, index=df.index) & vol_ok.fillna(False) & estructura_ok.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_atr_val = np.nan
    bars_held = 0

    close_vals = close.values
    atr_vals = atr.values
    signal_vals = entry_signal.values

    for i in range(n):
        exited_this_bar = False
        if in_position:
            bars_held += 1
            stop_level = entry_price - stop_atr * entry_atr_val
            if close_vals[i] < stop_level or bars_held >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                exited_this_bar = True

        if (not in_position) and (not exited_this_bar) and signal_vals[i]:
            entries.iloc[i] = True
            in_position = True
            bars_held = 0
            entry_price = close_vals[i]
            entry_atr_val = atr_vals[i]

    return entries, exits