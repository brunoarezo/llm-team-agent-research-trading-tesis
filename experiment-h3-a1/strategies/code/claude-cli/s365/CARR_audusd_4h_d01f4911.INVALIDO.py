import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_larga": (30, 120, "int"),
    "n_corta": (5, 20, "int"),
    "pend_bars": (3, 15, "int"),
    "prof_max": (0.03, 0.12, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, n_larga, n_corta, pend_bars, prof_max, hold_max):
    close = df["close"]

    ma_larga = close.rolling(n_larga, min_periods=n_larga).mean()
    ma_larga_prev = ma_larga.shift(pend_bars)
    ma_larga_slope = ma_larga - ma_larga_prev

    sma_corta = close.rolling(n_corta, min_periods=n_corta).mean()

    # Máximo móvil causal de los últimos n_larga cierres (incluye la barra actual)
    rolling_max = close.rolling(n_larga, min_periods=n_larga).max()
    drawdown = (rolling_max - close) / rolling_max

    out = pd.DataFrame(index=df.index)
    out["ma_larga"] = ma_larga
    out["ma_larga_slope"] = ma_larga_slope
    out["sma_corta"] = sma_corta
    out["rolling_max"] = rolling_max
    out["drawdown"] = drawdown
    return out


def generate_signals(df, n_larga, n_corta, pend_bars, prof_max, hold_max):
    close = df["close"]
    ind = indicators(df, n_larga, n_corta, pend_bars, prof_max, hold_max)

    ma_larga = ind["ma_larga"]
    ma_larga_slope = ind["ma_larga_slope"]
    sma_corta = ind["sma_corta"]
    drawdown = ind["drawdown"]

    # Límite inferior del retroceso: una fracción modesta del límite superior,
    # para exigir un retroceso "real" sin bloquear nunca la señal.
    prof_min = prof_max * 0.2

    tendencia_intacta = (close > ma_larga) & (ma_larga_slope > 0)
    retroceso = (close < sma_corta) & (drawdown >= prof_min) & (drawdown <= prof_max)
    primer_rebote = close > close.shift(1)

    entry_signal_raw = (tendencia_intacta & retroceso & primer_rebote).fillna(False)

    valid = ma_larga.notna() & sma_corta.notna() & drawdown.notna()
    entry_signal_raw = entry_signal_raw & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    ma_larga_vals = ma_larga.values
    sma_corta_vals = sma_corta.values
    entry_raw_vals = entry_signal_raw.values

    in_position = False
    entry_price = np.nan
    entry_bar = 0

    for i in range(n):
        if not in_position:
            if entry_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_bar = i
        else:
            bars_held = i - entry_bar
            c = close_vals[i]
            ml = ma_larga_vals[i]
            sc = sma_corta_vals[i]

            cond_recuperada = (not np.isnan(sc)) and (c > sc) and (c > entry_price)
            cond_tendencia_rota = (not np.isnan(ml)) and (c < ml)
            cond_tiempo = bars_held >= hold_max

            if cond_recuperada or cond_tendencia_rota or cond_tiempo:
                exits.iloc[i] = True
                in_position = False

    return entries, exits