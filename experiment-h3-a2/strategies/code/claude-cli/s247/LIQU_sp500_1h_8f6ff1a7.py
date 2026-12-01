import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (10, 100, "int"),     # ventana de la media móvil que define la tendencia alcista
    "pct_thr": (0.05, 0.35, "float"),  # percentil de volumen (últimas 100 barras) por debajo del cual se considera "actividad seca"
    "pull_n": (3, 25, "int"),        # nº de barras atrás para medir el retroceso de precio y el máximo a reconquistar
    "hold_max": (5, 80, "int"),      # nº máximo de barras que se mantiene la posición abierta
}


def indicators(df, trend_n, pct_thr, pull_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # tendencia alcista: media móvil simple del cierre (solo pasado + barra actual)
    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()

    # umbral de "actividad seca": percentil pct_thr del volumen de las últimas 100 barras
    vol_threshold = volume.rolling(100, min_periods=100).quantile(pct_thr)

    # cierre de hace pull_n barras, para medir el retroceso simultáneo
    close_pull_ago = close.shift(pull_n)

    # posición del cierre dentro del rango de su propia barra (0 = mínimo, 1 = máximo)
    rng = (high - low).replace(0, np.nan)
    range_pos = (close - low) / rng

    # máximo de las pull_n barras previas a la barra actual (excluye la barra actual)
    high_max_pull = high.rolling(pull_n, min_periods=pull_n).max().shift(1)

    out = pd.DataFrame(
        {
            "sma_trend": sma_trend,
            "vol_threshold": vol_threshold,
            "close_pull_ago": close_pull_ago,
            "range_pos": range_pos,
            "high_max_pull": high_max_pull,
        },
        index=df.index,
    )
    return out


def generate_signals(df, trend_n, pct_thr, pull_n, hold_max):
    ind = indicators(df, trend_n, pct_thr, pull_n, hold_max)
    close = df["close"]
    volume = df["volume"]

    # condiciones evaluadas sobre la barra cerrada t
    cond_trend = close > ind["sma_trend"]
    cond_low_vol = volume < ind["vol_threshold"]
    cond_pullback = close < ind["close_pull_ago"]
    cond_lower_third = ind["range_pos"] < 0.34

    raw_entry = (cond_trend & cond_low_vol & cond_pullback & cond_lower_third).fillna(False)

    # la señal detectada en la barra cerrada t se ejecuta en la apertura de t+1
    entry_signal = raw_entry.shift(1).fillna(False)

    n = len(df)
    close_vals = close.values
    sma_vals = ind["sma_trend"].values
    high_max_pull_vals = ind["high_max_pull"].values
    entry_signal_vals = entry_signal.values

    final_entries = np.zeros(n, dtype=bool)
    final_exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    exit_level = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            price = close_vals[i]
            sma = sma_vals[i]

            cond_target = (not np.isnan(exit_level)) and price > exit_level  # reposición de liquidez
            cond_hold = bars_held >= hold_max                                # tiempo máximo agotado
            cond_trend_break = (not np.isnan(sma)) and price < sma           # tendencia rota

            if cond_target or cond_hold or cond_trend_break:
                final_exits[i] = True
                in_position = False
                bars_held = 0
                exit_level = np.nan

        if (not in_position) and entry_signal_vals[i]:
            in_position = True
            bars_held = 0
            exit_level = high_max_pull_vals[i]
            final_entries[i] = True

    entries = pd.Series(final_entries, index=df.index)
    exits = pd.Series(final_exits, index=df.index)

    return entries, exits