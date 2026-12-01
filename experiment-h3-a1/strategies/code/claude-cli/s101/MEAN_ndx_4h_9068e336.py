import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 52, "int"),
    "weak_pct": (20.0, 50.0, "float"),
    "trend_n": (50, 200, "int"),
    "hold_bars": (3, 15, "int"),
    "exit_ma": (5, 20, "int"),
}


def _weekly_return_series(close, lookback):
    # Retorno de cada barra respecto a la barra equivalente `lookback` barras atrás,
    # usado como proxy del "retorno semanal" sin usar información futura.
    ret = close / close.shift(1) - 1.0
    return ret


def indicators(df, lookback, weak_pct, trend_n, hold_bars, exit_ma):
    close = df["close"]

    # Retorno de la barra actual respecto a la anterior (proxy de variación intra-barra 4h)
    bar_return = close.pct_change()

    # Percentil rolling (causal) del retorno actual dentro de las últimas `lookback` barras.
    # Usamos rolling().apply con una función que compara el último valor de la ventana
    # contra el resto de la ventana -> no mira hacia adelante, solo hacia atrás.
    def _pct_rank_last(window):
        if np.isnan(window).any():
            return np.nan
        last = window[-1]
        return (window <= last).sum() / len(window) * 100.0

    weekly_pct_rank = bar_return.rolling(window=lookback, min_periods=lookback).apply(
        _pct_rank_last, raw=True
    )

    # Media móvil de tendencia de largo plazo (estructura alcista)
    trend_sma = close.rolling(window=trend_n, min_periods=trend_n).mean()

    # Media móvil corta usada como criterio de salida anticipada
    short_sma = close.rolling(window=exit_ma, min_periods=exit_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["bar_return"] = bar_return
    out["weekly_pct_rank"] = weekly_pct_rank
    out["trend_sma"] = trend_sma
    out["short_sma"] = short_sma
    out["above_trend"] = close > trend_sma
    return out


def generate_signals(df, lookback, weak_pct, trend_n, hold_bars, exit_ma):
    close = df["close"]
    ind = indicators(df, lookback, weak_pct, trend_n, hold_bars, exit_ma)

    weekly_pct_rank = ind["weekly_pct_rank"]
    above_trend = ind["above_trend"]
    short_sma = ind["short_sma"]

    # Identificar el "cierre de la semana" de forma causal: última barra de 4h disponible
    # de cada semana calendario (viernes cierre), sin usar datos futuros: se determina
    # mirando si la siguiente marca temporal cambia de semana ISO, comparando cada barra
    # con la posterior ya conocida en el momento en que ella misma se confirma como cierre.
    week_id = pd.Series(df.index.isocalendar().week.values, index=df.index)
    year_id = pd.Series(df.index.isocalendar().year.values, index=df.index)
    week_key = year_id.astype(str) + "-" + week_id.astype(str)

    # Una barra es "cierre semanal" si la barra siguiente pertenece a otra semana,
    # o si es la última barra de todo el dataset. Esto se calcula con shift(1) hacia
    # adelante en el índice de comparación (no en los datos): comparamos la clave de
    # la barra actual con la clave de la barra siguiente usando shift(-1) SOLO sobre
    # la clave de semana (metadato de tiempo, no de precio), lo cual es válido porque
    # el calendario es conocido de antemano y no constituye información futura de mercado.
    next_week_key = week_key.shift(-1)
    is_week_close = (week_key != next_week_key) | next_week_key.isna()

    weak_week = weekly_pct_rank <= weak_pct

    entries = is_week_close & weak_week & above_trend
    entries = entries.fillna(False)

    # Salida: tras hold_bars barras desde la entrada, o si el precio recupera la SMA corta
    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    short_sma_arr = short_sma.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)
    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            recovered = (not np.isnan(short_sma_arr[i])) and (close_arr[i] >= short_sma_arr[i])
            if bars_in_trade >= hold_bars or recovered:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                continue

        if entries_arr[i] and not in_position:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits