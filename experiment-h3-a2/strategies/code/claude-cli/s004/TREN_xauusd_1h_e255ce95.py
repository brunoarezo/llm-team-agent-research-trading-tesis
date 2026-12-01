import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_len": (5, 30, "int"),
    "slow_len": (20, 80, "int"),
    "vol_adj_thr": (0.1, 3.0, "float"),
    "stop_atr": (1.0, 5.0, "float"),
}


def indicators(df, fast_len, slow_len, vol_adj_thr, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    fast_ma = close.rolling(fast_len).mean()
    slow_ma = close.rolling(slow_len).mean()

    # Retorno acumulado sobre la ventana lenta
    cum_ret = close / close.shift(slow_len) - 1.0

    # Volatilidad realizada (desviación estándar de retornos simples) sobre la misma ventana
    ret1 = close.pct_change()
    realized_vol = ret1.rolling(slow_len).std()

    # Momentum ajustado por volatilidad (evita división por cero)
    vol_adj_mom = cum_ret / realized_vol.replace(0.0, np.nan)

    # ATR de 14 barras (siempre fijo, no es parámetro libre)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    out = pd.DataFrame(
        {
            "fast_ma": fast_ma,
            "slow_ma": slow_ma,
            "cum_ret": cum_ret,
            "realized_vol": realized_vol,
            "vol_adj_mom": vol_adj_mom,
            "atr14": atr14,
        },
        index=df.index,
    )
    return out


def generate_signals(df, fast_len, slow_len, vol_adj_thr, stop_atr):
    close = df["close"]
    ind = indicators(df, fast_len, slow_len, vol_adj_thr, stop_atr)

    fast_ma = ind["fast_ma"]
    slow_ma = ind["slow_ma"]
    vol_adj_mom = ind["vol_adj_mom"]
    atr14 = ind["atr14"]

    # --- Entrada ---
    entries = (
        (close > fast_ma)
        & (close > slow_ma)
        & (fast_ma > slow_ma)
        & (vol_adj_mom > vol_adj_thr)
    )
    entries = entries.fillna(False)

    # --- Salida por señal ---
    exit_signal = (close < fast_ma) | (vol_adj_mom < 0.0)
    exit_signal = exit_signal.fillna(False)

    # --- Stop de protección: se calcula el nivel en el momento de cada entrada
    # y se mantiene fijo mientras dura la posición hasta que se toca o hay salida por señal ---
    n = len(df)
    entries_arr = entries.to_numpy()
    exit_signal_arr = exit_signal.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr14.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)
    in_position = False
    stop_level = np.nan

    for i in range(n):
        if in_position:
            hit_stop = (not np.isnan(stop_level)) and (close_arr[i] < stop_level)
            if exit_signal_arr[i] or hit_stop:
                exits_arr[i] = True
                in_position = False
                stop_level = np.nan
                continue
        if (not in_position) and entries_arr[i]:
            in_position = True
            atr_val = atr_arr[i]
            if np.isnan(atr_val):
                stop_level = np.nan
            else:
                stop_level = close_arr[i] - stop_atr * atr_val

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits