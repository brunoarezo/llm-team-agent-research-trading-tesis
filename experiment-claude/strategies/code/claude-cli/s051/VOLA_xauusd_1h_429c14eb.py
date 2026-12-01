import pandas as pd
import numpy as np

PARAM_SPACE = {
    "v": (8, 40, "int"),
    "L": (240, 720, "int"),
    "q_entry": (5.0, 35.0, "float"),
    "q_exit": (45.0, 75.0, "float"),
    "atr_mult": (1.0, 3.0, "float"),
}


def indicators(df, v, L, q_entry, q_exit, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_ret = np.log(close / close.shift(1))

    # Volatilidad realizada: desviación típica de retornos log de las últimas v barras
    rv = log_ret.rolling(window=v, min_periods=v).std()

    # Percentil causal de RV dentro de su distribución de las últimas L barras
    def _pct_rank(x):
        last = x[-1]
        return (x <= last).sum() / len(x) * 100.0

    rv_percentile = rv.rolling(window=L, min_periods=L).apply(_pct_rank, raw=True)

    # Filtro de tendencia: media móvil de L/4 barras
    ma_period = max(5, L // 4)
    ma = close.rolling(window=ma_period, min_periods=ma_period).mean()

    # ATR(20) para el stop de precio
    atr_period = 20
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    out = pd.DataFrame(
        {
            "log_ret": log_ret,
            "rv": rv,
            "rv_percentile": rv_percentile,
            "ma": ma,
            "atr": atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, v, L, q_entry, q_exit, atr_mult):
    ind = indicators(df, v, L, q_entry, q_exit, atr_mult)

    close_vals = df["close"].values
    rv_pct_vals = ind["rv_percentile"].values
    ma_vals = ind["ma"].values
    atr_vals = ind["atr"].values

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Barras máximas en posición sin expansión, derivado de L (T≈48 cuando L≈480)
    T = max(10, L // 10)

    in_position = False
    bars_in_position = 0
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if not in_position:
            rv_p = rv_pct_vals[i]
            ma_v = ma_vals[i]
            cond_compression = not np.isnan(rv_p) and rv_p < q_entry
            cond_trend = not np.isnan(ma_v) and close_vals[i] > ma_v
            if cond_compression and cond_trend:
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
        else:
            bars_in_position += 1
            rv_p = rv_pct_vals[i]

            expansion_exit = not np.isnan(rv_p) and rv_p > q_exit
            time_exit = bars_in_position >= T
            stop_exit = (
                not np.isnan(entry_atr)
                and close_vals[i] < entry_price - atr_mult * entry_atr
            )

            if expansion_exit or time_exit or stop_exit:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0
                entry_price = np.nan
                entry_atr = np.nan

    return entries, exits