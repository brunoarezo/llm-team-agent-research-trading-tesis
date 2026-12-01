import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_inicio_asia": (0, 12, "int"),
    "hora_entrada": (3, 15, "int"),
    "hora_salida": (12, 23, "int"),
    "sma_regimen": (20, 200, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def indicators(df, hora_inicio_asia, hora_entrada, hora_salida, sma_regimen, stop_atr):
    atr_n = 14  # fijo: no es un parámetro libre, solo suaviza el rango verdadero

    close = df["close"]
    high = df["high"]
    low = df["low"]
    hour = pd.Series(df.index.hour, index=df.index)

    sma_window = int(sma_regimen)
    sma = close.rolling(window=sma_window, min_periods=sma_window).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    # Ancla del cierre de la sesión asiática: el último cierre observado en la
    # barra de la hora `hora_inicio_asia`, propagado hacia adelante SOLO con
    # información pasada (ffill es causal: nunca usa un valor futuro).
    is_asia_start = hour == int(hora_inicio_asia)
    asia_anchor = close.where(is_asia_start).ffill()
    cum_ret_asia = close / asia_anchor - 1.0

    out = pd.DataFrame(
        {
            "sma": sma,
            "atr": atr,
            "cum_ret_asia": cum_ret_asia,
            "hour": hour.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_inicio_asia, hora_entrada, hora_salida, sma_regimen, stop_atr):
    ind = indicators(df, hora_inicio_asia, hora_entrada, hora_salida, sma_regimen, stop_atr)

    close = df["close"].to_numpy()
    atr = ind["atr"].to_numpy()
    sma = ind["sma"].to_numpy()
    cum_ret_asia = ind["cum_ret_asia"].to_numpy()
    hour = ind["hour"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_hour = int(hora_entrada)
    exit_hour = int(hora_salida)

    valid = ~np.isnan(sma) & ~np.isnan(cum_ret_asia)
    raw_entry_cond = (hour == entry_hour) & (cum_ret_asia < 0.0) & (close > sma) & valid

    in_position = False
    entry_price = np.nan

    for i in range(n):
        if in_position:
            if not np.isnan(atr[i]):
                stop_level = entry_price - stop_atr * atr[i]
                stop_exit = close[i] < stop_level
            else:
                stop_exit = False
            time_exit = hour[i] == exit_hour

            if time_exit or stop_exit:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                continue  # no reabrir en la misma barra en que se cierra

        if (not in_position) and raw_entry_cond[i]:
            entries[i] = True
            in_position = True
            entry_price = close[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s