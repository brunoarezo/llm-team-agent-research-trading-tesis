import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N": (10, 60, "int"),          # sesiones/horas de historia para mediana horaria y ATR
    "v": (0.3, 0.9, "float"),      # umbral de volumen bajo respecto a la mediana horaria
    "r": (0.3, 1.5, "float"),      # umbral de magnitud de caída respecto al TR medio 1h
    "H": (3, 15, "int"),           # barras máximas en posición
    "stop_mult": (1.0, 4.0, "float"),  # stop en múltiplos del TR medio 1h
}


def indicators(df, N, v, r, H, stop_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    min_p = max(5, N // 4)

    # rango verdadero medio de 1h de las últimas N barras, sin incluir la barra actual
    atr_1h = tr.rolling(window=N, min_periods=min_p).mean().shift(1)

    # mediana del volumen de tics para la MISMA hora del día en las últimas N sesiones,
    # sin incluir la sesión actual (shift(1) dentro de cada grupo horario antes de rolling)
    hour = df.index.hour

    def _hourly_median(s):
        return s.shift(1).rolling(window=N, min_periods=min_p).median()

    vol_median_hourly = volume.groupby(hour).transform(_hourly_median)

    bar_return = close - open_
    vol_ratio = volume / vol_median_hourly
    return_ratio = bar_return.abs() / atr_1h

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr_1h": atr_1h,
            "vol_median_hourly": vol_median_hourly,
            "vol_ratio": vol_ratio,
            "bar_return": bar_return,
            "return_ratio": return_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, N, v, r, H, stop_mult):
    ind = indicators(df, N, v, r, H, stop_mult)

    volume = df["volume"]
    close = df["close"]
    low = df["low"]

    vol_median_hourly = ind["vol_median_hourly"]
    atr_1h = ind["atr_1h"]
    bar_return = ind["bar_return"]

    # caída con actividad anormalmente baja: no es información, es impacto de mercado
    low_volume = volume < (v * vol_median_hourly)
    big_drop = (bar_return < 0) & (bar_return.abs() > (r * atr_1h))
    raw_entry = (low_volume & big_drop).fillna(False)

    # normalización de la actividad: el volumen vuelve a superar la mediana horaria
    vol_normalized = (volume > vol_median_hourly).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    low_vals = low.values
    raw_entry_vals = raw_entry.values
    vol_norm_vals = vol_normalized.values
    atr_vals = atr_1h.values

    in_pos = False
    entry_price = np.nan
    entry_bar = -1
    atr_entry = np.nan

    for i in range(n):
        if not in_pos:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_pos = True
                entry_price = close_vals[i]
                entry_bar = i
                atr_entry = atr_vals[i]
        else:
            bars_held = i - entry_bar

            stop_hit = False
            if not np.isnan(atr_entry):
                stop_level = entry_price - stop_mult * atr_entry
                stop_hit = low_vals[i] <= stop_level

            time_exit = bars_held >= H

            if stop_hit or vol_norm_vals[i] or time_exit:
                exits.iloc[i] = True
                in_pos = False
                entry_price = np.nan
                entry_bar = -1
                atr_entry = np.nan

    return entries, exits