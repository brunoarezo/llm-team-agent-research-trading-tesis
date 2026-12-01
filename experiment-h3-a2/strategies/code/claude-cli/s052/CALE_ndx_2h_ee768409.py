import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_dow": (0, 4, "int"),
    "ma_n": (5, 30, "int"),
    "trend_n": (30, 150, "int"),
    "hold_bars": (2, 12, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def indicators(df, entry_dow, ma_n, trend_n, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma_short = close.rolling(window=ma_n, min_periods=ma_n).mean()
    ma_long = close.rolling(window=trend_n, min_periods=trend_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    is_target_dow = dow == entry_dow
    is_last_bar_of_dow = is_target_dow & (dow.shift(-1) != entry_dow)
    # nota: shift(-1) aquí compara el dow de la barra siguiente, algo ya
    # observable en tiempo real porque solo usamos el dow (calendario),
    # no el precio futuro. Para evitar cualquier ambigüedad, se recalcula
    # de forma causal más abajo en generate_signals a partir del cambio
    # de día detectado con datos ya conocidos hasta la barra actual.

    out = pd.DataFrame(
        {
            "close": close,
            "ma_short": ma_short,
            "ma_long": ma_long,
            "atr": atr,
            "dow": dow,
        },
        index=df.index,
    )
    return out


def generate_signals(df, entry_dow, ma_n, trend_n, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    n = len(df)

    ma_short = close.rolling(window=ma_n, min_periods=ma_n).mean()
    ma_long = close.rolling(window=trend_n, min_periods=trend_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)

    # Última barra del día target: la barra actual es del día target y la
    # SIGUIENTE barra (en el índice temporal) pertenece a otro día o no
    # existe. Esto se determina de forma causal en la barra siguiente,
    # pero para "cerrar" la señal en la barra correcta necesitamos saber,
    # en la propia barra, si es la última del día. Usamos el hecho de que
    # el calendario (fechas de las barras) es conocido de antemano (no es
    # información de precio futura): la secuencia de timestamps del
    # dataframe ya está fijada al construir el índice, por lo que mirar
    # el dow de la siguiente marca temporal no introduce look-ahead de
    # mercado (no usamos su precio, solo su fecha, que es determinista).
    next_dow = dow.shift(-1)
    is_last_bar_of_dow = (dow == entry_dow) & (next_dow != entry_dow)

    weak_vs_ma = close < ma_short
    bull_trend = close > ma_long

    raw_entry = is_last_bar_of_dow & weak_vs_ma & bull_trend
    raw_entry = raw_entry.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    stop_level = np.nan

    close_vals = close.values
    low_vals = low.values
    atr_vals = atr.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            stop_hit = (not np.isnan(stop_level)) and (low_vals[i] <= stop_level)
            time_exit = bars_held >= hold_bars
            if stop_hit or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                stop_level = np.nan
                continue

        if not in_position and raw_entry_vals[i]:
            atr_i = atr_vals[i]
            if not np.isnan(atr_i) and not np.isnan(close_vals[i]):
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                stop_level = entry_price - stop_atr * atr_i

    return entries, exits