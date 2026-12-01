import numpy as np
import pandas as pd

# Hora de apertura de la sesión de contado de Londres, en UTC.
# Se fija como referencia estructural del mercado (no es un parámetro libre
# de optimización, sino una convención horaria del oro OTC/LBMA).
LONDON_OPEN_HOUR_UTC = 8

PARAM_SPACE = {
    "pos_min": (0.5, 0.9, "float"),
    "range_mult": (0.8, 2.5, "float"),
    "ma_n": (10, 100, "int"),
    "hold_bars": (2, 12, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def _atr14(df):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(14, min_periods=14).mean()


def indicators(df, pos_min, range_mult, ma_n, hold_bars, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    bar_range = high - low

    # Posición del cierre dentro de su propio rango (tercio superior si > 2/3).
    safe_range = bar_range.where(bar_range > 0)
    range_pos = (close - low) / safe_range

    # Mediana causal del rango de las últimas 20 barras de la MISMA hora del
    # día (excluyendo la barra actual vía shift(1) dentro de cada grupo).
    hour_of_day = df.index.hour
    median_range_20 = bar_range.groupby(hour_of_day).transform(
        lambda s: s.shift(1).rolling(20, min_periods=20).median()
    )

    ma_close = close.rolling(ma_n, min_periods=ma_n).mean()
    atr14 = _atr14(df)

    is_london_hour = (hour_of_day == LONDON_OPEN_HOUR_UTC).astype(int)

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["range_pos"] = range_pos
    out["median_range_20"] = median_range_20
    out["range_margin"] = bar_range - range_mult * median_range_20
    out["ma_close"] = ma_close
    out["trend_margin"] = close - ma_close
    out["atr14"] = atr14
    out["pos_margin"] = range_pos - pos_min
    out["stop_level"] = close - stop_atr * atr14
    out["is_london_hour"] = is_london_hour
    # hold_bars no genera una serie continua propia (es un conteo de barras
    # de tenencia usado solo en la salida por tiempo); se declara para
    # respetar la firma común de parámetros.
    out["hold_bars_param"] = float(hold_bars)

    return out


def generate_signals(df, pos_min, range_mult, ma_n, hold_bars, stop_atr):
    ind = indicators(df, pos_min, range_mult, ma_n, hold_bars, stop_atr)

    hour_of_day = df.index.hour
    is_london_hour = hour_of_day == LONDON_OPEN_HOUR_UTC

    range_pos = ind["range_pos"]
    bar_range = ind["bar_range"]
    median_range_20 = ind["median_range_20"]
    ma_close = ind["ma_close"]
    atr14 = ind["atr14"]

    cond1 = range_pos > pos_min
    cond2 = bar_range > (range_mult * median_range_20)
    cond3 = df["close"] > ma_close

    valid = (
        range_pos.notna()
        & median_range_20.notna()
        & ma_close.notna()
        & atr14.notna()
    )

    setup = is_london_hour & cond1 & cond2 & cond3 & valid
    setup = setup.fillna(False).astype(bool)

    # La entrada ocurre al abrir la barra SIGUIENTE a la barra de la señal.
    entry_candidate = setup.shift(1).fillna(False).astype(bool)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    open_vals = df["open"].to_numpy()
    close_vals = df["close"].to_numpy()
    atr_vals = atr14.to_numpy()
    cand_vals = entry_candidate.to_numpy()

    in_position = False
    entry_pos = -1
    stop_price = np.nan

    for i in range(n):
        if in_position:
            bars_since_entry = i - entry_pos
            exit_by_time = bars_since_entry >= hold_bars
            exit_by_stop = close_vals[i] < stop_price
            if exit_by_time or exit_by_stop:
                exits.iloc[i] = True
                in_position = False
                entry_pos = -1
                stop_price = np.nan
            # Una sola posición viva a la vez: no se evalúan nuevas entradas
            # en la misma barra en la que se sigue (o se acaba de) sostener
            # una posición.
            continue

        if cand_vals[i] and i - 1 >= 0:
            atr_at_signal = atr_vals[i - 1]
            if not np.isnan(atr_at_signal):
                entries.iloc[i] = True
                in_position = True
                entry_pos = i
                entry_price = open_vals[i]
                stop_price = entry_price - stop_atr * atr_at_signal

    return entries, exits