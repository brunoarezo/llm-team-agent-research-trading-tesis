import pandas as pd
import numpy as np

PARAM_SPACE = {
    "buf": (0.0, 1.5, "float"),
    "na": (10, 60, "int"),
    "hold": (6, 30, "int"),
}


def _broker_hour(df):
    return df.index.hour


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def _compute_core(df, na):
    hour = _broker_hour(df)
    date = df.index.normalize() if hasattr(df.index, "normalize") else pd.Series(df.index).dt.normalize()

    high = df["high"]
    close = df["close"]

    tr = _true_range(df)
    atr = tr.rolling(window=na, min_periods=na).mean().shift(1)

    # Nivel: max(high de la barra 04:00, high de la barra 08:00) por fecha,
    # calculado y luego propagado hacia adelante solo dentro de la misma fecha,
    # sin usar datos de barras futuras respecto a la barra actual.
    is_04 = (hour == 4)
    is_08 = (hour == 8)

    high_04 = high.where(is_04)
    high_08 = high.where(is_08)

    df_date = pd.Series(date, index=df.index)

    # Para cada fecha, el nivel final (una vez cerrada la barra de 08:00) es
    # el maximo de high_04 y high_08 de esa fecha. Se construye por grupo de
    # fecha y se usa solo desde la barra de 12:00 en adelante (ffill dentro
    # del dia), lo que garantiza que ambas barras ya cerraron.
    level_component = pd.concat([high_04, high_08], axis=1).max(axis=1)
    level_by_date = level_component.groupby(df_date).transform(
        lambda s: s.ffill()
    )
    # Nivel solo valido (no NaN) desde que ambas barras 04 y 08 cerraron,
    # es decir desde la barra de 08:00 en adelante dentro de la fecha.
    nivel = level_by_date

    return nivel, atr, df_date, hour


def indicators(df, buf, na, hold):
    nivel, atr, df_date, hour = _compute_core(df, na)
    close = df["close"]

    threshold = nivel + buf * atr

    out = pd.DataFrame(index=df.index)
    out["nivel"] = nivel
    out["atr"] = atr
    out["threshold"] = threshold
    out["close"] = close
    out["hour"] = hour
    out["is_candidate"] = hour.isin([16, 20])
    out["breakout_raw"] = close > threshold

    return out


def generate_signals(df, buf, na, hold):
    nivel, atr, df_date, hour = _compute_core(df, na)
    close = df["close"]

    threshold = nivel + buf * atr

    is_candidate = hour.isin([16, 20])
    valid_level = nivel.notna() & atr.notna()

    breakout = is_candidate & valid_level & (close > threshold)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    date_arr = df_date.values
    breakout_arr = breakout.values
    close_arr = close.values
    nivel_arr = nivel.values
    hour_arr = hour.values

    in_position = False
    entry_idx = -1
    entry_level = np.nan
    last_date_entered = None

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            clock_exit = bars_held >= hold
            # invalidacion: close vuelve bajo el nivel de entrada,
            # solo evaluada en barras con hora != 00
            invalid_exit = False
            if hour_arr[i] != 0:
                if not np.isnan(entry_level) and close_arr[i] < entry_level:
                    invalid_exit = True

            do_exit = clock_exit or invalid_exit
            if do_exit:
                if hour_arr[i] != 0:
                    exits.iloc[i] = True
                    in_position = False
                    entry_idx = -1
                    entry_level = np.nan
                else:
                    # posponer a la siguiente barra operable
                    j = i + 1
                    while j < n and hour_arr[j] == 0:
                        j += 1
                    if j < n:
                        exits.iloc[j] = True
                    in_position = False
                    entry_idx = -1
                    entry_level = np.nan
            continue

        if not in_position:
            if breakout_arr[i]:
                current_date = date_arr[i]
                if last_date_entered is not None and current_date == last_date_entered:
                    continue
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_level = nivel_arr[i]
                last_date_entered = current_date

    return entries, exits