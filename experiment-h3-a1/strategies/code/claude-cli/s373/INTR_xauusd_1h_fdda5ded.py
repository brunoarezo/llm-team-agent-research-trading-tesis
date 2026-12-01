import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (6, 11, "int"),
    "hora_salida": (14, 20, "int"),
    "ventana_corta": (4, 20, "int"),
    "hold_max": (4, 24, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def indicators(df, hora_entrada, hora_salida, ventana_corta, hold_max, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    hour = df.index.hour
    dow = df.index.dayofweek

    hour_mask = pd.Series(hour == hora_entrada, index=df.index)

    # Serie con un valor por día, solo en la hora de entrada.
    sub = close.where(hour_mask).dropna()
    # Media móvil de los últimos `ventana_corta` cierres observados a esa hora,
    # desplazada 1 ocurrencia para no incluir el cierre del propio día.
    sub_mean = sub.rolling(window=ventana_corta, min_periods=ventana_corta).mean()
    sub_mean_shifted = sub_mean.shift(1)
    # Se propaga hacia adelante en el tiempo (nunca hacia atrás) sobre todo el índice.
    hour_mean = sub_mean_shifted.reindex(df.index, method="ffill")

    close_prev = close.shift(1)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["dow"] = dow
    out["close_prev"] = close_prev
    out["hour_mean"] = hour_mean
    out["atr14"] = atr14
    return out


def generate_signals(df, hora_entrada, hora_salida, ventana_corta, hold_max, stop_atr):
    ind = indicators(df, hora_entrada, hora_salida, ventana_corta, hold_max, stop_atr)

    is_entry_hour = ind["hour"] == hora_entrada
    is_entry_dow = ind["dow"].isin([0, 1])  # lunes=0, martes=1
    # Debilidad: el cierre de la barra ya cerrada está por debajo de la media
    # histórica de cierres en esa misma hora (comparaciones con NaN dan False).
    weakness = ind["close_prev"] < ind["hour_mean"]

    entries = (is_entry_hour & is_entry_dow & weakness)
    entries = entries.fillna(False).astype(bool)

    # Identificador de "tramo" desde la última entrada (se incrementa en la
    # propia barra de entrada).
    entry_group = entries.cumsum()
    position_in_df = pd.Series(np.arange(len(df)), index=df.index)
    bars_since_entry = position_in_df.groupby(entry_group).transform(lambda x: x - x.iloc[0])
    has_had_entry = entry_group > 0

    exit_hour_hit = (ind["hour"] == hora_salida) & has_had_entry
    exit_hold_hit = (bars_since_entry >= hold_max) & has_had_entry

    entry_price = df["close"].groupby(entry_group).transform("first")
    stop_level = entry_price - stop_atr * ind["atr14"]
    exit_stop_hit = (df["close"] < stop_level) & has_had_entry

    exits = (exit_hour_hit | exit_hold_hit | exit_stop_hit)
    exits = exits.fillna(False).astype(bool)

    return entries, exits