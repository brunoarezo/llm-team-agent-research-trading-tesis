import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_dias": (20, 120, "int"),
    "z": (0.3, 2.0, "float"),
    "h_barras": (3, 16, "int"),
    "g_stop": (1.0, 6.0, "float"),
}


def indicators(df, n_dias, z, h_barras, g_stop):
    close = df["close"]
    hour = df.index.hour

    log_close = np.log(close)

    # Desplazamiento de las dos últimas horas del contado: close(20:00-21:00) - close(18:00-19:00).
    # shift(1) = barra anterior (hora 20), shift(3) = tres barras atrás (hora 18). Ambas ya cerradas.
    d_raw = log_close.shift(1) - log_close.shift(3)

    mask21 = hour == 21
    d_desplazamiento = d_raw.where(mask21)

    # Volatilidad de referencia: desviación típica de los desplazamientos diarios de las últimas
    # n_dias observaciones, usando solo días anteriores al actual (shift(1) sobre la serie diaria).
    d_daily = d_desplazamiento.dropna()
    min_per = max(10, n_dias // 3)
    s_daily = d_daily.rolling(n_dias, min_periods=min_per).std().shift(1)
    s_volatilidad = s_daily.reindex(df.index)

    umbral = -z * s_volatilidad

    # Nivel previo al desplazamiento de cierre (close de la barra 18:00-19:00), anclado en la fila
    # de la barra de entrada (hora 21).
    anchor_price = close.shift(3).where(mask21)

    # Volatilidad horaria reciente (causal) usada para dimensionar el stop.
    ret_1h = log_close.diff()
    hourly_vol = ret_1h.rolling(100, min_periods=30).std()

    out = pd.DataFrame(
        {
            "d_desplazamiento": d_desplazamiento,
            "s_volatilidad": s_volatilidad,
            "umbral": umbral,
            "anchor_price": anchor_price,
            "hourly_vol": hourly_vol,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_dias, z, h_barras, g_stop):
    ind = indicators(df, n_dias, z, h_barras, g_stop)

    hour = df.index.hour
    mask21 = hour == 21

    raw_entry = (
        mask21
        & ind["d_desplazamiento"].notna()
        & ind["s_volatilidad"].notna()
        & (ind["d_desplazamiento"] < ind["umbral"])
    )

    close = df["close"].to_numpy()
    anchor = ind["anchor_price"].to_numpy()
    hvol = ind["hourly_vol"].to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    stop_price = np.nan
    target_price = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i] and not math.isnan(anchor[i]) and not math.isnan(hvol[i]):
                in_position = True
                entry_idx = i
                entry_price = close[i]
                stop_price = entry_price * math.exp(-g_stop * hvol[i])
                target_price = anchor[i]
                entries[i] = True
        else:
            bars_held = i - entry_idx
            price_i = close[i]

            hit_time = bars_held >= h_barras
            hit_target = price_i >= target_price
            hit_stop = price_i <= stop_price

            if hit_time or hit_target or hit_stop:
                exits[i] = True
                in_position = False
                entry_idx = -1
                stop_price = np.nan
                target_price = np.nan

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s