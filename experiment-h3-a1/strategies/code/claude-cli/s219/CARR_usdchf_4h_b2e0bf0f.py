import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_media": (20, 200, "int"),
    "k_stop": (0.5, 4.0, "float"),
    "n_vol": (10, 60, "int"),
}


def _week_id(index):
    iso = index.isocalendar()
    return iso["year"].astype(str) + "-" + iso["week"].astype(str).str.zfill(2)


def indicators(df, n_media, k_stop, n_vol):
    close = df["close"]

    sma = close.rolling(window=n_media, min_periods=n_media).mean()

    ret = close.pct_change()
    vol = ret.rolling(window=n_vol, min_periods=n_vol).std()

    week = _week_id(df.index)
    is_first_bar = pd.Series(week != week.shift(1), index=df.index)
    is_first_bar.iloc[0] = True

    filtro_tendencia = close > sma

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["ret"] = ret
    out["vol"] = vol
    out["week_id"] = week
    out["is_first_bar_semana"] = is_first_bar
    out["filtro_tendencia"] = filtro_tendencia
    return out


def generate_signals(df, n_media, k_stop, n_vol):
    close = df["close"]
    n = len(df)

    ind = indicators(df, n_media, k_stop, n_vol)
    sma = ind["sma"]
    vol = ind["vol"]
    week = ind["week_id"]
    is_first_bar = ind["is_first_bar_semana"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_week = None
    stop_vol = np.nan

    close_vals = close.values
    sma_vals = sma.values
    vol_vals = vol.values
    week_vals = week.values
    first_bar_vals = is_first_bar.values

    for i in range(n):
        c = close_vals[i]
        w = week_vals[i]

        # Cierre por cambio de semana (antes de evaluar entrada de la barra actual)
        if in_position and w != entry_week:
            exits.iloc[i - 1] = True
            in_position = False
            entry_price = np.nan
            entry_week = None
            stop_vol = np.nan

        # Evaluar entrada solo en la primera barra cerrada de la semana
        if (not in_position) and first_bar_vals[i]:
            m = sma_vals[i]
            v = vol_vals[i]
            if not np.isnan(m) and not np.isnan(v) and c > m:
                entries.iloc[i] = True
                in_position = True
                entry_price = c
                entry_week = w
                stop_vol = v

        # Salida anticipada por stop de volatilidad (usando la barra actual ya cerrada)
        elif in_position:
            if not np.isnan(stop_vol) and stop_vol > 0 and not np.isnan(entry_price):
                acc_ret = (c / entry_price) - 1.0
                if acc_ret < -k_stop * stop_vol:
                    exits.iloc[i] = True
                    in_position = False
                    entry_price = np.nan
                    entry_week = None
                    stop_vol = np.nan

    # Cerrar posición abierta al final de la serie
    if in_position:
        exits.iloc[n - 1] = True

    return entries, exits