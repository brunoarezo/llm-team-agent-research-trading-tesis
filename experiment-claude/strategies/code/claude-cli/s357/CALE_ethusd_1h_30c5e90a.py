import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_len": (5, 40, "int"),         # ventana de volatilidad realizada
    "vol_pct": (0.2, 0.8, "float"),    # percentil de corte (semana "no estresada")
    "trend_len": (10, 100, "int"),     # longitud de la SMA de estructura
    "hold_max": (24, 240, "int"),      # máximo de barras en posición si no aparece lunes
    "friday_hour": (14, 23, "int"),    # hora (0-23) de la barra del viernes usada como entrada
}

# Ventana fija (no optimizable) para medir la línea base de volatilidad.
_VOL_LOOKBACK = 500


def indicators(df, vol_len, vol_pct, trend_len, hold_max, friday_hour):
    close = df["close"]

    returns = close.pct_change()
    realized_vol = returns.rolling(vol_len).std()

    min_p = max(vol_len * 2, 10)
    vol_threshold = realized_vol.rolling(
        _VOL_LOOKBACK, min_periods=min_p
    ).quantile(vol_pct)

    sma_trend = close.rolling(trend_len).mean()

    out = pd.DataFrame(
        {
            "returns": returns,
            "realized_vol": realized_vol,
            "vol_threshold": vol_threshold,
            "sma_trend": sma_trend,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_len, vol_pct, trend_len, hold_max, friday_hour):
    ind = indicators(df, vol_len, vol_pct, trend_len, hold_max, friday_hour)
    close = df["close"]

    dayofweek = df.index.dayofweek  # 0=lunes, 4=viernes
    hour = df.index.hour

    is_friday = pd.Series(dayofweek == 4, index=df.index)
    is_entry_hour = pd.Series(hour == friday_hour, index=df.index)
    is_monday = pd.Series(dayofweek == 0, index=df.index)

    is_not_stressed = ind["realized_vol"] < ind["vol_threshold"]
    is_uptrend = close > ind["sma_trend"]

    entries = is_friday & is_entry_hour & is_not_stressed & is_uptrend
    entries = entries.fillna(False)

    # Barras transcurridas desde la última entrada, usando solo información pasada
    n = len(df)
    positions = np.arange(n)
    last_entry_pos = pd.Series(
        np.where(entries.values, positions, np.nan), index=df.index
    ).ffill()

    bars_since_entry = positions - last_entry_pos.values
    has_entry_before = ~np.isnan(last_entry_pos.values)
    hold_exceeded = has_entry_before & (bars_since_entry >= hold_max)

    exits = (is_monday.values | hold_exceeded)
    exits = pd.Series(exits, index=df.index) & pd.Series(has_entry_before, index=df.index)

    return entries, exits