import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "mom_n": (10, 100, "int"),
    "vol_n": (20, 150, "int"),
    "trend_n": (20, 200, "int"),
    "entry_z": (0.2, 1.2, "float"),
    "exit_z": (-0.6, 0.1, "float"),
}


def indicators(df, mom_n, vol_n, trend_n, entry_z, exit_z):
    close = df["close"]

    log_close = np.log(close)

    # Rendimiento logarítmico acumulado sobre la ventana de momento
    r = log_close - log_close.shift(mom_n)

    # Rendimientos log de 1 barra, usados para estimar volatilidad realizada
    r1 = log_close.diff(1)

    # Volatilidad realizada (desv. típica de r1) escalada a la ventana mom_n
    sigma_1bar = r1.rolling(window=vol_n, min_periods=vol_n).std()
    sigma = sigma_1bar * math.sqrt(mom_n)

    # Momento normalizado por volatilidad realizada
    z = r / sigma
    z = z.replace([np.inf, -np.inf], np.nan)

    # Media móvil de nivel para confirmar tendencia
    trend_ma = close.rolling(window=trend_n, min_periods=trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["r"] = r
    out["sigma"] = sigma
    out["z"] = z
    out["trend_ma"] = trend_ma
    out["close_above_trend"] = close > trend_ma
    return out


def generate_signals(df, mom_n, vol_n, trend_n, entry_z, exit_z):
    ind = indicators(df, mom_n, vol_n, trend_n, entry_z, exit_z)
    close = df["close"]

    z = ind["z"]
    trend_ma = ind["trend_ma"]

    valid = z.notna() & trend_ma.notna()

    long_condition = (z > entry_z) & (close > trend_ma) & valid
    exit_condition = ((z < exit_z) | (close < trend_ma)) & valid

    entries = long_condition.fillna(False)
    exits = exit_condition.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits