import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rng_len": (15, 80, "int"),
    "entry_pct": (0.55, 0.95, "float"),
    "exit_pct": (0.25, 0.65, "float"),
    "conf_len": (2, 12, "int"),
}


def indicators(df, rng_len, entry_pct, exit_pct, conf_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Rango de referencia usando solo barras ya cerradas (ventana móvil
    # hacia atrás, alineada a la derecha por defecto -> sin fuga de futuro).
    range_high = high.rolling(rng_len, min_periods=rng_len).max()
    range_low = low.rolling(rng_len, min_periods=rng_len).min()
    span = range_high - range_low

    # Posición relativa del cierre dentro del rango (0 = piso, 1 = techo).
    pos = (close - range_low) / span.replace(0.0, np.nan)

    # Confirmación de empuje: retorno de las últimas conf_len barras.
    conf_ret = close / close.shift(conf_len) - 1.0

    out = pd.DataFrame(index=df.index)
    out["range_high"] = range_high
    out["range_low"] = range_low
    out["pos"] = pos
    out["conf_ret"] = conf_ret
    out["entry_pct"] = entry_pct
    out["exit_pct"] = exit_pct
    return out


def generate_signals(df, rng_len, entry_pct, exit_pct, conf_len):
    ind = indicators(df, rng_len, entry_pct, exit_pct, conf_len)
    pos = ind["pos"]
    conf_ret = ind["conf_ret"]

    valid = pos.notna() & conf_ret.notna()

    entries = valid & (pos > entry_pct) & (conf_ret > 0.0)
    exits = valid & (pos < exit_pct)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits