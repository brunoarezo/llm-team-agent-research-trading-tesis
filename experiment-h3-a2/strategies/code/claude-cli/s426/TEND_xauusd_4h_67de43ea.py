import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sign_n": (20, 120, "int"),
    "p_entry": (0.52, 0.65, "float"),
    "p_exit": (0.42, 0.54, "float"),
    "vol_n": (20, 80, "int"),
    "vol_lookback": (250, 1000, "int"),
}

# Margen fijo de histéresis en la compuerta de salida por volatilidad:
# rv_t debe superar med_t * VOL_SALIDA_K para disparar la salida por régimen.
VOL_SALIDA_K = 1.2


def indicators(df, sign_n, p_entry, p_exit, vol_n, vol_lookback):
    close = df["close"]
    r = np.log(close / close.shift(1))

    # Conteo de signos: fracción de barras positivas en la ventana sign_n.
    signo_pos = (r > 0).astype(float)
    frac = signo_pos.rolling(window=sign_n, min_periods=sign_n).mean()

    # Volatilidad realizada y su mediana rodante (régimen).
    rv = r.rolling(window=vol_n, min_periods=vol_n).std()
    med_rv = rv.rolling(window=vol_lookback, min_periods=vol_lookback).median()

    out = pd.DataFrame(index=df.index)
    out["r"] = r
    out["frac"] = frac
    out["rv"] = rv
    out["med_rv"] = med_rv
    out["p_entry"] = p_entry
    out["p_exit"] = p_exit
    return out


def generate_signals(df, sign_n, p_entry, p_exit, vol_n, vol_lookback):
    ind = indicators(df, sign_n, p_entry, p_exit, vol_n, vol_lookback)
    frac = ind["frac"]
    rv = ind["rv"]
    med_rv = ind["med_rv"]

    valid = frac.notna() & rv.notna() & med_rv.notna()

    cond_entrada = (frac > p_entry) & (rv < med_rv) & valid
    cond_salida = ((frac < p_exit) | (rv > med_rv * VOL_SALIDA_K)) & valid

    entries = cond_entrada & ~cond_salida
    exits = cond_salida

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits