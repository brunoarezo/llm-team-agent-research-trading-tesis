import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "ma_n": (20, 200, "int"),
    "vol_n": (10, 100, "int"),
    "z_thr": (1.0, 3.0, "float"),
    "stop_z": (2.5, 6.0, "float"),
}


def indicators(df_a, df_b, ma_n, vol_n, z_thr, stop_z):
    # df_a = eurusd, df_b = usdchf
    p1 = np.log(df_a["close"])
    p2 = np.log(df_b["close"])

    # Al sumar los log-precios, el dólar común se cancela y queda
    # el eje sintético EUR/CHF (largo eurusd + corto usdchf).
    s = p1 + p2

    s_mean = s.rolling(ma_n).mean()
    r = s - s_mean

    s_diff = s.diff()
    vol_r = s_diff.rolling(vol_n).std()

    denom = vol_r * math.sqrt(ma_n)
    denom = denom.replace(0.0, np.nan)
    z = r / denom

    r_diff = r.diff()

    out = pd.DataFrame(
        {
            "p1": p1,
            "p2": p2,
            "s": s,
            "s_mean": s_mean,
            "r": r,
            "vol_r": vol_r,
            "z": z,
            "r_diff": r_diff,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ma_n, vol_n, z_thr, stop_z):
    ind = indicators(df_a, df_b, ma_n, vol_n, z_thr, stop_z)

    # Desplazamos una barra: la decisión en t se toma con datos cerrados en t-1.
    z_s = ind["z"].shift(1)
    r_diff_s = ind["r_diff"].shift(1)

    z_s = z_s.fillna(0.0)
    r_diff_s = r_diff_s.fillna(0.0)

    # Spread BARATO -> largo eurusd / corto usdchf: dislocación negativa
    # extrema pero ya dejando de ampliarse (giro confirmado), y todavía
    # dentro del stop (si ya rompió el stop no es reversión, es ruptura).
    entries_long = (
        (z_s < -z_thr) & (z_s >= -stop_z) & (r_diff_s > 0)
    )

    # Spread CARO -> corto eurusd / largo usdchf: simétrico.
    entries_short = (
        (z_s > z_thr) & (z_s <= stop_z) & (r_diff_s < 0)
    )

    # Salidas: el residuo vuelve a su media (cruce de cero) o la
    # dislocación se amplía más allá del stop (ruptura de la relación).
    exits_long = (z_s >= 0) | (z_s < -stop_z)
    exits_short = (z_s <= 0) | (z_s > stop_z)

    # Garantizamos exclusión mutua estricta entre las cuatro señales.
    entries_long = entries_long & ~entries_short
    entries_short = entries_short & ~entries_long

    exits_long = exits_long & ~entries_long
    exits_short = exits_short & ~entries_short

    entries_long = entries_long.fillna(False).astype(bool)
    exits_long = exits_long.fillna(False).astype(bool)
    entries_short = entries_short.fillna(False).astype(bool)
    exits_short = exits_short.fillna(False).astype(bool)

    return entries_long, exits_long, entries_short, exits_short