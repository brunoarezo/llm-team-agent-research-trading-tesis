import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ref": (20, 150, "int"),
    "p_bajo": (1.0, 15.0, "float"),
    "k_rango": (1.0, 2.5, "float"),
    "k_objetivo": (0.1, 1.5, "float"),
    "hold_max": (4, 60, "int"),
}


def indicators(df, n_ref, p_bajo, k_rango, k_objetivo, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()
    rango = high - low

    ret_umbral = ret.rolling(n_ref, min_periods=n_ref).apply(
        lambda x: np.nanpercentile(x, p_bajo), raw=True
    )
    rango_medio = rango.rolling(n_ref, min_periods=n_ref).mean()

    rango_seguro = rango.replace(0, np.nan)
    pos_cierre = (close - low) / rango_seguro

    vol_prev = volume.shift(1)
    vol_confirma = volume > vol_prev

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_umbral"] = ret_umbral
    out["rango"] = rango
    out["rango_medio"] = rango_medio
    out["pos_cierre"] = pos_cierre
    out["vol_confirma"] = vol_confirma.astype(float)
    out["objetivo_salida"] = (low + rango / 2.0) + k_objetivo * rango_medio

    return out


def generate_signals(df, n_ref, p_bajo, k_rango, k_objetivo, hold_max):
    ind = indicators(df, n_ref, p_bajo, k_rango, k_objetivo, hold_max)
    close = df["close"]
    n = len(df)

    entrada_cond = (
        (ind["ret"] < 0)
        & (ind["ret"] < ind["ret_umbral"])
        & (ind["rango"] > k_rango * ind["rango_medio"])
        & (ind["pos_cierre"] < (1.0 / 3.0))
        & (ind["vol_confirma"] > 0.5)
    )
    entrada_cond = entrada_cond.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    objetivo = ind["objetivo_salida"].values
    close_vals = close.values
    entrada_vals = entrada_cond.values

    en_posicion = False
    barra_entrada = -1
    objetivo_actual = np.nan

    for i in range(n):
        if not en_posicion:
            if entrada_vals[i]:
                entries.iloc[i] = True
                en_posicion = True
                barra_entrada = i
                objetivo_actual = objetivo[i]
        else:
            barras_transcurridas = i - barra_entrada
            salida = False
            if not np.isnan(objetivo_actual) and close_vals[i] > objetivo_actual:
                salida = True
            elif barras_transcurridas >= hold_max:
                salida = True

            if salida:
                exits.iloc[i] = True
                en_posicion = False
                barra_entrada = -1
                objetivo_actual = np.nan

    return entries, exits