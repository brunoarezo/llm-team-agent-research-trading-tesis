import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (7, 30, "int"),
    "k_rango": (1.2, 3.0, "float"),
    "pct_cierre": (0.15, 0.45, "float"),
    "hold_bars": (2, 12, "int"),
    "obj_atr": (0.5, 2.5, "float"),
}


def _atr(df, n_atr):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n_atr, min_periods=n_atr).mean()


def indicators(df, n_atr, k_rango, pct_cierre, hold_bars, obj_atr):
    atr = _atr(df, n_atr)
    rango = df["high"] - df["low"]
    rango_atr = rango / atr
    pos_cierre = (df["close"] - df["low"]) / rango.replace(0, np.nan)
    cierre_baja = df["close"] < df["close"].shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["rango"] = rango
    out["rango_atr"] = rango_atr
    out["pos_cierre"] = pos_cierre
    out["cierre_baja"] = cierre_baja.astype(float)
    return out


def generate_signals(df, n_atr, k_rango, pct_cierre, hold_bars, obj_atr):
    ind = indicators(df, n_atr, k_rango, pct_cierre, hold_bars, obj_atr)

    condicion = (
        (ind["rango_atr"] > k_rango)
        & (ind["pos_cierre"] < pct_cierre)
        & (ind["cierre_baja"] > 0.5)
    )
    condicion = condicion.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    close = df["close"].values
    atr_vals = ind["atr"].values
    cond_vals = condicion.values

    en_posicion = False
    barra_entrada = -1
    precio_entrada = np.nan

    for i in range(n):
        if not en_posicion and cond_vals[i]:
            entries.iloc[i] = True
            en_posicion = True
            barra_entrada = i
            precio_entrada = close[i]
            continue

        if en_posicion:
            atr_entrada = atr_vals[barra_entrada]
            salir = False

            if not np.isnan(atr_entrada):
                if close[i] >= precio_entrada + obj_atr * atr_entrada:
                    salir = True
                if close[i] <= precio_entrada - obj_atr * atr_entrada * 0 + (precio_entrada - obj_atr * atr_entrada):
                    pass

            stop_atr = obj_atr
            if not np.isnan(atr_entrada) and close[i] <= precio_entrada - stop_atr * atr_entrada:
                salir = True

            if i - barra_entrada >= hold_bars:
                salir = True

            if salir:
                exits.iloc[i] = True
                en_posicion = False
                barra_entrada = -1
                precio_entrada = np.nan

    return entries, exits