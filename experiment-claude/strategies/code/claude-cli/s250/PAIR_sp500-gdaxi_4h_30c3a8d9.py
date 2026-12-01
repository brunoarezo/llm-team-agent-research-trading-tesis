import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 150, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.0, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _common_index(df_a, df_b):
    return df_a.index[df_a.index.isin(df_b.index)]


def indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max):
    idx = _common_index(df_a, df_b)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    log_a = np.log(a["close"])
    log_b = np.log(b["close"])

    media_a = log_a.rolling(lookback, min_periods=lookback).mean()
    media_b = log_b.rolling(lookback, min_periods=lookback).mean()

    c_a = log_a - media_a
    c_b = log_b - media_b

    spread = c_a - c_b
    desv_spread = spread.rolling(lookback, min_periods=lookback).std()
    z = spread / desv_spread

    tr_a = _true_range(a)
    tr_b = _true_range(b)
    atr_rel_a = tr_a.rolling(lookback, min_periods=lookback).mean() / a["close"]
    atr_rel_b = tr_b.rolling(lookback, min_periods=lookback).mean() / b["close"]

    vol_medida = (atr_rel_a + atr_rel_b) / 2.0
    # mediana histórica hasta la barra actual (sin usar información futura)
    vol_mediana = vol_medida.expanding(min_periods=lookback).median()
    filtro_vol = vol_medida > vol_mediana

    out = pd.DataFrame(
        {
            "log_a": log_a,
            "log_b": log_b,
            "media_a": media_a,
            "media_b": media_b,
            "c_a": c_a,
            "c_b": c_b,
            "spread": spread,
            "desv_spread": desv_spread,
            "z": z,
            "atr_rel_a": atr_rel_a,
            "atr_rel_b": atr_rel_b,
            "vol_medida": vol_medida,
            "vol_mediana": vol_mediana,
            "filtro_vol": filtro_vol,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max)
    idx = ind.index

    z_vals = ind["z"].values
    filtro_vals = ind["filtro_vol"].fillna(False).values

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barras_en_pos = 0

    n = len(idx)
    for i in range(n):
        zi = z_vals[i]
        fi = filtro_vals[i]
        valido = not math.isnan(zi)

        if posicion == 0:
            if valido and fi and zi < -entry_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif valido and fi and zi > entry_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            cierre_por_tiempo = barras_en_pos >= hold_max
            cierre_por_reversion = valido and abs(zi) < exit_z

            if posicion == 1 and (cierre_por_reversion or cierre_por_tiempo):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            elif posicion == -1 and (cierre_por_reversion or cierre_por_tiempo):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto