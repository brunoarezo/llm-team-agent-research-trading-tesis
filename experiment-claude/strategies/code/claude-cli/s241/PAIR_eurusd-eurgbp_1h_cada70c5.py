import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ret_n": (5, 40, "int"),
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "imp_min": (0.3, 3.0, "float"),
}


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df_a, df_b, ret_n, ventana, z_entrada, z_salida, imp_min):
    ret_a = df_a["close"].pct_change(ret_n)
    ret_b = df_b["close"].pct_change(ret_n)

    spread = ret_a - ret_b

    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std(ddof=0)
    desv_seg = desv.replace(0.0, np.nan)

    z = (spread - media) / desv_seg

    atr_a = _atr(df_a, ventana)
    impulso_a = ret_a.abs() / atr_a.replace(0.0, np.nan) * df_a["close"].shift(ret_n)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["atr_a"] = atr_a
    out["impulso_a"] = impulso_a
    return out


def generate_signals(df_a, df_b, ret_n, ventana, z_entrada, z_salida, imp_min):
    ind = indicators(df_a, df_b, ret_n, ventana, z_entrada, z_salida, imp_min)

    z = ind["z"]
    ret_a = ind["ret_a"]
    atr_a = ind["atr_a"]

    # Impulso del dólar: el movimiento acumulado de eurusd en ret_n barras
    # supera imp_min veces su ATR (en unidades de precio, no de retorno).
    precio_prev = df_a["close"].shift(ret_n)
    mov_precio_abs = (ret_a * precio_prev).abs()
    impulso_ok = mov_precio_abs > (imp_min * atr_a)

    valido = z.notna() & impulso_ok.notna() & impulso_ok

    entradas_largo = valido & (z < -z_entrada)
    entradas_corto = valido & (z > z_entrada)

    salidas_largo = z.notna() & (z >= -z_salida)
    salidas_corto = z.notna() & (z <= z_salida)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    # Exclusividad estricta entre entrada largo y entrada corto.
    solapado = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~solapado
    entradas_corto = entradas_corto & ~solapado

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto