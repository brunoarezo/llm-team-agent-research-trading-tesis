import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "atr_periodo": (5, 30, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_neutral": (0.2, 1.5, "float"),
    "hold_max": (5, 100, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    rango = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return rango


def indicators(df_a, df_b, ventana, atr_periodo, umbral_entrada, umbral_neutral, hold_max):
    idx = df_a.index.intersection(df_b.index).sort_values()
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    tr_a = _true_range(a)
    tr_b = _true_range(b)
    atr_a = tr_a.rolling(atr_periodo, min_periods=atr_periodo).mean()
    atr_b = tr_b.rolling(atr_periodo, min_periods=atr_periodo).mean()

    atr_pct_a = (atr_a / a["close"]).replace(0.0, np.nan)
    atr_pct_b = (atr_b / b["close"]).replace(0.0, np.nan)

    ret_a = a["close"].pct_change()
    ret_b = b["close"].pct_change()

    # Retorno de cada pata normalizado por su propia volatilidad (ATR%).
    z_a = ret_a / atr_pct_a
    z_b = ret_b / atr_pct_b

    ratio = a["close"] / b["close"]
    ratio_mean = ratio.rolling(ventana, min_periods=ventana).mean()
    ratio_std = ratio.rolling(ventana, min_periods=ventana).std()
    ratio_z = (ratio - ratio_mean) / ratio_std.replace(0.0, np.nan)

    out = pd.DataFrame(index=idx)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["atr_pct_a"] = atr_pct_a
    out["atr_pct_b"] = atr_pct_b
    out["z_a"] = z_a
    out["z_b"] = z_b
    out["ratio"] = ratio
    out["ratio_mean"] = ratio_mean
    out["ratio_std"] = ratio_std
    out["ratio_z"] = ratio_z
    return out


def generate_signals(df_a, df_b, ventana, atr_periodo, umbral_entrada, umbral_neutral, hold_max):
    ind = indicators(df_a, df_b, ventana, atr_periodo, umbral_entrada, umbral_neutral, hold_max)
    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_a = ind["z_a"].to_numpy()
    z_b = ind["z_b"].to_numpy()
    ratio_z = ind["ratio_z"].to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for i in range(n):
        za = z_a[i]
        zb = z_b[i]
        rz = ratio_z[i]

        if position == 1:
            bars_held += 1
            if not np.isnan(rz) and rz >= 0.0:
                salidas_largo.iloc[i] = True
                position = 0
                bars_held = 0
            elif bars_held >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_held = 0
            continue

        if position == -1:
            bars_held += 1
            if not np.isnan(rz) and rz <= 0.0:
                salidas_corto.iloc[i] = True
                position = 0
                bars_held = 0
            elif bars_held >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_held = 0
            continue

        if np.isnan(za) or np.isnan(zb):
            continue

        # Choque idiosincrático en eurjpy hacia abajo con audjpy en calma,
        # o choque idiosincrático en audjpy hacia arriba con eurjpy en calma:
        # el spread eurjpy/audjpy queda barato -> largo spread.
        a_desploma_solo = (za <= -umbral_entrada) and (abs(zb) <= umbral_neutral)
        b_dispara_solo = (zb >= umbral_entrada) and (abs(za) <= umbral_neutral)
        cond_largo = a_desploma_solo or b_dispara_solo

        # Caso simétrico: eurjpy dispara solo o audjpy se desploma solo
        # -> spread caro -> corto spread.
        a_dispara_solo = (za >= umbral_entrada) and (abs(zb) <= umbral_neutral)
        b_desploma_solo = (zb <= -umbral_entrada) and (abs(za) <= umbral_neutral)
        cond_corto = a_dispara_solo or b_desploma_solo

        if cond_largo and not cond_corto:
            entradas_largo.iloc[i] = True
            position = 1
            bars_held = 0
        elif cond_corto and not cond_largo:
            entradas_corto.iloc[i] = True
            position = -1
            bars_held = 0
        # si ambas condiciones coinciden en la misma barra, es ambiguo:
        # no se abre posición.

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto