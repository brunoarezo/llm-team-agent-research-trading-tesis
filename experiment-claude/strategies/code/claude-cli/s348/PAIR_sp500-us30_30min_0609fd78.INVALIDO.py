import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (5, 60, "int"),
    "ventana_atr": (5, 30, "int"),
    "z_entrada": (0.5, 3.0, "float"),
    "z_salida": (0.05, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _true_range(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _common_index(df_a, df_b):
    return df_a.index.intersection(df_b.index).sort_values()


def _compute_core(df_a, df_b, ventana, ventana_atr):
    idx = _common_index(df_a, df_b)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    close_a = a["close"]
    close_b = b["close"]

    # retornos logaritmicos acumulados sobre las ultimas `ventana` barras
    r_a = np.log(close_a / close_a.shift(ventana))
    r_b = np.log(close_b / close_b.shift(ventana))
    residuo = r_a - r_b

    tr_a = _true_range(a)
    tr_b = _true_range(b)
    atr_a = tr_a.rolling(ventana_atr, min_periods=ventana_atr).mean()
    atr_b = tr_b.rolling(ventana_atr, min_periods=ventana_atr).mean()

    atr_rel_a = atr_a / close_a
    atr_rel_b = atr_b / close_b

    normalizador = (atr_rel_a + atr_rel_b) * np.sqrt(float(ventana))
    normalizador = normalizador.replace(0.0, np.nan)

    z = residuo / normalizador

    # filtro de sesion: descartar la primera barra de cada dia (hueco de apertura)
    fecha = pd.Series(idx.normalize(), index=idx)
    fecha_prev = fecha.shift(1)
    filtro_sesion = fecha.eq(fecha_prev)
    filtro_sesion = filtro_sesion.fillna(False)

    out = pd.DataFrame(
        {
            "r_a": r_a,
            "r_b": r_b,
            "residuo": residuo,
            "atr_rel_a": atr_rel_a,
            "atr_rel_b": atr_rel_b,
            "normalizador": normalizador,
            "z": z,
            "filtro_sesion": filtro_sesion,
        },
        index=idx,
    )
    return out


def indicators(df_a, df_b, ventana, ventana_atr, z_entrada, z_salida, hold_max):
    core = _compute_core(df_a, df_b, ventana, ventana_atr)
    core["z_entrada"] = z_entrada
    core["z_salida"] = z_salida
    core["hold_max"] = hold_max
    return core


def generate_signals(df_a, df_b, ventana, ventana_atr, z_entrada, z_salida, hold_max):
    core = _compute_core(df_a, df_b, ventana, ventana_atr)
    idx = core.index
    n = len(idx)

    z = core["z"].to_numpy()
    filtro = core["filtro_sesion"].to_numpy()
    valid = ~np.isnan(z)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    state = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        if not valid[i]:
            if state != 0:
                bars_in_pos += 1
                if bars_in_pos >= hold_max:
                    if state == 1:
                        salidas_largo[i] = True
                    else:
                        salidas_corto[i] = True
                    state = 0
                    bars_in_pos = 0
            continue

        zi = z[i]
        largo_cond = filtro[i] and (zi < -z_entrada)
        corto_cond = filtro[i] and (zi > z_entrada)
        cierre_cond = abs(zi) <= z_salida

        if state == 0:
            if largo_cond:
                entradas_largo[i] = True
                state = 1
                bars_in_pos = 0
            elif corto_cond:
                entradas_corto[i] = True
                state = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            agotado = bars_in_pos >= hold_max
            if state == 1 and (cierre_cond or agotado):
                salidas_largo[i] = True
                state = 0
                bars_in_pos = 0
            elif state == -1 and (cierre_cond or agotado):
                salidas_corto[i] = True
                state = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto