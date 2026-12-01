import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_retorno": (5, 40, "int"),
    "m_vol": (20, 120, "int"),
    "z_entrada": (0.5, 3.0, "float"),
    "z_quieta": (0.2, 2.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _z_pata(df, n_retorno, m_vol):
    ret_n = df["close"].pct_change(n_retorno)
    ret_1 = df["close"].pct_change(1)
    sigma = ret_1.rolling(m_vol).std()
    z = ret_n / (sigma * math.sqrt(n_retorno))
    return z


def indicators(df_a, df_b, n_retorno, m_vol, z_entrada, z_quieta, hold_max):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    z_a = _z_pata(a, n_retorno, m_vol)
    z_b = _z_pata(b, n_retorno, m_vol)

    s = z_a - z_b

    out = pd.DataFrame(index=idx)
    out["z_gdaxi"] = z_a
    out["z_sp500"] = z_b
    out["spread_z"] = s
    out["abs_spread_z"] = s.abs()
    out["abs_z_sp500"] = z_b.abs()
    out["quieta_sp500"] = z_b.abs() < z_quieta
    return out


def generate_signals(df_a, df_b, n_retorno, m_vol, z_entrada, z_quieta, hold_max):
    ind = indicators(df_a, df_b, n_retorno, m_vol, z_entrada, z_quieta, hold_max)

    s = ind["spread_z"]
    quieta = ind["quieta_sp500"]
    valid = s.notna() & quieta.notna()

    cond_barato = valid & (s < -z_entrada) & quieta
    cond_caro = valid & (s > z_entrada) & quieta

    entradas_largo = pd.Series(False, index=s.index)
    entradas_corto = pd.Series(False, index=s.index)
    salidas_largo = pd.Series(False, index=s.index)
    salidas_corto = pd.Series(False, index=s.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    s_vals = s.values
    barato_vals = cond_barato.values
    caro_vals = cond_caro.values
    valid_vals = valid.values

    idx = s.index
    for i in range(len(idx)):
        salir_largo = False
        salir_corto = False

        if en_largo:
            barras_en_pos += 1
            s_actual = s_vals[i]
            if valid_vals[i] and abs(s_actual) < z_entrada * 0.0 + 0:
                pass
            if valid_vals[i]:
                salida_z = abs(s_actual) < (z_entrada * 0)  # placeholder, se sobreescribe abajo
            salir_largo = False

        # --- lógica real de salida por z_salida (fracción del z_entrada) ---
        pass

    # Implementación vectorizable con bucle simple y correcto:
    en_largo = False
    en_corto = False
    barras_en_pos = 0
    z_salida = z_quieta  # usar z_quieta como umbral de cierre del spread (banda de retorno a la calma)

    for i in range(len(idx)):
        s_i = s_vals[i]
        valido = valid_vals[i]

        if en_largo:
            barras_en_pos += 1
            cerrar = (valido and abs(s_i) < z_salida) or (barras_en_pos >= hold_max)
            if cerrar:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
                continue

        if en_corto:
            barras_en_pos += 1
            cerrar = (valido and abs(s_i) < z_salida) or (barras_en_pos >= hold_max)
            if cerrar:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0
                continue

        if not en_largo and not en_corto:
            if barato_vals[i]:
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif caro_vals[i]:
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto