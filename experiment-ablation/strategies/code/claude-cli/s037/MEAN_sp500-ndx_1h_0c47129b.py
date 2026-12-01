import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (30, 150, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 0.6, "float"),
    "max_bars": (8, 60, "int"),
}


def _compute_z(df_a, df_b, ventana):
    ret_a = np.log(df_a["close"]).diff()
    ret_b = np.log(df_b["close"]).diff()

    cum_a = ret_a.rolling(ventana, min_periods=ventana).sum()
    cum_b = ret_b.rolling(ventana, min_periods=ventana).sum()

    spread = cum_a - cum_b
    media = spread.rolling(ventana, min_periods=ventana).mean()
    std = spread.rolling(ventana, min_periods=ventana).std()

    z = (spread - media) / std.replace(0.0, np.nan)
    return spread, media, std, z


def indicators(df_a, df_b, ventana, entry_z, exit_z, max_bars):
    spread, media, std, z = _compute_z(df_a, df_b, ventana)

    df = pd.DataFrame(index=df_a.index)
    df["spread"] = spread
    df["media"] = media
    df["std"] = std
    df["z"] = z
    df["hora"] = df.index.hour
    df["dia_semana"] = df.index.dayofweek
    df["en_sesion"] = (df["hora"] >= 9) & (df["hora"] < 16)
    return df


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, max_bars):
    spread, media, std, z = _compute_z(df_a, df_b, ventana)

    idx = df_a.index
    hora = idx.hour
    dia_semana = idx.dayofweek

    en_sesion = pd.Series((hora >= 9) & (hora < 16), index=idx)
    z_valido = z.notna()

    entradas_largo = (z < -entry_z) & en_sesion & z_valido
    entradas_corto = (z > entry_z) & en_sesion & z_valido

    # Nunca ambas a la vez (son mutuamente excluyentes por construcción,
    # pero se fuerza explícitamente por seguridad)
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    z_cero = z.abs() < exit_z

    # Cierre forzado al final de la semana: viernes en la última hora de sesion
    ultima_hora_sesion = hora == 15
    fin_semana = pd.Series((dia_semana == 4) & ultima_hora_sesion, index=idx)

    n = len(idx)
    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    z_vals = z.values
    z_cero_vals = z_cero.values
    fin_semana_vals = fin_semana.values
    entr_largo_vals = entradas_largo.values
    entr_corto_vals = entradas_corto.values
    z_valido_vals = z_valido.values

    out_sal_largo = np.zeros(n, dtype=bool)
    out_sal_corto = np.zeros(n, dtype=bool)
    out_ent_largo = np.zeros(n, dtype=bool)
    out_ent_corto = np.zeros(n, dtype=bool)

    for i in range(n):
        salida_por_z = bool(z_cero_vals[i]) if z_valido_vals[i] else False
        salida_forzada = bool(fin_semana_vals[i])

        if en_largo:
            barras_en_pos += 1
            if salida_por_z or barras_en_pos >= max_bars or salida_forzada:
                out_sal_largo[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if salida_por_z or barras_en_pos >= max_bars or salida_forzada:
                out_sal_corto[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entr_largo_vals[i]:
                out_ent_largo[i] = True
                en_largo = True
                barras_en_pos = 0
            elif entr_corto_vals[i]:
                out_ent_corto[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo_final = pd.Series(out_ent_largo, index=idx)
    salidas_largo_final = pd.Series(out_sal_largo, index=idx)
    entradas_corto_final = pd.Series(out_ent_corto, index=idx)
    salidas_corto_final = pd.Series(out_sal_corto, index=idx)

    return (
        entradas_largo_final,
        salidas_largo_final,
        entradas_corto_final,
        salidas_corto_final,
    )