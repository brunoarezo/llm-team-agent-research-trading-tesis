import numpy as np
import pandas as pd

# Estrategia de reversion del spread gbpusd-eurusd (log-cociente) en 2h.
# "Largo" el spread = comprar gbpusd (A) y vender eurusd (B).
# "Corto" el spread = vender gbpusd (A) y comprar eurusd (B).

PARAM_SPACE = {
    "ventana_larga": (60, 200, "int"),    # ventana para media/desv del z-score (evita ancla no estacionaria)
    "ventana_corta": (5, 40, "int"),      # ventana de dispersion de corto plazo (filtro de amplitud)
    "z_entry": (1.0, 3.0, "float"),       # umbral de entrada del z-score
    "z_exit": (0.1, 1.0, "float"),        # umbral de salida (reversion completada)
    "hold_max": (10, 80, "int"),          # barras maximas en posicion antes de forzar salida
}

# Constante fija (no libre): exige que la dispersion de corto plazo supere
# en un margen su propio minimo reciente, para asegurar amplitud suficiente.
_DISPERSION_MULT = 1.1


def _spread_frame(df_a, df_b, ventana_larga, ventana_corta):
    idx = df_a.index.intersection(df_b.index)
    idx = idx.sort_values()

    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = (log_a - log_b).rename("spread")

    media = spread.rolling(window=ventana_larga, min_periods=ventana_larga).mean()
    desv = spread.rolling(window=ventana_larga, min_periods=ventana_larga).std(ddof=0)

    desv_segura = desv.where(desv > 0.0)  # evita division por cero sin mutar arrays
    z = (spread - media) / desv_segura
    z = z.rename("z")

    desv_corta = spread.rolling(window=ventana_corta, min_periods=ventana_corta).std(ddof=0)
    desv_corta = desv_corta.rename("desv_corta")

    desv_corta_min = desv_corta.rolling(window=ventana_larga, min_periods=ventana_larga).min()
    desv_corta_min = desv_corta_min.rename("desv_corta_min")

    umbral_dispersion = desv_corta_min * _DISPERSION_MULT
    filtro_dispersion = (desv_corta >= umbral_dispersion) & desv_corta_min.notna() & desv_corta.notna()
    filtro_dispersion = filtro_dispersion.rename("filtro_dispersion")

    out = pd.concat(
        [spread, media.rename("media"), desv.rename("desv"), z, desv_corta,
         desv_corta_min, filtro_dispersion],
        axis=1,
    )
    return out


def indicators(df_a, df_b, ventana_larga, ventana_corta, z_entry, z_exit, hold_max):
    frame = _spread_frame(df_a, df_b, ventana_larga, ventana_corta)
    return frame


def generate_signals(df_a, df_b, ventana_larga, ventana_corta, z_entry, z_exit, hold_max):
    frame = _spread_frame(df_a, df_b, ventana_larga, ventana_corta)
    idx = frame.index
    n = len(idx)

    z_vals = frame["z"].to_numpy(dtype=float, copy=True)
    filtro_vals = frame["filtro_dispersion"].to_numpy(dtype=bool, copy=True)

    # Arrays de salida recien asignados (nunca se mutan vistas del input).
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        z_i = z_vals[i]
        filtro_i = filtro_vals[i]
        z_valido = not np.isnan(z_i)

        if en_largo:
            barras_en_pos += 1
            if (z_valido and abs(z_i) <= z_exit) or barras_en_pos >= hold_max:
                salidas_largo[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if (z_valido and abs(z_i) <= z_exit) or barras_en_pos >= hold_max:
                salidas_corto[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto and z_valido and filtro_i:
            if z_i <= -z_entry:
                entradas_largo[i] = True
                en_largo = True
                barras_en_pos = 0
            elif z_i >= z_entry:
                entradas_corto[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo_s = pd.Series(entradas_largo, index=idx).reindex(df_a.index, fill_value=False)
    salidas_largo_s = pd.Series(salidas_largo, index=idx).reindex(df_a.index, fill_value=False)
    entradas_corto_s = pd.Series(entradas_corto, index=idx).reindex(df_a.index, fill_value=False)
    salidas_corto_s = pd.Series(salidas_corto, index=idx).reindex(df_a.index, fill_value=False)

    return entradas_largo_s, salidas_largo_s, entradas_corto_s, salidas_corto_s