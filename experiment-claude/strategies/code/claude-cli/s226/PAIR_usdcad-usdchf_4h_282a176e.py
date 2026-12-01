import numpy as np
import pandas as pd

# Filtro de volatilidad estructural: no es un parámetro libre (no se optimiza),
# es una constante de diseño que evita entrar cuando el spread está en una fase
# de dislocación estructural en vez de ruido de reversión.
VOL_CAP = 3.0

PARAM_SPACE = {
    "ventana": (20, 200, "int"),     # ventana para media/desv del log-spread (z_n)
    "z_in": (1.0, 3.0, "float"),     # umbral base de entrada en |z|
    "asim": (0.5, 2.0, "float"),     # asimetria: >1 exige mas z para largo que para corto
    "z_out": (0.0, 1.5, "float"),    # umbral de reversion para salir
    "hold_max": (5, 80, "int"),      # corte de tiempo duro en barras
}


def _spread_stats(df_a, df_b, ventana):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (spread - media) / desv.replace(0.0, np.nan)

    # Mediana historica de la volatilidad del spread, calculada solo con
    # informacion pasada y presente (expanding, sin center ni shift negativo).
    vol_mediana_hist = desv.expanding(min_periods=ventana).median()
    vol_ratio = desv / vol_mediana_hist.replace(0.0, np.nan)

    return spread, media, desv, z, vol_ratio


def indicators(df_a, df_b, ventana, z_in, asim, z_out, hold_max):
    spread, media, desv, z, vol_ratio = _spread_stats(df_a, df_b, ventana)

    filtro_ok = (vol_ratio <= VOL_CAP)
    filtro_ok = filtro_ok.where(vol_ratio.notna(), other=False)

    z_in_long = float(z_in) * float(asim)
    z_in_short = float(z_in) / float(asim)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_ratio"] = vol_ratio
    out["filtro_ok"] = filtro_ok.astype(bool)
    out["z_in_long"] = z_in_long
    out["z_in_short"] = z_in_short
    out["z_out"] = float(z_out)
    return out


def generate_signals(df_a, df_b, ventana, z_in, asim, z_out, hold_max):
    ind = indicators(df_a, df_b, ventana, z_in, asim, z_out, hold_max)

    idx = ind.index
    n = len(idx)

    # Copias explicitas y escribibles: se evita cualquier vista de solo
    # lectura proveniente de pandas (.values / .to_numpy() sin copy).
    z_vals = np.asarray(ind["z"].to_numpy(dtype=float, copy=True))
    filtro_vals = np.asarray(ind["filtro_ok"].to_numpy(dtype=bool, copy=True))

    z_in_long = float(z_in) * float(asim)
    z_in_short = float(z_in) / float(asim)
    z_out_v = float(z_out)
    hold_max_i = int(hold_max)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        fi = filtro_vals[i]

        if position == 0:
            if np.isnan(zi):
                continue
            if fi and zi < -z_in_long:
                entradas_largo[i] = True
                position = 1
                bars_in_pos = 0
            elif fi and zi > z_in_short:
                entradas_corto[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            exit_by_time = bars_in_pos >= hold_max_i
            exit_by_reversion = (not np.isnan(zi)) and (abs(zi) < z_out_v)

            if exit_by_time or exit_by_reversion:
                if position == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo_s = pd.Series(entradas_largo, index=idx)
    salidas_largo_s = pd.Series(salidas_largo, index=idx)
    entradas_corto_s = pd.Series(entradas_corto, index=idx)
    salidas_corto_s = pd.Series(salidas_corto, index=idx)

    return entradas_largo_s, salidas_largo_s, entradas_corto_s, salidas_corto_s