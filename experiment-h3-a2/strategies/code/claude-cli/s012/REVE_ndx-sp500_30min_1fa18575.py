import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "frac_salida": (0.1, 0.9, "float"),
    "factor_stop": (1.2, 3.0, "float"),
    "max_barras_contado": (5, 60, "int"),
}


def _mascara_contado(index):
    """True en las barras cuya hora de inicio cae entre 09:30 y 16:00 (huso compartido)."""
    minutos = index.hour * 60 + index.minute
    return (minutos >= 9 * 60 + 30) & (minutos <= 16 * 60)


def _preparar(df_a, df_b, ventana, umbral_entrada, frac_salida, factor_stop):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    mask_cash = pd.Series(_mascara_contado(idx), index=idx)

    log_ratio = np.log(a["close"] / b["close"])

    # El z-score se calcula SOLO sobre la subserie de barras de contado: el
    # rolling window cuenta N barras de contado consecutivas (puede saltar
    # varios días), no barras de calendario. No hay fuga de información
    # futura porque cada rolling solo usa valores pasados de esa subserie.
    log_ratio_cash = log_ratio[mask_cash]
    media_cash = log_ratio_cash.rolling(window=int(ventana), min_periods=int(ventana)).mean()
    std_cash = log_ratio_cash.rolling(window=int(ventana), min_periods=int(ventana)).std()

    media = media_cash.reindex(idx)
    std = std_cash.reindex(idx)

    z = (log_ratio - media) / std
    z = z.where(mask_cash)  # fuera de contado no hay z-score válido
    z = z.where(np.isfinite(z))

    z0 = float(umbral_entrada)
    # z1 (salida) y z2 (stop) se derivan de z0 para GARANTIZAR el orden
    # z1 < z0 < z2 pase lo que pase con el sampling de parámetros. Si z1 y z2
    # se muestrean de forma independiente, es fácil que caiga z1 >= z0 (la
    # posición se cerraría en la misma barra en que se abre, cancelando toda
    # entrada) o z2 <= z0 (el stop dispara antes que la propia entrada).
    # Justo esa contradicción es la que dejaba la señal muda en ambas
    # direcciones.
    z1 = z0 * float(frac_salida)
    z2 = z0 * float(factor_stop)

    return idx, mask_cash, log_ratio, media, std, z, z0, z1, z2


def indicators(df_a, df_b, ventana, umbral_entrada, frac_salida, factor_stop, max_barras_contado):
    idx, mask_cash, log_ratio, media, std, z, z0, z1, z2 = _preparar(
        df_a, df_b, ventana, umbral_entrada, frac_salida, factor_stop
    )

    out = pd.DataFrame(index=idx)
    out["log_ratio"] = log_ratio
    out["media_ventana"] = media
    out["std_ventana"] = std
    out["zscore"] = z
    out["en_contado"] = mask_cash
    out["z_entrada"] = z0
    out["z_salida"] = z1
    out["z_stop"] = z2
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, frac_salida, factor_stop, max_barras_contado):
    idx, mask_cash, log_ratio, media, std, z, z0, z1, z2 = _preparar(
        df_a, df_b, ventana, umbral_entrada, frac_salida, factor_stop
    )

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    mask_cash_vals = mask_cash.values
    z_vals = z.values
    cash_pos = np.flatnonzero(mask_cash_vals)

    if cash_pos.size > 0:
        # Última barra de contado de cada día de calendario (para forzar el
        # cierre y no arrastrar posición fuera del horario de contado).
        fechas_cash = idx[cash_pos].date
        fin_de_sesion = np.empty(cash_pos.size, dtype=bool)
        fin_de_sesion[:-1] = fechas_cash[:-1] != fechas_cash[1:]
        fin_de_sesion[-1] = True

        H = int(max_barras_contado)
        estado = 0          # 0 = plano, 1 = largo spread, -1 = corto spread
        barras_en_pos = 0

        for k, pos in enumerate(cash_pos):
            zt = z_vals[pos]
            if not np.isfinite(zt):
                continue

            if estado == 0:
                if zt < -z0:
                    entradas_largo[pos] = True
                    estado = 1
                    barras_en_pos = 0
                elif zt > z0:
                    entradas_corto[pos] = True
                    estado = -1
                    barras_en_pos = 0
            else:
                barras_en_pos += 1
                cerrar = (
                    abs(zt) < z1
                    or abs(zt) > z2
                    or barras_en_pos >= H
                    or fin_de_sesion[k]
                )
                if cerrar:
                    if estado == 1:
                        salidas_largo[pos] = True
                    else:
                        salidas_corto[pos] = True
                    estado = 0
                    barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx).reindex(df_a.index, fill_value=False)
    salidas_largo = pd.Series(salidas_largo, index=idx).reindex(df_a.index, fill_value=False)
    entradas_corto = pd.Series(entradas_corto, index=idx).reindex(df_a.index, fill_value=False)
    salidas_corto = pd.Series(salidas_corto, index=idx).reindex(df_a.index, fill_value=False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto