import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana_vol": (60, 400, "int"),
    "umbral_z": (0.5, 3.0, "float"),
    "max_hold_bars": (2, 20, "int"),
}


def _fixing_masks(index):
    """
    Identifica, sobre un índice de barras de 30min (timestamp = inicio de la
    barra), la barra cuyo cierre cae a las 16:00 de Londres (fin de la
    ventana de fijación) y la barra cuyo cierre cae a las 15:00 de Londres
    (nivel de referencia, inicio de la ventana / barra anterior a ella).
    """
    bar_close = index + pd.Timedelta(minutes=30)
    is_fix_bar = (bar_close.hour == 16) & (bar_close.minute == 0)
    is_ref_bar = (bar_close.hour == 15) & (bar_close.minute == 0)
    return pd.Series(is_ref_bar, index=index), pd.Series(is_fix_bar, index=index)


def indicators(df_a, df_b, ventana_vol, umbral_z, max_hold_bars):
    df_b = df_b.reindex(df_a.index)

    spread = np.log(df_a["close"]) - np.log(df_b["close"])

    # cambio de 1 hora del spread (2 barras de 30min), sin usar datos futuros
    spread_change_1h = spread.diff(2)
    sd_spread = spread_change_1h.rolling(window=ventana_vol, min_periods=ventana_vol).std()

    is_ref_bar, is_fix_bar = _fixing_masks(spread.index)

    # nivel del spread al inicio de la ventana de fijación (barra que cierra
    # a las 15:00), mantenido constante hasta la siguiente barra de referencia
    spread_ref = spread.where(is_ref_bar).ffill()

    d = spread - spread_ref
    z = d / sd_spread
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(
        {
            "spread": spread,
            "sd_spread": sd_spread,
            "spread_ref": spread_ref,
            "d": d,
            "z": z,
            "is_ref_bar": is_ref_bar,
            "is_fix_bar": is_fix_bar,
        },
        index=spread.index,
    )
    return out


def generate_signals(df_a, df_b, ventana_vol, umbral_z, max_hold_bars):
    ind = indicators(df_a, df_b, ventana_vol, umbral_z, max_hold_bars)

    z = ind["z"]
    is_fix_bar = ind["is_fix_bar"]
    spread = ind["spread"]
    spread_ref = ind["spread_ref"]

    valid = is_fix_bar & z.notna()

    entradas_largo = (valid & (z < -umbral_z)).fillna(False)
    entradas_corto = (valid & (z > umbral_z)).fillna(False)

    # salida por reversión: el spread vuelve al nivel que tenía al inicio
    # de la ventana de fijación (spread_ref se mantiene constante durante
    # toda la duración posible de la operación, ya que max_hold_bars no
    # llega a cruzar la siguiente barra de referencia diaria)
    salida_por_reversion_largo = spread >= spread_ref
    salida_por_reversion_corto = spread <= spread_ref

    # salida por tiempo máximo en la posición (usa shift positivo: se apoya
    # únicamente en la propia barra de entrada, ya conocida en el pasado)
    salida_por_tiempo_largo = entradas_largo.shift(max_hold_bars).fillna(False).astype(bool)
    salida_por_tiempo_corto = entradas_corto.shift(max_hold_bars).fillna(False).astype(bool)

    salidas_largo = (salida_por_reversion_largo | salida_por_tiempo_largo).fillna(False)
    salidas_corto = (salida_por_reversion_corto | salida_por_tiempo_corto).fillna(False)

    entradas_largo = entradas_largo.astype(bool)
    entradas_corto = entradas_corto.astype(bool)
    salidas_largo = salidas_largo.astype(bool)
    salidas_corto = salidas_corto.astype(bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto