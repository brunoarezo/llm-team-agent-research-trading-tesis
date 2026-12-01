import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_ventana": (14, 22, "int"),
    "factor_vol": (1.2, 3.2, "float"),
    "lookback_sesiones": (10, 50, "int"),
    "umbral_tercio": (0.20, 0.46, "float"),
    "hold_bars": (2, 10, "int"),
}


def indicators(df, hora_ventana, factor_vol, lookback_sesiones, umbral_tercio, hold_bars):
    # Ancla el parámetro de hora a la rejilla de 2h (0,2,4,...,22) sin mirar el dataset,
    # solo redondeando el propio parámetro.
    hora_objetivo = int(2 * round(hora_ventana / 2.0)) % 24

    ventana_mask = pd.Series(df.index.hour == hora_objetivo, index=df.index)

    rango = df["high"] - df["low"]
    rango_seguro = rango.where(rango > 0)
    pct_rango = (df["close"] - df["low"]) / rango_seguro  # posición del cierre en su rango

    # Mediana histórica de volumen SOLO sobre las barras de la ventana de liquidación,
    # usando exclusivamente sesiones pasadas (shift(1) sobre la subserie ya filtrada).
    vol_en_ventana = df["volume"].where(ventana_mask)
    min_periodos = max(3, lookback_sesiones // 3)
    mediana_hist = (
        vol_en_ventana.dropna()
        .rolling(window=lookback_sesiones, min_periods=min_periodos)
        .median()
        .shift(1)
    )
    mediana_hist = mediana_hist.reindex(df.index)

    vol_ratio = df["volume"] / mediana_hist

    cond_vol = ventana_mask & (vol_ratio > factor_vol)
    cond_tercio = ventana_mask & (pct_rango <= umbral_tercio)
    senal_ventana = (cond_vol & cond_tercio).fillna(False)

    nivel_high_ventana = df["high"].where(senal_ventana)

    out = pd.DataFrame(index=df.index)
    out["ventana_mask"] = ventana_mask.astype(float)
    out["pct_rango"] = pct_rango
    out["vol_ratio"] = vol_ratio
    out["senal_ventana"] = senal_ventana.astype(float)
    out["nivel_high_ventana"] = nivel_high_ventana
    return out


def generate_signals(df, hora_ventana, factor_vol, lookback_sesiones, umbral_tercio, hold_bars):
    ind = indicators(df, hora_ventana, factor_vol, lookback_sesiones, umbral_tercio, hold_bars)

    senal_ventana = ind["senal_ventana"].fillna(0).astype(bool)

    # Entrada en la primera barra 2h que abre DESPUÉS de la barra de ventana que disparó la señal.
    entries = senal_ventana.shift(1).fillna(False).astype(bool)

    # Máximo de la barra de ventana asociada a cada entrada (dato ya conocido al abrir la posición).
    nivel_ref_en_entrada = ind["nivel_high_ventana"].shift(1)
    nivel_ref = nivel_ref_en_entrada.where(entries)
    nivel_activo = nivel_ref.ffill(limit=hold_bars)

    # Salida por tiempo: hold_bars barras después de la entrada.
    exit_hold = entries.shift(hold_bars).fillna(False).astype(bool)

    # Salida anticipada: el precio recupera el máximo de la barra de la ventana de liquidación.
    exit_recovery = (df["high"] >= nivel_activo) & nivel_activo.notna()

    exits = (exit_hold | exit_recovery).fillna(False).astype(bool)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits