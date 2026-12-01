import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_sma": (48, 192, "int"),
    "k_umbral": (2.0, 4.5, "float"),
    "pct_regimen": (60.0, 90.0, "float"),
    "ventana_regimen": (1000, 3000, "int"),
    "hold_max": (24, 96, "int"),
}


def indicators(df, n_sma, k_umbral, pct_regimen, ventana_regimen, hold_max):
    n_sma = int(n_sma)
    ventana_regimen = int(ventana_regimen)
    hold_max = int(hold_max)

    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    rango_rel = (high - low) / close
    sma_rango = rango_rel.rolling(n_sma, min_periods=n_sma).mean()

    # percentil móvil histórico (usa solo pasado, min_periods para no adelantar)
    pct_regimen_frac = pct_regimen / 100.0
    percentil_movil = sma_rango.rolling(
        ventana_regimen, min_periods=max(n_sma, ventana_regimen // 5)
    ).quantile(pct_regimen_frac)

    cierre_bajo_pct = (close - low) / (high - low)
    cierre_bajo_pct = cierre_bajo_pct.replace([np.inf, -np.inf], np.nan)

    retorno_barra = close - open_

    es_cascada = (
        (rango_rel > k_umbral * sma_rango)
        & (retorno_barra < 0)
        & (cierre_bajo_pct < 0.5)
        & (sma_rango < percentil_movil)
    )

    out = pd.DataFrame(index=df.index)
    out["rango_rel"] = rango_rel
    out["sma_rango"] = sma_rango
    out["percentil_movil"] = percentil_movil
    out["cierre_bajo_pct"] = cierre_bajo_pct
    out["es_cascada"] = es_cascada.astype(bool)
    out["cascada_close"] = close.where(es_cascada)
    out["cascada_low"] = low.where(es_cascada)
    out["cascada_high"] = high.where(es_cascada)

    return out


def generate_signals(df, n_sma, k_umbral, pct_regimen, ventana_regimen, hold_max):
    n_sma = int(n_sma)
    ventana_regimen = int(ventana_regimen)
    hold_max = int(hold_max)

    ind = indicators(df, n_sma, k_umbral, pct_regimen, ventana_regimen, hold_max)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    es_cascada = ind["es_cascada"]

    # La barra de cascada es la barra PREVIA a la de confirmación/entrada.
    cascada_prev = es_cascada.shift(1).fillna(False).astype(bool)
    cascada_close_prev = ind["cascada_close"].shift(1)
    cascada_low_prev = ind["cascada_low"].shift(1)
    cascada_high_prev = ind["cascada_high"].shift(1)

    # Confirmación en la barra actual (siguiente a la cascada):
    # cierra por encima del cierre de la cascada y no hace mínimo inferior al mínimo de la cascada.
    confirma = (close > cascada_close_prev) & (low >= cascada_low_prev)

    entries = (cascada_prev & confirma).fillna(False).astype(bool)

    # Nivel de referencia de la cascada que originó cada entrada activa, propagado
    # hacia adelante mientras la posición esté conceptualmente abierta.
    nivel_high = cascada_high_prev.where(entries).ffill()
    nivel_low = cascada_low_prev.where(entries).ffill()

    # Barras transcurridas desde la entrada más reciente (sin usar futuro).
    idx_pos = pd.Series(np.arange(len(df)), index=df.index)
    idx_entrada = idx_pos.where(entries).ffill()
    barras_desde_entrada = (idx_pos - idx_entrada)

    hay_posicion_referencia = idx_entrada.notna()

    salida_tp = hay_posicion_referencia & (close >= nivel_high)
    salida_sl = hay_posicion_referencia & (close < nivel_low)
    salida_tiempo = hay_posicion_referencia & (barras_desde_entrada >= hold_max)

    exits = (salida_tp | salida_sl | salida_tiempo).fillna(False).astype(bool)

    # Evitar que la barra de entrada también dispare salida en el mismo instante
    # cuando el nivel de referencia coincide justo con el cierre de entrada.
    exits = exits & ~entries

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits