import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Compresión del spread XAGUSD-XAUUSD tras beta divergente en jornadas de
# alta actividad.
#
# df_a  -> xagusd (plata)
# df_b  -> xauusd (oro)
#
# "Largo el spread"  = comprar xagusd, vender xauusd  (spread barato)
# "Corto el spread"  = vender xagusd, comprar xauusd  (spread caro)
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "ventana": (15, 80, "int"),          # M: ventana de retorno log acumulado
    "vent_vol": (100, 300, "int"),       # ventana de normalización (media/std) del spread
    "umbral_entrada": (1.2, 3.0, "float"),  # z-score de entrada
    "umbral_salida": (0.1, 1.0, "float"),   # z-score de reversión al centro (salida)
    "n_max_barras": (20, 120, "int"),    # tiempo máximo en barras dentro de la posición
}

# Reglas fijas de la idea original (no se optimizan, son parte de la definición
# de "actividad excepcional" y de "ruptura estructural")
_ACT_LOOKBACK = 5      # barras recientes de volumen de tics a promediar
_ACT_WINDOW = 250      # ventana histórica para el cuartil de actividad
_ACT_QUANTILE = 0.75   # cuartil superior
_RUPTURA_MULT = 1.75   # umbral_ruptura = _RUPTURA_MULT * umbral_entrada (p.ej. 2.0 -> 3.5)


def _bars_since_true(flag: pd.Series) -> pd.Series:
    """Número de barras transcurridas desde el último True (causal, sin fuga)."""
    idx = pd.Series(np.arange(len(flag)), index=flag.index, dtype="float64")
    idx_evento = idx.where(flag.fillna(False), np.nan)
    ultimo_evento = idx_evento.ffill()
    distancia = idx - ultimo_evento
    return distancia  # NaN mientras no haya ocurrido ningún evento previo


def indicators(df_a, df_b, ventana, vent_vol, umbral_entrada, umbral_salida, n_max_barras):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = np.log(close_a).diff()
    ret_b = np.log(close_b).diff()

    # Retorno log acumulado (trailing) sobre ventana M
    cumret_a = ret_a.rolling(ventana).sum()
    cumret_b = ret_b.rolling(ventana).sum()

    # Spread crudo: xagusd - 2 * xauusd (beta ~2x de la plata frente al oro)
    spread_raw = cumret_a - 2.0 * cumret_b

    # Normalización del propio spread por su volatilidad histórica (z-score)
    spread_media = spread_raw.rolling(vent_vol).mean()
    spread_std = spread_raw.rolling(vent_vol).std()
    z_spread = (spread_raw - spread_media) / spread_std.replace(0.0, np.nan)

    umbral_ruptura = _RUPTURA_MULT * umbral_entrada

    # Condición de actividad excepcional: volumen de tics de xagusd (5 barras)
    # en el cuartil superior de las últimas 250 barras (todo trailing, causal)
    vol_a_reciente = df_a["volume"].rolling(_ACT_LOOKBACK).mean()
    vol_a_umbral = vol_a_reciente.rolling(_ACT_WINDOW).quantile(_ACT_QUANTILE)
    actividad_alta = vol_a_reciente >= vol_a_umbral

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["cumret_a"] = cumret_a
    out["cumret_b"] = cumret_b
    out["spread_raw"] = spread_raw
    out["spread_media"] = spread_media
    out["spread_std"] = spread_std
    out["z_spread"] = z_spread
    out["umbral_ruptura"] = umbral_ruptura
    out["vol_a_reciente"] = vol_a_reciente
    out["vol_a_umbral"] = vol_a_umbral
    out["actividad_alta"] = actividad_alta.fillna(False)

    return out


def generate_signals(df_a, df_b, ventana, vent_vol, umbral_entrada, umbral_salida, n_max_barras):
    ind = indicators(df_a, df_b, ventana, vent_vol, umbral_entrada, umbral_salida, n_max_barras)

    z = ind["z_spread"]
    actividad = ind["actividad_alta"]
    umbral_ruptura = umbral_entrada * _RUPTURA_MULT

    # --- Entradas ---
    # Se exige que |z| esté entre el umbral de entrada y el de ruptura: si ya
    # está más allá de la ruptura no se entra (es un régimen distinto, no una
    # oportunidad de reversión).
    entradas_largo = (z <= -umbral_entrada) & (z > -umbral_ruptura) & actividad
    entradas_corto = (z >= umbral_entrada) & (z < umbral_ruptura) & actividad

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    # --- Salidas ---
    # 1) Reversión hacia el centro
    salida_reversion_largo = z >= -umbral_salida
    salida_reversion_corto = z <= umbral_salida

    # 2) Ruptura estructural (el spread se extiende más allá, no revierte)
    salida_ruptura_largo = z <= -umbral_ruptura
    salida_ruptura_corto = z >= umbral_ruptura

    # 3) Salida por tiempo: barras transcurridas desde la última señal de
    # entrada de cada lado, sin usar información futura.
    barras_desde_entrada_largo = _bars_since_true(entradas_largo)
    barras_desde_entrada_corto = _bars_since_true(entradas_corto)
    salida_tiempo_largo = barras_desde_entrada_largo >= n_max_barras
    salida_tiempo_corto = barras_desde_entrada_corto >= n_max_barras

    salidas_largo = (
        salida_reversion_largo.fillna(False)
        | salida_ruptura_largo.fillna(False)
        | salida_tiempo_largo.fillna(False)
    )
    salidas_corto = (
        salida_reversion_corto.fillna(False)
        | salida_ruptura_corto.fillna(False)
        | salida_tiempo_corto.fillna(False)
    )

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto