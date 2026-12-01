import numpy as np
import pandas as pd
import math

# ---------------------------------------------------------------------------
# Estrategia: Ruptura de volatilidad tras compresión de rango en NDX 2h
#
# Tesis: una compresión del rango realizado por debajo de lo que la
# volatilidad reciente (ATR) implicaría es acumulación silenciosa de
# posiciones/cobertura. Cuando el precio rompe al alza el máximo de ese
# rango comprimido, los vendedores de volatilidad/gamma corta deben
# recomprar cobertura en la dirección del movimiento, alimentando la
# continuación. Solo se opera en largo.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "n_comp": (5, 30, "int"),        # ventana del canal de Donchian / compresión
    "ventana_atr": (5, 30, "int"),   # ventana del ATR (rango verdadero medio)
    "factor_comp": (0.3, 2.0, "float"),  # umbral de compresión (múltiplo de ATR*sqrt(n))
    "stop_atr": (0.5, 4.0, "float"),     # stop de salida en múltiplos de ATR de entrada
    "hold_max": (5, 60, "int"),          # barras máximas en la operación
}


def _true_range(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, n_comp, ventana_atr, factor_comp, stop_atr, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de Donchian: máximo/mínimo de las n_comp barras QUE INCLUYEN la
    # barra actual como última barra cerrada del cálculo (se usará desplazado
    # una barra al construir las señales para no mirar la barra en curso).
    donchian_high = high.rolling(window=n_comp, min_periods=n_comp).max()
    donchian_low = low.rolling(window=n_comp, min_periods=n_comp).min()
    rango_realizado = donchian_high - donchian_low

    tr = _true_range(df)
    atr = tr.rolling(window=ventana_atr, min_periods=ventana_atr).mean()

    umbral_compresion = factor_comp * atr * math.sqrt(n_comp)
    compresion = (rango_realizado < umbral_compresion).astype(float)

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    out["rango_realizado"] = rango_realizado
    out["atr"] = atr
    out["umbral_compresion"] = umbral_compresion
    out["compresion"] = compresion
    out["close"] = close
    return out


def generate_signals(df, n_comp, ventana_atr, factor_comp, stop_atr, hold_max):
    ind = indicators(df, n_comp, ventana_atr, factor_comp, stop_atr, hold_max)

    close = df["close"]
    # Todo lo usado para decidir en la barra t proviene de barras cerradas
    # ANTERIORES a t (desplazadas una posición).
    prev_donchian_high = ind["donchian_high"].shift(1)
    prev_donchian_low = ind["donchian_low"].shift(1)
    prev_compresion = ind["compresion"].shift(1)
    atr = ind["atr"]

    entry_signal = (close > prev_donchian_high) & (prev_compresion == 1.0)
    entry_signal = entry_signal.fillna(False)

    valid_exit_ref = prev_donchian_low.notna()

    n = len(df)
    close_arr = close.to_numpy()
    prev_low_arr = prev_donchian_low.to_numpy()
    atr_arr = atr.to_numpy()
    entry_arr = entry_signal.to_numpy()
    valid_exit_arr = valid_exit_ref.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1

            exit_invalidacion = bool(
                valid_exit_arr[i] and close_arr[i] < prev_low_arr[i]
            )
            exit_stop = bool(
                (not np.isnan(entry_atr))
                and close_arr[i] < (entry_price - stop_atr * entry_atr)
            )
            exit_tiempo = bars_in_trade >= hold_max

            if exit_invalidacion or exit_stop or exit_tiempo:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_trade = 0
        else:
            if entry_arr[i] and not np.isnan(atr_arr[i]):
                entries[i] = True
                in_position = True
                entry_price = close_arr[i]
                entry_atr = atr_arr[i]
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits