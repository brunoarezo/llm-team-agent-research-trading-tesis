import numpy as np
import pandas as pd

# --- Parámetros libres de la estrategia ---
# D        : nº de barras de la ventana de caída/pico de actividad (lookback)
# d_thr    : caída acumulada mínima en unidades de ATR para considerar "liquidación forzada"
# v_hi     : múltiplo sobre el volumen medio que debió alcanzar el pico de tics dentro de la ventana
# v_lo     : múltiplo (por debajo) sobre el volumen medio que debe mostrar la última barra cerrada (oferta agotada)
# hold_max : nº máximo de barras que se mantiene la posición si no salta ninguna otra salida
PARAM_SPACE = {
    "D": (3, 15, "int"),
    "d_thr": (1.0, 4.0, "float"),
    "v_hi": (1.5, 4.0, "float"),
    "v_lo": (0.2, 0.9, "float"),
    "hold_max": (10, 60, "int"),
}

# Constantes fijas internas (no son parámetros libres porque no se optimizan):
_ATR_N = 14        # periodo del ATR usado para normalizar la caída
_VOL_WINDOW = 20    # ventana para la media de volumen de tics de referencia


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, D, d_thr, v_hi, v_lo, hold_max):
    # hold_max no participa en los indicadores continuos (solo gobierna la
    # duración máxima de la salida), pero se declara para respetar el contrato.
    close = df["close"]
    high = df["high"]
    volume = df["volume"]

    tr = _true_range(df)
    atr = tr.rolling(_ATR_N, min_periods=_ATR_N).mean()
    atr_safe = atr.where(atr > 0, np.nan)

    # Retorno acumulado de las últimas D barras (barra actual vs D barras atrás),
    # expresado en unidades de ATR: valores muy negativos => caída fuerte.
    cum_ret_atr = (close - close.shift(D)) / atr_safe

    # Volumen medio de referencia (últimas _VOL_WINDOW barras, trailing).
    vol_avg = volume.rolling(_VOL_WINDOW, min_periods=_VOL_WINDOW).mean()
    vol_avg_safe = vol_avg.where(vol_avg > 0, np.nan)

    # Pico de volumen dentro de la ventana de caída (D barras) respecto a la media.
    vol_max_D = volume.rolling(D, min_periods=D).max()
    vol_hi_ratio = vol_max_D / vol_avg_safe

    # Volumen de la última barra cerrada respecto a la media (colapso de actividad).
    vol_lo_ratio = volume / vol_avg_safe

    # Máximo del rango (high) de las D barras de la caída: nivel de recuperación
    # que, al ser superado por el cierre, confirma que la presión ya se disipó.
    roll_high_D = high.rolling(D, min_periods=D).max()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["cum_ret_atr"] = cum_ret_atr
    out["vol_avg"] = vol_avg
    out["vol_hi_ratio"] = vol_hi_ratio
    out["vol_lo_ratio"] = vol_lo_ratio
    out["roll_high_D"] = roll_high_D
    return out


def generate_signals(df, D, d_thr, v_hi, v_lo, hold_max):
    ind = indicators(df, D, d_thr, v_hi, v_lo, hold_max)

    close = df["close"].to_numpy()
    volume = df["volume"].to_numpy()

    cum_ret_atr = ind["cum_ret_atr"].to_numpy()
    vol_hi_ratio = ind["vol_hi_ratio"].to_numpy()
    vol_lo_ratio = ind["vol_lo_ratio"].to_numpy()
    roll_high_D = ind["roll_high_D"].to_numpy()
    vol_avg = ind["vol_avg"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_exit_high = np.nan  # roll_high_D vigente en el momento de la entrada
    bars_held = 0

    for i in range(n):
        if not in_position:
            cond_drop = cum_ret_atr[i] < -d_thr
            cond_spike = vol_hi_ratio[i] > v_hi
            cond_collapse = vol_lo_ratio[i] < v_lo

            if cond_drop and cond_spike and cond_collapse and not np.isnan(roll_high_D[i]):
                entries[i] = True
                in_position = True
                entry_price = close[i]
                entry_exit_high = roll_high_D[i]
                bars_held = 0
        else:
            bars_held += 1

            recovered = close[i] > entry_exit_high
            in_profit = close[i] > entry_price
            volume_back = (not np.isnan(vol_avg[i])) and volume[i] > vol_avg[i]
            time_out = bars_held >= hold_max

            if recovered or (volume_back and in_profit) or time_out:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_exit_high = np.nan
                bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s