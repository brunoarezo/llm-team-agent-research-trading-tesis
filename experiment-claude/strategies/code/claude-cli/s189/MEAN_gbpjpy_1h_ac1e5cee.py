import numpy as np
import pandas as pd

# --- Constantes fijas (no son parámetros libres: no se optimizan) ---
# Ventana horaria de baja liquidez asiática / pre-Londres (hora UTC del cierre de la barra).
ASIAN_SESSION_START_HOUR = 0
ASIAN_SESSION_END_HOUR = 7  # inclusive -> horas 0,1,...,7 UTC

# Gestión de salida no optimizable: horizonte máximo de inventario y stop de invalidación.
HOLD_MAX_BARS = 24     # 1 día de barras 1h: si no revierte en ese horizonte, no era ruido de inventario
STOP_ATR_MULT = 1.5    # corte de perdedoras en múltiplos de ATR


PARAM_SPACE = {
    "n_ext": (4, 14, "int"),        # nº de barras del recorrido de extensión
    "atr_period": (7, 21, "int"),   # periodo del ATR usado para normalizar
    "ext_min": (0.5, 2.5, "float"), # umbral de extensión normalizada (en unidades de ATR*sqrt(n_ext))
    "conf_frac": (0.3, 0.7, "float"),  # fracción mínima del rango que confirma absorción
    "exit_frac": (0.3, 1.2, "float"),  # objetivo de recuperación en múltiplos de ATR
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, n_ext, atr_period, ext_min, conf_frac, exit_frac):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    true_range = _true_range(df)
    atr = true_range.rolling(atr_period, min_periods=atr_period).mean()

    # Extensión normalizada por volatilidad sobre los últimos n_ext cierres cerrados.
    denom = atr * np.sqrt(n_ext)
    denom_safe = denom.where(denom > 0)
    ext = (close - close.shift(n_ext)) / denom_safe

    # Confirmación de absorción: dónde cierra la barra dentro de su propio rango.
    bar_range = (high - low)
    bar_range_safe = bar_range.where(bar_range > 0)
    confirm_frac = (close - low) / bar_range_safe
    confirm_frac = confirm_frac.fillna(0.0)

    hour = pd.Series(df.index.hour, index=df.index)
    session_ok = ((hour >= ASIAN_SESSION_START_HOUR) & (hour <= ASIAN_SESSION_END_HOUR)).astype(float)

    out = pd.DataFrame(
        {
            "true_range": true_range,
            "atr": atr,
            "ext": ext,
            "confirm_frac": confirm_frac,
            "session_ok": session_ok,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_ext, atr_period, ext_min, conf_frac, exit_frac):
    ind = indicators(df, n_ext, atr_period, ext_min, conf_frac, exit_frac)

    ext = ind["ext"]
    confirm_frac = ind["confirm_frac"]
    atr = ind["atr"]
    session_ok = ind["session_ok"] > 0.5

    # Extensión bajista fuerte + la barra actual ya no cierra en mínimos + franja horaria objetivo.
    raw_entry = (ext < -ext_min) & (confirm_frac >= conf_frac) & session_ok
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = df["close"].values
    atr_vals = atr.values
    raw_entry_vals = raw_entry.values

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            c = close_vals[i]
            target = entry_price + exit_frac * entry_atr
            stop = entry_price - STOP_ATR_MULT * entry_atr

            if c >= target or c <= stop or bars_in_trade >= HOLD_MAX_BARS:
                exits.iat[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_trade = 0
            continue

        if raw_entry_vals[i] and not np.isnan(atr_vals[i]) and atr_vals[i] > 0:
            entries.iat[i] = True
            in_position = True
            entry_price = close_vals[i]
            entry_atr = atr_vals[i]
            bars_in_trade = 0

    return entries, exits