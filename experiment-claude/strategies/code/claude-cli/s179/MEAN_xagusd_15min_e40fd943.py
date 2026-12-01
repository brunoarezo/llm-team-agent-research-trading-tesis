import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_move": (0.5, 3.5, "float"),
    "n_vol": (10, 50, "int"),
    "pct_vol": (0.05, 0.5, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, k_move, n_vol, pct_vol, hold_max):
    close = df["close"]
    volume = df["volume"]

    # Retorno de la barra (sobre la barra ya cerrada, sin usar datos futuros)
    ret = close.pct_change()

    # Desviación típica de los retornos de las últimas n_vol barras (incluye la barra actual)
    vol_std = ret.rolling(n_vol, min_periods=n_vol).std()

    # Score de desplazamiento: retorno normalizado por la volatilidad reciente
    move_score = ret / vol_std

    # Umbral de actividad de tics: percentil pct_vol del volumen de las últimas n_vol barras
    vol_quantile = volume.rolling(n_vol, min_periods=n_vol).quantile(pct_vol)

    # Condiciones booleanas (expresadas como 0/1 para exponer la señal continua subyacente)
    displacement = (ret < -k_move * vol_std).astype(float)
    low_activity = (volume < vol_quantile).astype(float)
    raw_signal = ((displacement > 0) & (low_activity > 0)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol_std"] = vol_std
    out["move_score"] = move_score
    out["vol_quantile"] = vol_quantile
    out["displacement"] = displacement
    out["low_activity"] = low_activity
    out["raw_signal"] = raw_signal
    return out


def generate_signals(df, k_move, n_vol, pct_vol, hold_max):
    close = df["close"]
    volume = df["volume"]

    ret = close.pct_change()
    vol_std = ret.rolling(n_vol, min_periods=n_vol).std()
    vol_quantile = volume.rolling(n_vol, min_periods=n_vol).quantile(pct_vol)

    displacement = ret < -k_move * vol_std
    low_activity = volume < vol_quantile
    raw_signal = (displacement & low_activity).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    raw_vals = raw_signal.values

    in_position = False
    reference_price = None
    bars_held = 0
    pending_entry_ref = None  # referencia (close previo al desplazamiento) para abrir en la barra siguiente

    for i in range(n):
        # 1) gestionar salida de una posición ya abierta, usando la barra actual ya cerrada
        if in_position:
            bars_held += 1
            if close_vals[i] >= reference_price or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                reference_price = None
                bars_held = 0

        # 2) ejecutar entrada pendiente (decidida con la barra anterior) en la apertura de esta barra
        if pending_entry_ref is not None:
            if not in_position:
                entries.iloc[i] = True
                in_position = True
                reference_price = pending_entry_ref
                bars_held = 0
            pending_entry_ref = None

        # 3) evaluar si la barra actual (ya cerrada) dispara una entrada para la barra siguiente
        if raw_vals[i] and i - 1 >= 0:
            pending_entry_ref = close_vals[i - 1]

    return entries, exits