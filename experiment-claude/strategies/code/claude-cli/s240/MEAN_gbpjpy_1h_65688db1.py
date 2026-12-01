import pandas as pd
import numpy as np

# Hora de servidor (aprox.) del cierre de Nueva York / inicio de la ventana
# nocturna asiática. Es una constante estructural del mercado (no un parámetro
# libre): fija el ancla temporal de la sesión, no una magnitud a optimizar.
HORA_INI_VENTANA = 21

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "desv_k": (0.2, 3.0, "float"),
    "stop_k": (0.3, 4.0, "float"),
    "ma_largo": (20, 300, "int"),
    "hora_fin": (0, 23, "int"),
}


def _ventana_nocturna(index, hora_ini, hora_fin):
    """Máscara booleana True en las barras de la ventana [hora_ini, hora_fin),
    soportando el cruce de medianoche (hora_ini > hora_fin)."""
    hour = pd.Series(index.hour, index=index)
    if hora_ini <= hora_fin:
        return (hour >= hora_ini) & (hour < hora_fin)
    else:
        return (hour >= hora_ini) | (hour < hora_fin)


def indicators(df, atr_n, desv_k, stop_k, ma_largo, hora_fin):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    hora_fin_i = int(round(hora_fin)) % 24
    hora_ini_i = HORA_INI_VENTANA % 24

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=int(atr_n), min_periods=int(atr_n)).mean()

    sma = close.rolling(window=int(ma_largo), min_periods=int(ma_largo)).mean()

    rng = (high - low)
    close_pos = (close - low) / rng.replace(0.0, np.nan)

    is_window = _ventana_nocturna(df.index, hora_ini_i, hora_fin_i)
    is_window_prev = is_window.shift(1).fillna(False).astype(bool)
    is_window_start = is_window & (~is_window_prev)

    # ref = close de la última barra de NY (barra cerrada justo antes de que
    # empiece la ventana). ATRd = ATR medido en esa misma barra ref.
    # Ambos se fijan solo al comenzar la ventana (usando datos ya cerrados,
    # shift(1)) y se mantienen constantes (ffill causal) mientras dura.
    ref_raw = close.shift(1)
    atr_ref_raw = atr.shift(1)

    ref = pd.Series(np.where(is_window_start, ref_raw, np.nan), index=df.index).ffill()
    atr_ref = pd.Series(np.where(is_window_start, atr_ref_raw, np.nan), index=df.index).ffill()

    dist_atr = (close - ref) / atr_ref.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "atr": atr,
            "sma": sma,
            "ref": ref,
            "atr_ref": atr_ref,
            "close_pos": close_pos,
            "dist_atr": dist_atr,
            "is_window": is_window.astype(int),
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, desv_k, stop_k, ma_largo, hora_fin):
    ind = indicators(df, atr_n, desv_k, stop_k, ma_largo, hora_fin)

    n = len(df)
    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    ref = ind["ref"].to_numpy()
    atr_ref = ind["atr_ref"].to_numpy()
    sma = ind["sma"].to_numpy()
    dist_atr = ind["dist_atr"].to_numpy()
    close_pos = ind["close_pos"].to_numpy()
    is_window = ind["is_window"].to_numpy().astype(bool)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_low = np.nan
    entry_atr_ref = np.nan

    for i in range(n):
        if in_position:
            was_window = is_window[i - 1] if i > 0 else is_window[i]
            # (2) el flujo real de Londres ya entró: primera barra cerrada
            # fuera de la ventana tras haber estado dentro de ella.
            cond_tiempo = (not is_window[i]) and was_window
            # (1) la prima de inventario se devolvió por completo.
            cond_tp = (not np.isnan(ref[i])) and close[i] >= ref[i]
            # (3) invalidación: el desplazamiento era informado.
            cond_sl = (not np.isnan(entry_atr_ref)) and (
                close[i] < (entry_low - stop_k * entry_atr_ref)
            )

            if cond_tp or cond_tiempo or cond_sl:
                exits[i] = True
                in_position = False
                entry_low = np.nan
                entry_atr_ref = np.nan
        else:
            if is_window[i]:
                cond_a = (not np.isnan(dist_atr[i])) and (dist_atr[i] < -desv_k)
                cond_b = (not np.isnan(close_pos[i])) and (close_pos[i] > 0.5)
                cond_c = (not np.isnan(sma[i])) and (close[i] > sma[i])

                if cond_a and cond_b and cond_c:
                    entries[i] = True
                    in_position = True
                    entry_low = low[i]
                    entry_atr_ref = atr_ref[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s