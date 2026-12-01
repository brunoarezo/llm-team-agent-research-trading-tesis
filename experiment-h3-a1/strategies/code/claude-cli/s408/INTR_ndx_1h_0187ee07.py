import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_solape": (10, 18, "int"),
    "ventana_horas": (1, 6, "int"),
    "umbral_previo": (0.0005, 0.006, "float"),
    "hold_bars": (1, 5, "int"),
    "n_dias": (10, 60, "int"),
}


def indicators(df, hora_solape, ventana_horas, umbral_previo, hold_bars, n_dias):
    idx = df.index
    hours = idx.hour

    is_solape = pd.Series(hours == hora_solape, index=idx)

    # Ventana previa: las `ventana_horas` barras CERRADAS inmediatamente
    # anteriores a la barra actual. shift(k) con k>0 solo mira al pasado.
    window_open = df["open"].shift(ventana_horas)
    window_close = df["close"].shift(1)
    ret_previo = window_close / window_open - 1.0

    # Volumen acumulado de esa misma ventana previa (causal).
    window_vol = df["volume"].shift(1).rolling(window=ventana_horas, min_periods=ventana_horas).sum()

    # Mediana histórica del volumen de ventana, calculada SOLO sobre
    # ocurrencias pasadas de la franja de solape (días anteriores),
    # nunca sobre el valor del día actual ni sobre barras futuras.
    sol_window_vol = window_vol.where(is_solape)
    sol_series = sol_window_vol[is_solape]
    vol_mediana_hist = sol_series.shift(1).rolling(window=n_dias, min_periods=max(5, n_dias // 2)).median()
    vol_mediana_prev = vol_mediana_hist.reindex(idx)

    act_baja = (window_vol < vol_mediana_prev) & is_solape

    out = pd.DataFrame(index=idx)
    out["is_solape"] = is_solape.astype(float)
    out["ret_previo"] = ret_previo
    out["window_open"] = window_open
    out["window_close"] = window_close
    out["window_vol"] = window_vol
    out["vol_mediana_prev"] = vol_mediana_prev
    out["act_baja"] = act_baja.astype(float)

    return out


def generate_signals(df, hora_solape, ventana_horas, umbral_previo, hold_bars, n_dias):
    ind = indicators(df, hora_solape, ventana_horas, umbral_previo, hold_bars, n_dias)

    is_solape = ind["is_solape"] > 0.5
    ret_previo = ind["ret_previo"]
    act_baja = ind["act_baja"] > 0.5
    window_open = ind["window_open"]

    entries = (is_solape & (ret_previo < -umbral_previo) & act_baja).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    day_arr = df.index.normalize().values  # fecha de cada barra (sin hora)
    closes = df["close"].values
    wopen_vals = window_open.values

    entry_positions = np.flatnonzero(entries.to_numpy())

    for pos in entry_positions:
        entry_day = day_arr[pos]
        wopen = wopen_vals[pos]
        if not np.isfinite(wopen):
            continue

        exit_pos = pos
        reached_any = False
        early_exit = False

        for k in range(1, hold_bars + 1):
            cand = pos + k
            if cand >= n or day_arr[cand] != entry_day:
                break
            exit_pos = cand
            reached_any = True
            if closes[cand] > wopen:
                early_exit = True
                break

        if not reached_any:
            # No hay barras de la misma sesión disponibles: cerrar en la
            # siguiente barra existente (fallback), sin arrastre real de tesis.
            exit_pos = min(pos + 1, n - 1)

        exits.iloc[exit_pos] = True

    return entries, exits