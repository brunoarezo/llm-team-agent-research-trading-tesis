import pandas as pd
import numpy as np

# --- Constantes del mecanismo (no son ejes libres) ---
ENTRY_HOUR = 18      # hora de broker del valle del almuerzo (11:00-13:00 NY)
MORNING_HOUR = 14    # hora de broker de la primera barra de la sesion
EXIT_HOUR = 22        # hora de broker del cierre de la campana
MEDIAN_WINDOW = 60    # ventana de la mediana rodante de volumen (ocurrencias de hora 18)
G_LAG = 2             # desplazamiento fijo para el avance de la manana (close[t]-close[t-2])
HOLD_BARS = 2         # tenencia fija en barras

PARAM_SPACE = {
    "v_frac": (0.5, 1.5, "float"),
    "g_atr": (0.02, 0.6, "float"),
    "atr_n": (10, 150, "int"),
}


def indicators(df, v_frac, g_atr, atr_n):
    hour = pd.Series(df.index.hour, index=df.index)

    is_entry_hour = hour == ENTRY_HOUR

    # Vm: mediana rodante de volumen calculada SOLO sobre la subserie de
    # barras de hora 18, desplazada 1 posicion para que la barra actual no
    # entre en su propia mediana.
    vol_entry_hour = df["volume"].where(is_entry_hour).dropna()
    vm_sub = (
        vol_entry_hour.rolling(MEDIAN_WINDOW, min_periods=MEDIAN_WINDOW)
        .median()
        .shift(1)
    )
    vm = vm_sub.reindex(df.index)

    # G: avance de la manana por desplazamiento fijo de G_LAG barras.
    g = df["close"] - df["close"].shift(G_LAG)

    # A: media rodante de (high - low) sobre la serie completa.
    true_range = df["high"] - df["low"]
    atr = true_range.rolling(atr_n, min_periods=atr_n).mean()

    # La barra situada G_LAG posiciones antes de t debe tener hora de broker 14,
    # lo que ancla la manana a la misma sesion.
    hour_lag = hour.shift(G_LAG)
    morning_anchor_ok = hour_lag == MORNING_HOUR

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["is_entry_hour"] = is_entry_hour
    out["morning_anchor_ok"] = morning_anchor_ok
    out["vm"] = vm
    out["g"] = g
    out["atr"] = atr
    out["valley_threshold"] = v_frac * vm
    out["momentum_threshold"] = g_atr * atr
    out["volume"] = df["volume"]
    return out


def generate_signals(df, v_frac, g_atr, atr_n):
    ind = indicators(df, v_frac, g_atr, atr_n)

    vm = ind["vm"]
    atr = ind["atr"]
    g = ind["g"]

    valid = ind["is_entry_hour"] & ind["morning_anchor_ok"] & vm.notna() & atr.notna()

    valley_cond = df["volume"] <= (v_frac * vm)   # valle de participacion
    momentum_cond = g >= (g_atr * atr)             # avance real de la manana

    entry_cond = valid & valley_cond & momentum_cond
    entries = entry_cond.fillna(False).astype(bool)

    # Salida: tenencia fija de HOLD_BARS barras tras cada entrada; si la
    # sesion no llega a HOLD_BARS barras despues, se usa la ultima barra
    # disponible (nunca se mira hacia adelante fuera de lo ya conocido).
    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.to_numpy())
    for pos in entry_positions:
        exit_pos = pos + HOLD_BARS
        if exit_pos >= n:
            exit_pos = n - 1
        exits.iloc[exit_pos] = True

    return entries, exits