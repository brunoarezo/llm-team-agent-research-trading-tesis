import numpy as np
import pandas as pd

PARAM_SPACE = {
    "v_frac": (0.3, 1.5, "float"),
    "g_atr": (0.0, 0.6, "float"),
    "atr_n": (10, 150, "int"),
}

_MIDDAY_HOUR = 19          # hora de broker de la barra del valle de almuerzo (12:00-13:00 NY)
_MORNING_ANCHOR_HOUR = 16  # hora de broker que debe tener la barra 3 posiciones antes de t
_SESSION_CLOSE_HOUR = 22   # hora de broker de la barra de cierre de sesion
_VM_WINDOW = 60            # ventana de la mediana rodante sobre la subserie de hora 19
_HOLD_BARS = 3             # tenencia fija en barras


def _broker_hour(df):
    return pd.Series(df.index.hour, index=df.index)


def indicators(df, v_frac, g_atr, atr_n):
    hour = _broker_hour(df)
    is_midday = hour == _MIDDAY_HOUR

    # Mediana rodante del volumen SOLO sobre la subserie de barras de hora 19,
    # desplazada una posicion para que la barra actual no entre en su propia mediana.
    vol_midday_sub = df["volume"][is_midday]
    vm_sub = vol_midday_sub.rolling(window=_VM_WINDOW, min_periods=_VM_WINDOW).median().shift(1)
    vol_median_hour = pd.Series(np.nan, index=df.index)
    vol_median_hour.loc[vm_sub.index] = vm_sub.values

    # Avance de la manana por desplazamiento fijo de 3 barras, valido solo si
    # la barra 3 posiciones antes tiene hora de broker 16 (misma jornada).
    morning_advance = df["close"] - df["close"].shift(_HOLD_BARS)
    anchor_hour_shifted = hour.shift(_HOLD_BARS)
    morning_anchor_valid = anchor_hour_shifted == _MORNING_ANCHOR_HOUR

    # Rango medio rodante (ATR simple) sobre la serie completa.
    atr = (df["high"] - df["low"]).rolling(window=atr_n, min_periods=atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["broker_hour"] = hour
    out["is_midday_bar"] = is_midday
    out["volume"] = df["volume"]
    out["vol_median_hour"] = vol_median_hour
    out["vol_frac_ratio"] = df["volume"] / vol_median_hour
    out["morning_advance"] = morning_advance
    out["morning_anchor_valid"] = morning_anchor_valid
    out["atr"] = atr
    out["g_atr_ratio"] = morning_advance / atr
    out["v_frac_threshold"] = v_frac * vol_median_hour
    out["g_atr_threshold"] = g_atr * atr
    return out


def generate_signals(df, v_frac, g_atr, atr_n):
    ind = indicators(df, v_frac, g_atr, atr_n)
    hour = ind["broker_hour"]

    is_midday = ind["is_midday_bar"]
    anchor_ok = ind["morning_anchor_valid"]
    vm_exists = ind["vol_median_hour"].notna()
    volume_valley = df["volume"] <= (v_frac * ind["vol_median_hour"])
    morning_real = ind["morning_advance"] >= (g_atr * ind["atr"])
    atr_exists = ind["atr"].notna()

    entries = (
        is_midday
        & anchor_ok
        & vm_exists
        & atr_exists
        & volume_valley
        & morning_real
    )
    entries = entries.fillna(False)

    n = len(df)
    hour_vals = hour.values
    entries_vals = entries.values
    exits_vals = np.zeros(n, dtype=bool)

    entry_positions = np.flatnonzero(entries_vals)
    for pos in entry_positions:
        target = pos + _HOLD_BARS
        exit_pos = None
        if target < n and hour_vals[target] == _SESSION_CLOSE_HOUR:
            exit_pos = target
        else:
            # Buscar el ultimo bar de la misma sesion: mientras la hora de
            # broker siga creciendo respecto al bar anterior, seguimos en
            # la misma jornada; al primer retroceso, la sesion ya cerro.
            last_in_session = pos
            j = pos + 1
            while j < n and hour_vals[j] > hour_vals[j - 1]:
                last_in_session = j
                j += 1
            exit_pos = min(last_in_session, max(pos, n - 1))
            if exit_pos <= pos and pos < n - 1:
                exit_pos = pos + 1 if pos + 1 < n else pos

        if exit_pos is not None and 0 <= exit_pos < n and exit_pos > pos:
            exits_vals[exit_pos] = True

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits