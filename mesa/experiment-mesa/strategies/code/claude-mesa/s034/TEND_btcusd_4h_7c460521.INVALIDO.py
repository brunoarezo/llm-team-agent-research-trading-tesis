import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ctrl": (8, 24, "int"),
    "umbral_entrada": (0.50, 0.80, "float"),
    "umbral_salida": (0.20, 0.50, "float"),
    "hold_min": (1, 8, "int"),
}


def _cuota_ctrl(df, n_ctrl):
    """Serie continua: cuota de barras con clv>=0.50 entre las n_ctrl barras
    anteriores (inclusive), calculada SOLO sobre barras de hora != 0 y
    descartando barras con high == low. Reindexada al índice original;
    NaN donde no hay suficientes barras válidas o la barra es hora 0."""
    hours = df.index.hour
    valid_hour = hours != 0

    rng = df["high"] - df["low"]
    clv = (df["close"] - df["low"]) / rng
    clv = clv.where(rng > 0)  # NaN si high == low (se descarta)

    usable = valid_hour & clv.notna()

    ctrl_hit = (clv >= 0.50).astype(float)
    ctrl_hit_usable = ctrl_hit[usable]

    cuota_sub = ctrl_hit_usable.rolling(n_ctrl, min_periods=n_ctrl).mean()

    cuota_ctrl = pd.Series(np.nan, index=df.index)
    cuota_ctrl.loc[cuota_sub.index] = cuota_sub.values
    # solo tiene sentido en barras usables (hora != 0 y clv valido)
    cuota_ctrl = cuota_ctrl.where(usable)
    return clv, cuota_ctrl


def indicators(df, n_ctrl, umbral_entrada, umbral_salida, hold_min):
    clv, cuota_ctrl = _cuota_ctrl(df, n_ctrl)
    out = pd.DataFrame(index=df.index)
    out["clv"] = clv
    out["cuota_ctrl"] = cuota_ctrl
    return out


def generate_signals(df, n_ctrl, umbral_entrada, umbral_salida, hold_min):
    hours = df.index.hour
    valid_hour = hours != 0

    _, cuota_ctrl = _cuota_ctrl(df, n_ctrl)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Secuencia de posiciones (enteras) de las barras ejecutables (hora != 0).
    exec_positions = np.where(valid_hour.values)[0]

    in_position = False
    entry_pos = -1  # posicion (entera, sobre el indice completo) de la entrada

    cuota_vals = cuota_ctrl.values

    for pos in exec_positions:
        c = cuota_vals[pos]
        if np.isnan(c):
            continue

        if not in_position:
            if c >= umbral_entrada:
                entries.iloc[pos] = True
                in_position = True
                entry_pos = pos
        else:
            # cuantas barras ejecutables han transcurrido desde la entrada
            # (incluyendo la propia barra de entrada como 0)
            bars_since_entry = np.searchsorted(exec_positions, pos) - np.searchsorted(exec_positions, entry_pos)
            if bars_since_entry >= hold_min and c <= umbral_salida:
                exits.iloc[pos] = True
                in_position = False
                entry_pos = -1

    return entries, exits