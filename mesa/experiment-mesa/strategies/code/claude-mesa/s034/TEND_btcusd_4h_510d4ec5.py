import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ctrl": (8, 24, "int"),
    "umbral_entrada": (0.52, 0.72, "float"),
    "umbral_salida": (0.30, 0.50, "float"),
    "hold_max": (6, 18, "int"),
}

HOLD_MIN = 2


def _cuota_cierres_altos(df, n_ctrl):
    rango = df["high"] - df["low"]
    clv = (df["close"] - df["low"]) / rango.replace(0.0, np.nan)
    clv = clv.fillna(0.50)
    alto = (clv >= 0.50).astype(float)
    cuota = alto.rolling(window=n_ctrl, min_periods=n_ctrl).mean()
    return cuota


def indicators(df, n_ctrl, umbral_entrada, umbral_salida, hold_max):
    cuota = _cuota_cierres_altos(df, n_ctrl)
    out = pd.DataFrame(index=df.index)
    out["cuota"] = cuota
    out["umbral_entrada_line"] = umbral_entrada
    out["umbral_salida_line"] = umbral_salida
    return out


def generate_signals(df, n_ctrl, umbral_entrada, umbral_salida, hold_max):
    cuota = _cuota_cierres_altos(df, n_ctrl)
    hora = df.index.hour

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    cuota_vals = cuota.to_numpy()
    hora_vals = np.asarray(hora)

    in_position = False
    entry_idx = -1

    for t in range(n):
        if not in_position:
            if (
                hora_vals[t] != 0
                and not np.isnan(cuota_vals[t])
                and cuota_vals[t] >= umbral_entrada
            ):
                entries[t] = True
                in_position = True
                entry_idx = t
        else:
            k = t - entry_idx
            if hora_vals[t] != 0 and k >= HOLD_MIN:
                cond_salida = (not np.isnan(cuota_vals[t]) and cuota_vals[t] <= umbral_salida) or (
                    k >= hold_max
                )
                if cond_salida:
                    exits[t] = True
                    in_position = False
                    entry_idx = -1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits