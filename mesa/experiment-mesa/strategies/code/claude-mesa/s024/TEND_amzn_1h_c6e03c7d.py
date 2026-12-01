import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "v_frac": (0.5, 1.3, "float"),
    "g_atr": (0.1, 1.2, "float"),
    "atr_n": (20, 150, "int"),
}


def indicators(df, v_frac, g_atr, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]
    hour = df.index.hour

    is_h19 = (hour == 19)
    is_h16 = (hour == 16)
    is_h22 = (hour == 22)

    n = len(df)
    pos = np.arange(n)

    # Ancla de la manana: barra 3 posiciones antes de t tiene hora 16
    prev3_is_h16 = pd.Series(False, index=df.index)
    valid_shift = pos >= 3
    prev3_hour = np.full(n, -1)
    prev3_hour[valid_shift] = hour[pos[valid_shift] - 3]
    prev3_is_h16 = pd.Series(prev3_hour == 16, index=df.index)

    # avance de la manana por desplazamiento fijo de 3 barras
    close_shift3 = close.shift(3)
    G = close - close_shift3
    G = G.where(prev3_is_h16)

    # ATR simple: media rodante de (high-low) sobre atr_n barras cerradas hasta t inclusive
    tr = high - low
    A = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    # mediana rodante del volumen SOLO sobre la subserie de hora 19,
    # desplazada una posicion para excluir la barra actual
    vol_h19 = volume.where(is_h19)
    vol_h19_only = vol_h19.dropna()
    # mediana rodante de 60 ocurrencias sobre la subserie filtrada, shift(1)
    vm_on_h19_index = vol_h19_only.rolling(window=60, min_periods=60).median().shift(1)
    Vm = pd.Series(np.nan, index=df.index)
    Vm.loc[vm_on_h19_index.index] = vm_on_h19_index.values

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["is_h19"] = is_h19
    out["is_h22"] = is_h22
    out["prev3_is_h16"] = prev3_is_h16
    out["G"] = G
    out["A"] = A
    out["Vm"] = Vm
    out["volume"] = volume
    out["v_frac_thresh"] = v_frac * Vm
    out["g_atr_thresh"] = g_atr * A
    return out


def generate_signals(df, v_frac, g_atr, atr_n):
    ind = indicators(df, v_frac=v_frac, g_atr=g_atr, atr_n=atr_n)

    is_h19 = ind["is_h19"]
    prev3_is_h16 = ind["prev3_is_h16"]
    Vm = ind["Vm"]
    G = ind["G"]
    A = ind["A"]
    volume = ind["volume"]

    cond_anchor = prev3_is_h16
    cond_vm_exists = Vm.notna()
    cond_valley = volume <= (v_frac * Vm)
    cond_morning_move = G >= (g_atr * A)

    entries = is_h19 & cond_anchor & cond_vm_exists & cond_valley & cond_morning_move
    entries = entries.fillna(False)

    n = len(df)
    pos = np.arange(n)
    hour = ind["hour"].values

    exits = pd.Series(False, index=df.index)

    entry_positions = np.where(entries.values)[0]

    for ep in entry_positions:
        exit_pos = ep + 3
        if exit_pos < n:
            if hour[exit_pos] == 22:
                exits.iloc[exit_pos] = True
            else:
                # buscar ultima barra disponible de la misma sesion
                # la sesion termina cuando la hora deja de ser > hour[ep] creciente,
                # es decir buscamos la ultima barra antes de que la hora "reinicie"
                # (hora menor que la anterior) a partir de exit_pos hacia atras
                j = exit_pos
                # retroceder si ya se salio de la sesion (hora reinicio)
                while j > ep and hour[j] < hour[j - 1]:
                    j -= 1
                if j > ep:
                    exits.iloc[j] = True
                else:
                    # fallback: salir en la ultima barra disponible del dataframe
                    exits.iloc[min(exit_pos, n - 1)] = True
        else:
            # no hay barra 3 posiciones despues disponible: salir en la ultima barra del df
            exits.iloc[n - 1] = True

    return entries, exits