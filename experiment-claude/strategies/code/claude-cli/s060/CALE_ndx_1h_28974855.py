import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (8, 16, "int"),
    "hora_salida": (8, 16, "int"),
    "umbral_ret": (-0.02, 0.0, "float"),
    "max_hold": (24, 72, "int"),
}


def indicators(df, hora_entrada, hora_salida, umbral_ret, max_hold):
    idx = df.index
    dow = idx.dayofweek
    hour = idx.hour

    close = df["close"]

    # Retorno del viernes previo: cierre viernes vs cierre jueves.
    # Se calcula tomando, para cada barra, el último cierre disponible
    # en jueves y en viernes usando solo información ya materializada
    # (ffill hacia adelante, nunca hacia atrás).
    is_thu = (dow == 3)
    is_fri = (dow == 4)

    thu_close = pd.Series(np.where(is_thu, close.values, np.nan), index=idx).ffill()
    fri_close = pd.Series(np.where(is_fri, close.values, np.nan), index=idx).ffill()

    friday_return = (fri_close - thu_close) / thu_close

    out = pd.DataFrame(index=idx)
    out["dow"] = dow
    out["hour"] = hour
    out["friday_return"] = friday_return
    out["thu_close"] = thu_close
    out["fri_close"] = fri_close

    return out


def generate_signals(df, hora_entrada, hora_salida, umbral_ret, max_hold):
    ind = indicators(df, hora_entrada, hora_salida, umbral_ret, max_hold)

    dow = ind["dow"]
    hour = ind["hour"]
    friday_return = ind["friday_return"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_monday_entry_hour = (dow == 0) & (hour == hora_entrada)
    is_wednesday_exit_hour = (dow == 2) & (hour == hora_salida)

    condicion_viernes = friday_return < umbral_ret

    raw_entries = is_monday_entry_hour & condicion_viernes

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    raw_entries_np = raw_entries.to_numpy()
    wed_exit_np = is_wednesday_exit_hour.to_numpy()

    in_position = False
    bars_held = 0
    entry_idx = -1

    for i in range(n):
        if in_position:
            bars_held += 1
            forced_exit = bars_held >= max_hold
            if wed_exit_np[i] or forced_exit:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                entry_idx = -1
        else:
            if raw_entries_np[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
                entry_idx = i

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits