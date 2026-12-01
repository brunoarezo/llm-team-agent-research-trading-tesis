import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_viernes": (14, 22, "int"),
    "hora_lunes": (0, 8, "int"),
    "n_vol": (6, 26, "int"),
    "k": (0.5, 3.0, "float"),
    "k_obj": (0.5, 3.0, "float"),
}


def _friday_session_return(df, hora_viernes):
    """Retorno acumulado desde el inicio de la sesion del viernes (hora 0)
    hasta la barra hora_viernes de cada viernes, usando solo datos ya
    conocidos en cada instante."""
    idx = df.index
    is_friday = idx.dayofweek == 4
    hour = idx.hour

    close = df["close"]
    # precio de apertura de la sesion de cada viernes (hora==0 de ese viernes)
    friday_open_mask = is_friday & (hour == 0)
    friday_open = close.where(friday_open_mask).groupby(idx.normalize()).transform("first")
    friday_open = friday_open.ffill()

    ret = close / friday_open - 1.0
    ret = ret.where(is_friday)
    return ret


def indicators(df, hora_viernes, hora_lunes, n_vol, k, k_obj):
    idx = df.index
    is_friday = idx.dayofweek == 4
    hour = idx.hour

    friday_ret = _friday_session_return(df, hora_viernes)

    # retorno de sesion del viernes evaluado justo en la barra hora_viernes
    slot_mask = is_friday & (hour == hora_viernes)
    friday_slot_ret = friday_ret.where(slot_mask)
    friday_slot_ret_ffill = friday_slot_ret.ffill()

    # serie semanal (una observacion por viernes) de ese retorno, para
    # construir la volatilidad historica sin usar el propio valor actual
    weekly_ret = friday_slot_ret.dropna()
    weekly_std = weekly_ret.rolling(window=n_vol, min_periods=max(3, n_vol // 2)).std()
    # desplazamos una semana para no incluir la observacion de la semana actual
    weekly_std_prev = weekly_std.shift(1)
    # reindexamos al indice horario completo, propagando el ultimo valor conocido
    vol_hist = weekly_std_prev.reindex(idx.union(weekly_std_prev.index)).sort_index()
    vol_hist = vol_hist.ffill()
    vol_hist = vol_hist.reindex(idx)

    out = pd.DataFrame(index=idx)
    out["friday_session_return"] = friday_ret
    out["friday_slot_return"] = friday_slot_ret_ffill
    out["vol_hist_sesion"] = vol_hist
    out["umbral_entrada"] = -k * vol_hist
    out["umbral_objetivo"] = k_obj * vol_hist
    out["is_friday_slot"] = slot_mask
    out["is_monday_slot"] = (idx.dayofweek == 0) & (hour == hora_lunes)
    return out


def generate_signals(df, hora_viernes, hora_lunes, n_vol, k, k_obj):
    ind = indicators(df, hora_viernes, hora_lunes, n_vol, k, k_obj)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    friday_slot = ind["is_friday_slot"]
    monday_slot = ind["is_monday_slot"]

    # --- Entrada: en la barra hora_viernes, si el retorno de sesion del
    # viernes es anomalamente negativo frente a la volatilidad historica ---
    entry_condition = friday_slot & (ind["friday_slot_return"] < ind["umbral_entrada"]) & ind["vol_hist_sesion"].notna()
    entries[entry_condition] = True

    # --- Salida ---
    # Precio de entrada = close de la barra de entrada. Se propaga hacia
    # adelante hasta que la posicion se cierra, sin usar datos futuros.
    entry_price = df["close"].where(entry_condition).ffill()
    # vol de referencia (la vigente en el momento de la entrada) propagada
    vol_ref = ind["vol_hist_sesion"].where(entry_condition).ffill()

    open_position = entry_condition.copy()
    in_pos = False
    entries_arr = entries.to_numpy()
    exits_arr = exits.to_numpy()
    monday_arr = monday_slot.to_numpy()
    close_arr = df["close"].to_numpy()
    entry_price_arr = entry_price.to_numpy()
    vol_ref_arr = vol_ref.to_numpy()

    for i in range(len(df)):
        if in_pos:
            cur_ret = close_arr[i] / entry_price_arr[i] - 1.0
            target_hit = (not np.isnan(vol_ref_arr[i])) and (cur_ret > k_obj * vol_ref_arr[i])
            if monday_arr[i] or target_hit:
                exits_arr[i] = True
                in_pos = False
        if entries_arr[i]:
            in_pos = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits