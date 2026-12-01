import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (8, 23, "int"),
    "caida_fds_bps": (30, 250, "float"),
    "ventana_act": (2, 6, "int"),
    "hold_barras": (2, 10, "int"),
    "objetivo_bps": (80, 350, "float"),
}

_VENTANA_MED = 60  # fijo: ventana de mediana de volumen para detectar libro fino


def indicators(df, hora_entrada, caida_fds_bps, ventana_act, hold_barras, objetivo_bps):
    close = df["close"]
    volume = df["volume"]
    idx = df.index

    dow = idx.dayofweek  # viernes=4, sabado=5, domingo=6
    hour = idx.hour

    is_sunday = pd.Series(dow == 6, index=idx)
    hour_ok = pd.Series(hour >= hora_entrada, index=idx)

    # Retorno acumulado desde el cierre del viernes (close de la ultima barra con dow==4)
    friday_close = close.where(pd.Series(dow == 4, index=idx)).ffill()
    ret_from_friday_bps = (close - friday_close) / friday_close * 10000.0

    # Actividad reciente vs mediana historica -> firma de iliquidez
    vol_recent = volume.rolling(window=ventana_act, min_periods=ventana_act).mean()
    vol_median = volume.rolling(window=_VENTANA_MED, min_periods=ventana_act).median().shift(1)

    out = pd.DataFrame(index=idx)
    out["is_sunday"] = is_sunday.astype(float)
    out["hour_ok"] = hour_ok.astype(float)
    out["ret_from_friday_bps"] = ret_from_friday_bps
    out["vol_recent"] = vol_recent
    out["vol_median_prev"] = vol_median
    out["caida_fds_bps_param"] = float(caida_fds_bps)
    out["hold_barras_param"] = float(hold_barras)
    out["objetivo_bps_param"] = float(objetivo_bps)
    return out


def generate_signals(df, hora_entrada, caida_fds_bps, ventana_act, hold_barras, objetivo_bps):
    ind = indicators(df, hora_entrada, caida_fds_bps, ventana_act, hold_barras, objetivo_bps)
    close = df["close"]
    idx = df.index

    dow = idx.dayofweek
    is_sunday = ind["is_sunday"].astype(bool)
    hour_ok = ind["hour_ok"].astype(bool)
    ret_from_friday_bps = ind["ret_from_friday_bps"]
    vol_recent = ind["vol_recent"]
    vol_median_prev = ind["vol_median_prev"]

    caida_cond = ret_from_friday_bps < -float(caida_fds_bps)
    thin_book_cond = vol_recent < vol_median_prev

    entry_cond = is_sunday & hour_ok & caida_cond & thin_book_cond
    entry_cond = entry_cond.fillna(False)

    n = len(idx)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_cond_arr = entry_cond.to_numpy()
    close_arr = close.to_numpy()
    dow_arr = dow.to_numpy()

    in_position = False
    entry_price = np.nan
    entry_i = -1

    for i in range(n):
        if not in_position:
            if entry_cond_arr[i]:
                entries[i] = True
                in_position = True
                entry_price = close_arr[i]
                entry_i = i
        else:
            bars_held = i - entry_i
            ret_bps = (close_arr[i] - entry_price) / entry_price * 10000.0

            hit_hold = bars_held >= int(hold_barras)
            hit_target = ret_bps > float(objetivo_bps)
            is_monday_end = dow_arr[i] == 0 and (i == n - 1 or dow_arr[i + 1] != 0)

            if hit_hold or hit_target or is_monday_end:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_i = -1

    entries = pd.Series(entries, index=idx)
    exits = pd.Series(exits, index=idx)
    return entries, exits