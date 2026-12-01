import numpy as np
import pandas as pd

PARAM_SPACE = {
    "thr_mom": (0.1, 2.0, "float"),
    "part_thr": (1.0, 1.6, "float"),
    "hold_max": (6, 48, "int"),
}


def indicators(df, thr_mom, part_thr, hold_max):
    close = df["close"]
    volume = df["volume"]

    # Momento normalizado por sigma (ventanas constantes, no optimizadas)
    mom = close / close.shift(30) - 1.0
    log_ret = np.log(close / close.shift(1))
    sigma1 = log_ret.rolling(60).std()
    z_mom = mom / (sigma1 * np.sqrt(30.0))

    # Expansion de participacion: cociente de dos ventanas multiplo de 6
    vol_ma_fast = volume.rolling(24).mean()
    vol_ma_slow = volume.rolling(96).mean()
    part = vol_ma_fast / vol_ma_slow

    # Media movil de salida (ventana constante, no parametro)
    sma20 = close.rolling(20).mean()

    out = pd.DataFrame(index=df.index)
    out["mom"] = mom
    out["sigma1"] = sigma1
    out["z_mom"] = z_mom
    out["vol_ma_fast"] = vol_ma_fast
    out["vol_ma_slow"] = vol_ma_slow
    out["part"] = part
    out["sma20"] = sma20
    return out


def generate_signals(df, thr_mom, part_thr, hold_max):
    ind = indicators(df, thr_mom, part_thr, hold_max)
    close = df["close"]

    z_mom = ind["z_mom"]
    part = ind["part"]
    sma20 = ind["sma20"]

    # Condiciones evaluadas sobre el cierre de la barra t (NaN -> False)
    raw_entry = (z_mom >= thr_mom) & (part >= part_thr)
    raw_entry = raw_entry.fillna(False)

    raw_exit_trend = (close < sma20).fillna(False)

    n = len(df)
    hours = df.index.hour

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_i = -1
    hold_max_int = int(round(hold_max))

    for i in range(n - 1):
        if not in_position:
            if raw_entry.iloc[i]:
                exec_i = i + 1
                if exec_i < n and hours[exec_i] == 0:
                    # Postergar a la apertura de la barra de 04:00, re-evaluando
                    # la condicion en el cierre de la barra de 00:00 (bar exec_i)
                    if exec_i + 1 < n and raw_entry.iloc[exec_i]:
                        exec_i = exec_i + 1
                    else:
                        exec_i = None
                if exec_i is not None and exec_i < n:
                    entries.iloc[exec_i] = True
                    in_position = True
                    entry_i = exec_i
        else:
            bars_since_entry = i - entry_i
            exit_trigger = bool(raw_exit_trend.iloc[i]) or (bars_since_entry >= hold_max_int)
            if exit_trigger:
                exec_i = i + 1
                if exec_i < n and hours[exec_i] == 0:
                    exec_i = exec_i + 1 if (exec_i + 1) < n else None
                if exec_i is not None and exec_i < n:
                    exits.iloc[exec_i] = True
                    in_position = False

    return entries, exits