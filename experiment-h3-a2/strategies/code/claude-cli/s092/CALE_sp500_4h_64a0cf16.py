import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "hora_salida": (0, 23, "int"),
    "umbral_debil": (-0.05, 0.05, "float"),
    "tp_pct": (0.005, 0.05, "float"),
    "sl_pct": (0.005, 0.05, "float"),
}


def indicators(df, hora_entrada, hora_salida, umbral_debil, tp_pct, sl_pct):
    close = df["close"]
    dow = pd.Series(df.index.dayofweek, index=df.index)   # Mon=0 ... Sun=6
    hour = pd.Series(df.index.hour, index=df.index)

    # Bucket de 4h que "contiene" la hora objetivo (0,4,8,12,16,20)
    entry_bucket = int(hora_entrada - (hora_entrada % 4))
    exit_bucket = int(hora_salida - (hora_salida % 4))

    is_tuesday_bar = ((dow == 1) & (hour == entry_bucket)).astype(float)
    is_thursday_bar = ((dow == 3) & (hour == exit_bucket)).astype(float)

    # Cierre del lunes y del viernes previo, propagados solo hacia adelante
    # (ffill nunca usa valores futuros: en cada fila usa el último valor
    # conocido hasta esa fila inclusive).
    monday_close = close.where(dow == 0).ffill()
    friday_close = close.where(dow == 4).ffill()
    monday_return = monday_close / friday_close - 1.0

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow.astype(float)
    out["hour"] = hour.astype(float)
    out["monday_return"] = monday_return
    out["is_tuesday_bar"] = is_tuesday_bar
    out["is_thursday_bar"] = is_thursday_bar
    out["entry_bucket_hour"] = float(entry_bucket)
    out["exit_bucket_hour"] = float(exit_bucket)
    return out


def generate_signals(df, hora_entrada, hora_salida, umbral_debil, tp_pct, sl_pct):
    ind = indicators(df, hora_entrada, hora_salida, umbral_debil, tp_pct, sl_pct)
    close = df["close"]
    n = len(df)

    is_tuesday_bar = ind["is_tuesday_bar"].to_numpy().astype(bool)
    is_thursday_bar = ind["is_thursday_bar"].to_numpy().astype(bool)
    monday_return = ind["monday_return"].to_numpy()
    close_vals = close.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan

    for i in range(n):
        if not in_position:
            weak_filter = monday_return[i] < umbral_debil  # NaN -> False
            if is_tuesday_bar[i] and weak_filter:
                entries[i] = True
                in_position = True
                entry_price = close_vals[i]
            continue

        # En posición: evaluamos la barra actual (ya cerrada) contra el
        # precio de entrada, usando solo datos hasta el momento presente.
        open_return = close_vals[i] / entry_price - 1.0
        hit_tp = open_return >= tp_pct
        hit_sl = open_return <= -sl_pct
        scheduled_exit = is_thursday_bar[i]

        if hit_tp or hit_sl or scheduled_exit:
            exits[i] = True
            in_position = False
            entry_price = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits