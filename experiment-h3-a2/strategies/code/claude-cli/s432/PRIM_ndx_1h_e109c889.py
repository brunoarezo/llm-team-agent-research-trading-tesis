import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_apertura_us": (10, 16, "int"),
    "hora_cierre_us": (18, 23, "int"),
    "barras_antes_cierre": (1, 5, "int"),
    "umbral_ret": (0.1, 1.5, "float"),
    "vol_len": (60, 600, "int"),
}

# Límite de barras en espera cuando falta la primera barra de la sesión
# siguiente (festivo / hueco de datos). Fijo, no es parámetro libre.
_MAX_HOLD = 18


def indicators(df, hora_apertura_us, hora_cierre_us, barras_antes_cierre, umbral_ret, vol_len):
    hour = df.index.hour
    day = df.index.normalize()

    is_cash = (hour >= hora_apertura_us) & (hour < hora_cierre_us)
    is_cash = pd.Series(is_cash, index=df.index)

    # primera barra de contado de cada sesión (transición no-contado -> contado)
    first_cash_of_day = is_cash & (~is_cash.shift(1, fill_value=False))

    # apertura de la primera barra de contado del día, propagada causalmente
    # (ffill solo usa valores ya ocurridos, nunca futuros)
    first_open_raw = df["open"].where(is_cash & first_cash_of_day)
    day_open = first_open_raw.groupby(day).transform(lambda s: s.ffill())

    r_dia = df["close"] / day_open - 1.0

    bar_return = df["close"].pct_change()
    vol = bar_return.rolling(vol_len).std()

    elapsed = is_cash.astype(int).groupby(day).cumsum()
    s = vol * np.sqrt(elapsed.clip(lower=0))

    entry_hour = hora_cierre_us - barras_antes_cierre
    entry_hour_flag = pd.Series(hour == entry_hour, index=df.index)

    out = pd.DataFrame(
        {
            "is_cash": is_cash,
            "first_cash_of_day": first_cash_of_day,
            "day_open": day_open,
            "r_dia": r_dia,
            "bar_return": bar_return,
            "vol": vol,
            "elapsed": elapsed,
            "s": s,
            "entry_hour_flag": entry_hour_flag,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_apertura_us, hora_cierre_us, barras_antes_cierre, umbral_ret, vol_len):
    ind = indicators(df, hora_apertura_us, hora_cierre_us, barras_antes_cierre, umbral_ret, vol_len)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_cash = ind["is_cash"].to_numpy()
    first_cash_of_day = ind["first_cash_of_day"].to_numpy()
    r_dia = ind["r_dia"].to_numpy()
    s = ind["s"].to_numpy()
    entry_hour_flag = ind["entry_hour_flag"].to_numpy()
    day = df.index.normalize().to_numpy()
    close = df["close"].to_numpy()
    low = df["low"].to_numpy()

    entries_np = np.zeros(n, dtype=bool)
    exits_np = np.zeros(n, dtype=bool)

    in_position = False
    entry_day = None
    entry_low = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1

            # salida anticipada: el cierre se da la vuelta por debajo
            # del mínimo de la barra de entrada
            if close[i] < entry_low:
                exits_np[i] = True
                in_position = False
                continue

            # salida normal: primera barra de la siguiente sesión de contado
            if is_cash[i] and first_cash_of_day[i] and day[i] != entry_day:
                exits_np[i] = True
                in_position = False
                continue

            # red de seguridad si no aparece la siguiente sesión (festivo/hueco)
            if bars_held >= _MAX_HOLD:
                exits_np[i] = True
                in_position = False
                continue
        else:
            if is_cash[i] and entry_hour_flag[i]:
                r = r_dia[i]
                sv = s[i]
                if not np.isnan(r) and not np.isnan(sv) and sv > 0:
                    if r > umbral_ret * sv:
                        entries_np[i] = True
                        in_position = True
                        entry_day = day[i]
                        entry_low = low[i]
                        bars_held = 0

    entries = pd.Series(entries_np, index=df.index)
    exits = pd.Series(exits_np, index=df.index)
    return entries, exits