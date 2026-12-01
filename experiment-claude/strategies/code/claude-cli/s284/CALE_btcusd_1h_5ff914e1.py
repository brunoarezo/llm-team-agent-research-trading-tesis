import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "umbral_ret": (-0.02, 0.02, "float"),
    "hold_bars": (1, 24, "int"),
    "take_pct": (0.005, 0.05, "float"),
}


def _weekend_return(df):
    # Retorno del fin de semana ya cerrado: desde el último cierre del
    # viernes hasta el último cierre disponible del domingo (o el cierre
    # más reciente si aún no hubo domingo), usando solo barras cerradas
    # anteriores a la barra actual.
    dow = df.index.dayofweek  # lunes=0 ... domingo=6

    close = df["close"]
    # Último cierre de viernes conocido hasta el momento (inclusive), sin
    # mirar al futuro: para cada barra, el cierre de viernes vigente es el
    # último viernes cuyo cierre ya ocurrió.
    is_friday = pd.Series(dow == 4, index=df.index)
    friday_close = close.where(is_friday)
    friday_close = friday_close.ffill()

    # Último cierre de domingo conocido hasta el momento (inclusive).
    is_sunday = pd.Series(dow == 6, index=df.index)
    sunday_close = close.where(is_sunday)
    sunday_close = sunday_close.ffill()

    weekend_ret = (sunday_close - friday_close) / friday_close
    return weekend_ret, friday_close, sunday_close


def indicators(df, hora_entrada, umbral_ret, hold_bars, take_pct):
    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    weekend_ret, friday_close, sunday_close = _weekend_return(df)

    # Se usa el retorno de fin de semana ya conocido en la barra ANTERIOR
    # a la actual, garantizando que la condición se basa en información
    # completamente cerrada antes de la barra de entrada.
    weekend_ret_prev = weekend_ret.shift(1)

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow
    out["hour"] = hour
    out["friday_close"] = friday_close
    out["sunday_close"] = sunday_close
    out["weekend_ret"] = weekend_ret
    out["weekend_ret_prev"] = weekend_ret_prev
    out["is_monday_hour"] = ((dow == 0) & (hour == hora_entrada)).astype(int)
    out["condition_met"] = (weekend_ret_prev < umbral_ret).astype(int)
    return out


def generate_signals(df, hora_entrada, umbral_ret, hold_bars, take_pct):
    ind = indicators(df, hora_entrada, umbral_ret, hold_bars, take_pct)

    is_monday_hour = ind["is_monday_hour"] == 1
    condition_met = ind["condition_met"] == 1

    entries = (is_monday_hour & condition_met).fillna(False)
    entries = entries.reindex(df.index, fill_value=False)

    close = df["close"]
    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())

    for i in entry_idx:
        entry_price = close.iloc[i]
        exit_i = min(i + hold_bars, n - 1)
        # Recorre las barras posteriores a la entrada buscando si el
        # retorno acumulado alcanza take_pct antes de agotar hold_bars.
        hit = False
        for j in range(i + 1, min(i + hold_bars, n - 1) + 1):
            ret = (close.iloc[j] - entry_price) / entry_price
            if ret >= take_pct:
                exit_i = j
                hit = True
                break
        if not hit:
            exit_i = min(i + hold_bars, n - 1)
        exits.iloc[exit_i] = True

    entries = entries & (~exits)
    return entries, exits