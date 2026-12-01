import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (14, 22, "int"),
    "umbral_debilidad": (-0.006, 0.001, "float"),
    "hold_bars": (1, 6, "int"),
    "tp_atr": (0.3, 2.0, "float"),
}


def indicators(df, hora_entrada, umbral_debilidad, hold_bars, tp_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    idx = df.index
    is_friday = idx.dayofweek == 4
    is_entry_hour = idx.hour == hora_entrada
    entry_slot = is_friday & is_entry_hour

    # Retorno de la semana en curso: cierre actual vs cierre del viernes anterior
    # (barra del viernes anterior en la misma hora de entrada, usando solo barras cerradas)
    prev_friday_close = pd.Series(np.nan, index=idx)
    prev_friday_close[entry_slot] = close[entry_slot]
    prev_friday_close = prev_friday_close.ffill().shift(1)

    week_return = (close - prev_friday_close) / prev_friday_close

    # ATR de 20 barras (Wilder simplificado) calculado con barras cerradas
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr20 = tr.rolling(20, min_periods=20).mean()

    # Marca el inicio de semana (reapertura dominical/lunes): primer cambio de día
    # tras un hueco de fin de semana (de viernes/sábado a domingo/lunes)
    day_of_week = idx.dayofweek
    prev_day_of_week = pd.Series(day_of_week, index=idx).shift(1)
    is_week_reopen = (day_of_week.isin([6, 0])) & (
        prev_day_of_week.isin([4, 5, 6]) & (prev_day_of_week != day_of_week)
    )

    out = pd.DataFrame(index=idx)
    out["week_return"] = week_return
    out["atr20"] = atr20
    out["entry_slot"] = entry_slot.astype(int)
    out["is_week_reopen"] = is_week_reopen.astype(int)
    return out


def generate_signals(df, hora_entrada, umbral_debilidad, hold_bars, tp_atr):
    close = df["close"]
    idx = df.index
    n = len(df)

    ind = indicators(df, hora_entrada, umbral_debilidad, hold_bars, tp_atr)
    week_return = ind["week_return"]
    atr20 = ind["atr20"]
    entry_slot = ind["entry_slot"].astype(bool)
    is_week_reopen = ind["is_week_reopen"].astype(bool)

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    pos_open = False
    entry_price = np.nan
    entry_atr = np.nan
    reopen_count = 0
    reopen_target = -1

    for i in range(n):
        if not pos_open:
            if entry_slot.iloc[i] and not math.isnan(week_return.iloc[i]) and not math.isnan(atr20.iloc[i]):
                if week_return.iloc[i] < umbral_debilidad:
                    entries.iloc[i] = True
                    pos_open = True
                    entry_price = close.iloc[i]
                    entry_atr = atr20.iloc[i]
                    reopen_count = 0
                    reopen_target = -1
        else:
            # cuenta barras desde la reapertura de la semana
            if is_week_reopen.iloc[i] and reopen_target < 0:
                reopen_target = i + hold_bars

            cur_return = (close.iloc[i] - entry_price) / entry_price if entry_price else 0.0
            tp_hit = (not math.isnan(entry_atr)) and entry_atr > 0 and (
                cur_return > tp_atr * (entry_atr / entry_price)
            )

            hold_done = (reopen_target >= 0) and (i >= reopen_target)

            if tp_hit or hold_done:
                exits.iloc[i] = True
                pos_open = False
                entry_price = np.nan
                entry_atr = np.nan
                reopen_target = -1

    return entries, exits