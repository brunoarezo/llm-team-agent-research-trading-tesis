import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (10, 60, "int"),
    "k_band": (0.5, 3.5, "float"),
    "weekly_drop_min": (-0.15, 0.05, "float"),
    "hold_bars": (3, 40, "int"),
}

# Hora (UTC) de la última barra de 4h del viernes, asumiendo barras alineadas
# a 00/04/08/12/16/20. Es un atributo fijo del propio timestamp de la barra
# actual (no depende de barras futuras).
FRIDAY_HOUR = 20


def _weekly_return(df, is_last_friday_bar):
    """Retorno de la semana en curso: cierre del viernes actual frente al
    cierre del último viernes anterior, calculado únicamente con
    información ya conocida en cada barra (ffill + shift(1), ambos hacia
    atrás en el tiempo)."""
    close = df["close"]
    friday_close = close.where(is_last_friday_bar)
    # Último cierre de viernes conocido hasta e incluyendo la barra actual.
    last_known_friday_close = friday_close.ffill()
    # Al desplazar una posición hacia atrás obtenemos, en la propia barra
    # del viernes actual, el cierre del viernes ANTERIOR (la barra previa
    # aún no ha sido actualizada con el cierre de hoy).
    prev_friday_close = last_known_friday_close.shift(1)
    weekly_return = (close - prev_friday_close) / prev_friday_close
    return weekly_return


def indicators(df, ma_len, k_band, weekly_drop_min, hold_bars):
    close = df["close"]

    ma = close.rolling(ma_len, min_periods=ma_len).mean()
    ret = close.pct_change()
    vol = ret.rolling(ma_len, min_periods=ma_len).std()
    vol_price = vol * close
    lower_band = ma - k_band * vol_price

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)
    is_last_friday_bar = (dow == 4) & (hour == FRIDAY_HOUR)

    weekly_return = _weekly_return(df, is_last_friday_bar)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["vol_price"] = vol_price
    out["lower_band"] = lower_band
    out["is_last_friday_bar"] = is_last_friday_bar.astype(int)
    out["weekly_return"] = weekly_return
    return out


def generate_signals(df, ma_len, k_band, weekly_drop_min, hold_bars):
    ind = indicators(df, ma_len, k_band, weekly_drop_min, hold_bars)

    close = df["close"]
    ma = ind["ma"]
    lower_band = ind["lower_band"]
    weekly_return = ind["weekly_return"]
    is_last_friday_bar = ind["is_last_friday_bar"].astype(bool)

    raw_entry = is_last_friday_bar & (close < lower_band) & (weekly_return < weekly_drop_min)
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    ma_vals = ma.values
    entry_vals = raw_entry.values

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            exit_signal = False
            ma_i = ma_vals[i]
            if not np.isnan(ma_i) and close_vals[i] > ma_i:
                exit_signal = True
            if bars_in_trade >= hold_bars:
                exit_signal = True
            if exit_signal:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0

    return entries, exits