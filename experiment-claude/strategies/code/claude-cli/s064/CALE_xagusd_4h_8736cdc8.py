import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ma": (10, 60, "int"),        # periodo de la media movil de tendencia
    "entry_hour": (0, 23, "int"),   # hora UTC objetivo del miercoles (se ajusta a la barra de 4h que la contiene)
    "exit_hour": (0, 23, "int"),    # hora UTC objetivo del jueves (se ajusta a la barra de 4h que la contiene)
    "stop_atr": (1.0, 4.0, "float"),# stop de perdida abierta en multiplos de ATR(14)
}


def _hour_bucket(hour):
    # Las barras de 4h solo existen en horas 0,4,8,12,16,20 UTC.
    # Cualquier hora libre elegida por el optimizador se mapea a la barra
    # de 4h que la contiene, para que la condicion de hora SIEMPRE pueda
    # coincidir con alguna barra real.
    return (int(hour) // 4) * 4


def indicators(df, n_ma, entry_hour, exit_hour, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    ma = close.rolling(window=n_ma, min_periods=n_ma).mean()

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(window=14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["atr"] = atr
    out["close_above_ma"] = (close > ma).astype(float)
    return out


def generate_signals(df, n_ma, entry_hour, exit_hour, stop_atr):
    ind = indicators(df, n_ma, entry_hour, exit_hour, stop_atr)
    ma = ind["ma"].values
    atr = ind["atr"].values
    close = df["close"].values

    dow = df.index.dayofweek.values   # lunes=0 ... domingo=6, miercoles=2, jueves=3
    hour = df.index.hour.values

    entry_bucket = _hour_bucket(entry_hour)
    exit_bucket = _hour_bucket(exit_hour)

    is_wed_entry_time = (dow == 2) & (hour == entry_bucket)
    is_thu_exit_time = (dow == 3) & (hour == exit_bucket)

    close_above_ma = np.where(np.isnan(ma), False, close > ma)
    raw_entry = is_wed_entry_time & close_above_ma

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                entry_price = close[i]
        else:
            stop_hit = False
            current_atr = atr[i]
            if not np.isnan(current_atr):
                open_loss = entry_price - close[i]
                if open_loss > stop_atr * current_atr:
                    stop_hit = True

            if stop_hit or is_thu_exit_time[i]:
                exits[i] = True
                in_position = False
                entry_price = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits