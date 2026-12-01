import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hold_bars": (2, 12, "int"),
    "stop_pct": (0.5, 5.0, "float"),
}


def indicators(df, hold_bars, stop_pct):
    out = pd.DataFrame(index=df.index)

    weekday = df.index.weekday  # 0=lunes ... 4=viernes

    # Sesión: primera barra de cada día (asumiendo df ya filtrado a horario europeo,
    # se usa el cambio de fecha respecto a la barra anterior para detectar apertura)
    date = pd.Series(df.index.date, index=df.index)
    is_session_open = date.ne(date.shift(1))
    is_session_open.iloc[0] = True

    out["weekday"] = weekday
    out["is_session_open"] = is_session_open.astype(float)

    # Resultado de la jornada previa completa: close < open de esa misma jornada,
    # evaluado en la ULTIMA barra de cada jornada y propagado hacia adelante
    # (ffill) para que en la apertura del día siguiente ya esté disponible.
    day_open = df["open"].groupby(date).transform("first")
    is_session_close = is_session_open.shift(-1).fillna(True).astype(bool)
    # day_close_below_open solo es válido (no futuro) en la barra de cierre de la
    # jornada; se calcula por grupo y se marca únicamente en esa barra, luego ffill.
    prev_day_ret = df["close"] - day_open
    day_close_flag = pd.Series(np.nan, index=df.index)
    day_close_flag[is_session_close] = (prev_day_ret[is_session_close] < 0).astype(float)
    prev_day_weak = day_close_flag.ffill().shift(1)
    out["prev_day_weak"] = prev_day_weak

    out["entry_price_ref"] = df["close"]

    return out


def generate_signals(df, hold_bars, stop_pct):
    ind = indicators(df, hold_bars, stop_pct)

    weekday = ind["weekday"]
    is_open = ind["is_session_open"].astype(bool)
    prev_weak = ind["prev_day_weak"].fillna(0.0) >= 1.0

    valid_weekday = weekday.isin([1, 2, 3])  # martes, miércoles, jueves

    entries = (is_open & valid_weekday & prev_weak).fillna(False)
    entries = entries.astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entries.to_numpy())[0]
    close = df["close"].to_numpy()

    for idx in entry_idx:
        entry_price = close[idx]
        stop_price = entry_price * (1.0 - stop_pct / 100.0)
        target_idx = min(idx + hold_bars, n - 1)
        exit_pos = target_idx
        for j in range(idx + 1, target_idx + 1):
            if close[j] < stop_price:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits