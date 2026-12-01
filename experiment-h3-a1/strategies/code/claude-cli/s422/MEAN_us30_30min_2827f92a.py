import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dev_atr": (0.5, 2.5, "float"),
    "atr_len": (10, 80, "int"),
    "min_bars": (1, 6, "int"),
    "hold_max": (2, 15, "int"),
}


def _day_id(df):
    dates = df.index.normalize()
    dates_arr = dates.values
    change = np.empty(len(dates_arr), dtype=bool)
    change[0] = True
    change[1:] = dates_arr[1:] != dates_arr[:-1]
    return pd.Series(np.cumsum(change), index=df.index)


def indicators(df, dev_atr, atr_len, min_bars, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"].astype(float)

    day = _day_id(df)

    # Ancla intradía: precio típico acumulado desde el inicio de la sesión,
    # ponderado por volumen de tics de la barra. Se reinicia cada día.
    typical = (high + low + close) / 3.0
    tpv = typical * volume
    cum_tpv = tpv.groupby(day).cumsum()
    cum_vol = volume.groupby(day).cumsum()
    anchor = cum_tpv / cum_vol.replace(0.0, np.nan)
    # si no hay volumen acumulado todavia (caso raro), usar el precio tipico
    # de la propia barra como mejor estimacion disponible (sin mirar al futuro)
    anchor = anchor.fillna(typical)

    # Numero de barra dentro del dia (0 = primera barra de la sesion)
    bars_since_start = day.groupby(day).cumcount()
    bars_since_start = pd.Series(bars_since_start.values, index=df.index)

    # ATR causal (solo usa cierres pasados via shift(1))
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(int(atr_len), min_periods=int(atr_len)).mean()

    dev = (anchor - close) / atr.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["day_id"] = day
    out["anchor"] = anchor
    out["atr"] = atr
    out["dev"] = dev
    out["bars_since_start"] = bars_since_start
    return out


def generate_signals(df, dev_atr, atr_len, min_bars, hold_max):
    close = df["close"]
    ind = indicators(df, dev_atr, atr_len, min_bars, hold_max)

    anchor = ind["anchor"]
    dev = ind["dev"]
    bars_since_start = ind["bars_since_start"]
    day = ind["day_id"]

    entries = (bars_since_start >= int(min_bars)) & (dev > dev_atr) & dev.notna()
    entries = entries.fillna(False)

    # Salida 1: el cierre vuelve a situarse por encima del ancla intradia
    exit_target = close > anchor

    # Salida 2: se agotan hold_max barras desde la ultima entrada.
    # Se calcula de forma causal: para cada barra, cuantas barras han
    # pasado desde la ultima senal de entrada (propagando hacia adelante
    # el indice de la ultima entrada observada, sin usar informacion futura).
    n = len(df)
    pos_idx = np.arange(n)
    entry_pos = np.where(entries.values, pos_idx, -1)
    entry_pos_s = pd.Series(entry_pos, index=df.index).astype(float)
    entry_pos_s = entry_pos_s.replace(-1.0, np.nan).ffill()
    bars_since_entry = pos_idx - entry_pos_s.values
    exit_hold = pd.Series(bars_since_entry >= int(hold_max), index=df.index)
    exit_hold = exit_hold.fillna(False)

    # Salida 3: no arrastrar riesgo overnight. De forma causal (sin mirar
    # al futuro) se fuerza el cierre en cuanto comienza una nueva sesion,
    # detectado por el cambio de day_id respecto a la barra anterior
    # (uso de shift(1), que es informacion pasada, no futura).
    new_day = day.ne(day.shift(1)).fillna(True)

    exits = exit_target | exit_hold | new_day

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits