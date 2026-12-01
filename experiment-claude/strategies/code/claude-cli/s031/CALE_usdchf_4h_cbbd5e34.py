import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_periodo": (10, 60, "int"),
    "atr_umbral": (0.3, 1.5, "float"),
    "barras_salida": (4, 16, "int"),
}


def _weekday(index):
    return pd.Series(index.dayofweek, index=index)


def indicators(df, atr_periodo, atr_umbral, barras_salida):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_periodo, min_periods=atr_periodo).mean()

    dow = _weekday(df.index)
    is_friday = dow == 4
    is_monday = dow == 0

    friday_open = open_.where(is_friday).ffill()
    friday_close = close.where(is_friday).ffill()
    friday_low = low.where(is_friday).ffill()
    friday_range = (high.where(is_friday) - low.where(is_friday))
    friday_range = friday_range.ffill()

    friday_bearish = friday_close < friday_open
    range_material = friday_range > (atr_umbral * atr)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["dow"] = dow
    out["friday_open"] = friday_open
    out["friday_close"] = friday_close
    out["friday_low"] = friday_low
    out["friday_range"] = friday_range
    out["friday_bearish"] = friday_bearish.astype(float)
    out["range_material"] = range_material.astype(float)
    out["is_monday"] = is_monday.astype(float)
    out["barras_salida"] = float(barras_salida)
    return out


def generate_signals(df, atr_periodo, atr_umbral, barras_salida):
    ind = indicators(df, atr_periodo, atr_umbral, barras_salida)

    dow = ind["dow"]
    is_monday = dow == 0

    # Primera barra del lunes: la barra actual es lunes y la anterior no lo es
    # (o no hay barra anterior), detectado sin mirar al futuro.
    prev_is_monday = is_monday.shift(1).fillna(False).astype(bool)
    first_monday_bar = is_monday & (~prev_is_monday)

    friday_bearish = ind["friday_bearish"] == 1.0
    range_material = ind["range_material"] == 1.0
    friday_low = ind["friday_low"]

    valid_ref = friday_low.notna() & ind["friday_open"].notna() & ind["friday_close"].notna()

    entries = first_monday_bar & friday_bearish & range_material & valid_ref
    entries = entries.fillna(False)

    n = len(df)
    h = int(barras_salida)

    # Salida por calendario fijo (H barras desde la entrada) usando un
    # contador de barras transcurridas desde la última entrada activa.
    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.to_numpy())

    low_arr = df["low"].to_numpy()
    friday_low_arr = friday_low.to_numpy()

    for pos in entry_positions:
        target_calendar = min(pos + h, n - 1)
        exit_pos = target_calendar
        # Salida anticipada si el precio cae por debajo del minimo del
        # viernes de referencia (recorremos solo hacia adelante, sin usar
        # informacion futura respecto a cada barra evaluada).
        ref_low = friday_low_arr[pos]
        for j in range(pos + 1, target_calendar + 1):
            if not np.isnan(ref_low) and low_arr[j] < ref_low:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits