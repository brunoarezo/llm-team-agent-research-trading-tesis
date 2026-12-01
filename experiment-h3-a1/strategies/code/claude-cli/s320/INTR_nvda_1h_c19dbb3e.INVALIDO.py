import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),          # dias para el ATR diario (volatilidad de referencia)
    "k": (0.1, 1.2, "float"),         # multiplicador del ATR% para definir "caida intradia extrema"
    "vol_lookback": (5, 30, "float"),  # dias para promediar el volumen diario de referencia
    "hold_bars": (1, 14, "int"),      # barras de 1h que se mantiene la posicion (puede cruzar de dia)
    "stop_atr": (0.5, 4.0, "float"),  # stop en multiplos de ATR (en precio) por debajo de la entrada
}


def _daily_building_blocks(df, atr_n, vol_lookback):
    """Construye, de forma causal, el ATR% diario y el volumen medio diario,
    ambos referidos SOLO a dias ya cerrados (shift(1)), y los mapea a cada
    barra horaria del dia en curso."""
    date_key = pd.Series(df.index.date, index=df.index)

    daily_open = df.groupby(date_key)["open"].transform("first")

    daily_agg = df.groupby(date_key).agg(
        d_open=("open", "first"),
        d_high=("high", "max"),
        d_low=("low", "min"),
        d_close=("close", "last"),
        d_volume=("volume", "sum"),
    )

    prev_close = daily_agg["d_close"].shift(1)
    tr = pd.concat(
        [
            daily_agg["d_high"] - daily_agg["d_low"],
            (daily_agg["d_high"] - prev_close).abs(),
            (daily_agg["d_low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_n_int = max(int(round(atr_n)), 1)
    atr_daily = tr.rolling(atr_n_int, min_periods=atr_n_int).mean()

    # Lo que se conoce AL EMPEZAR el dia D es el ATR calculado con dias
    # cerrados hasta D-1 -> shift(1) sobre la serie diaria.
    atr_daily_known = atr_daily.shift(1)
    prev_close_known = prev_close  # ya es el close de D-1, causal

    atr_pct_daily = (atr_daily_known / prev_close_known) * 100.0

    vol_n_int = max(int(round(vol_lookback)), 1)
    avg_vol_daily = daily_agg["d_volume"].rolling(vol_n_int, min_periods=vol_n_int).mean()
    avg_vol_known = avg_vol_daily.shift(1)

    atr_pct_map = date_key.map(atr_pct_daily)
    avg_vol_map = date_key.map(avg_vol_known)
    atr_price_map = date_key.map(atr_daily_known)

    return daily_open, atr_pct_map, avg_vol_map, atr_price_map, date_key


def indicators(df, atr_n, k, vol_lookback, hold_bars, stop_atr):
    daily_open, atr_pct_map, avg_vol_map, atr_price_map, date_key = _daily_building_blocks(
        df, atr_n, vol_lookback
    )

    intraday_ret = (df["close"] - daily_open) / daily_open
    cum_day_volume = df.groupby(date_key)["volume"].cumsum()

    bars_from_end = df.groupby(date_key).cumcount(ascending=False)
    is_last_bar = (bars_from_end == 0).astype(float)

    out = pd.DataFrame(index=df.index)
    out["intraday_ret"] = intraday_ret
    out["atr_pct_daily"] = atr_pct_map
    out["atr_price_daily"] = atr_price_map
    out["cum_day_volume"] = cum_day_volume
    out["avg_daily_volume"] = avg_vol_map
    out["is_last_bar"] = is_last_bar
    out["drop_threshold_ret"] = -k * (atr_pct_map / 100.0)
    return out


def generate_signals(df, atr_n, k, vol_lookback, hold_bars, stop_atr):
    ind = indicators(df, atr_n, k, vol_lookback, hold_bars, stop_atr)

    cond_drop = ind["intraday_ret"] < ind["drop_threshold_ret"]
    cond_volume = ind["cum_day_volume"] > ind["avg_daily_volume"]
    cond_last_bar = ind["is_last_bar"] > 0.5

    raw_entries = cond_last_bar & cond_drop & cond_volume
    raw_entries = raw_entries.fillna(False)

    n = len(df)
    close = df["close"].to_numpy(dtype=float)
    atr_price = ind["atr_price_daily"].to_numpy(dtype=float)
    entries_arr = raw_entries.to_numpy()

    exits = np.zeros(n, dtype=bool)
    entries_final = np.zeros(n, dtype=bool)

    hold_bars_int = max(int(round(hold_bars)), 1)

    in_position = False
    entry_price = 0.0
    entry_atr = 0.0
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                # abrir posicion
                entries_final[i] = True
                in_position = True
                entry_price = close[i]
                entry_atr = atr_price[i]
                bars_held = 0
        else:
            bars_held += 1
            stop_hit = False
            if not math.isnan(entry_atr) and entry_atr > 0:
                stop_price = entry_price - stop_atr * entry_atr
                if close[i] <= stop_price:
                    stop_hit = True
            time_hit = bars_held >= hold_bars_int

            if stop_hit or time_hit:
                exits[i] = True
                in_position = False
                entry_price = 0.0
                entry_atr = 0.0
                bars_held = 0

    entries_out = pd.Series(entries_final, index=df.index)
    exits_out = pd.Series(exits, index=df.index)
    return entries_out, exits_out