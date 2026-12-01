import pandas as pd

PARAM_SPACE = {
    "drop_threshold": (0.002, 0.02, "float"),   # caida acumulada minima desde la apertura del viernes (d)
    "entry_hour": (11, 17, "int"),               # hora de referencia de la tarde (hora local del indice), centrada en 14
    "vol_lookback": (10, 30, "int"),             # ventana (en barras) para la mediana de volumen, centrada en 20
    "atr_period": (10, 30, "int"),               # periodo del ATR intradia, centrado en 20
    "stop_mult": (0.5, 3.0, "float"),            # multiplicador s del ATR para el stop intradia
}


def indicators(df, drop_threshold, entry_hour, vol_lookback, atr_period, stop_mult):
    idx = df.index
    date = idx.normalize()          # dia calendario de cada barra, usado solo para agrupar (sin fuga de futuro)
    hour = idx.hour

    is_friday = pd.Series(idx.dayofweek == 4, index=idx)

    # apertura del dia: el primer valor del grupo ya ocurrio en o antes de la barra actual -> no es futuro
    daily_open = df.groupby(date)["open"].transform("first")
    day_ret = (daily_open - df["close"]) / daily_open  # caida acumulada intradia desde la apertura

    # mediana de volumen calculada solo con barras estrictamente anteriores (shift antes del rolling)
    vol_median = df["volume"].shift(1).rolling(window=vol_lookback, min_periods=vol_lookback).median()

    # ATR clasico (usa el cierre previo, no el futuro)
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    # condiciones de entrada (recalculadas aqui solo para poder fijar el precio/ATR de entrada del dia)
    is_entry_hour = pd.Series(hour == entry_hour, index=idx)
    dip_ok = day_ret > drop_threshold
    vol_ok = df["volume"] > vol_median
    raw_entry = (is_friday & is_entry_hour & dip_ok & vol_ok).fillna(False)

    # precio y ATR "congelados" en la barra de entrada, propagados hacia adelante SOLO dentro del mismo dia
    entry_price_ff = df["close"].where(raw_entry).groupby(date).ffill()
    atr_entry_ff = atr.where(raw_entry).groupby(date).ffill()

    stop_level = entry_price_ff - stop_mult * atr_entry_ff

    out = pd.DataFrame(index=idx)
    out["day_ret"] = day_ret
    out["vol_median"] = vol_median
    out["atr"] = atr
    out["entry_price_ff"] = entry_price_ff
    out["stop_level"] = stop_level
    return out


def generate_signals(df, drop_threshold, entry_hour, vol_lookback, atr_period, stop_mult):
    idx = df.index
    date = idx.normalize()
    hour = idx.hour

    is_friday = pd.Series(idx.dayofweek == 4, index=idx)

    ind = indicators(df, drop_threshold, entry_hour, vol_lookback, atr_period, stop_mult)

    is_entry_hour = pd.Series(hour == entry_hour, index=idx)
    dip_ok = ind["day_ret"] > drop_threshold
    vol_ok = df["volume"] > ind["vol_median"]

    entries = (is_friday & is_entry_hour & dip_ok & vol_ok).fillna(False)

    # ultima barra conocida de cada dia -> cierre obligatorio de la sesion del viernes
    is_last_bar_of_day = pd.Series(
        df.groupby(date).cumcount(ascending=False).values == 0,
        index=idx,
    )
    eod_exit = is_friday & is_last_bar_of_day

    # stop intradia: solo activo en barras posteriores a la entrada, dentro del mismo dia
    has_entry_ref = ind["entry_price_ff"].notna()
    after_entry = has_entry_ref & (~entries)
    stop_hit = after_entry & (df["low"] < ind["stop_level"])

    exits = (eod_exit | stop_hit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits