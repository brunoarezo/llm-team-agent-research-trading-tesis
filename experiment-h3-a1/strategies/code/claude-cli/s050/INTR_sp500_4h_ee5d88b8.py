import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),
    "k_umbral": (0.3, 2.5, "float"),
    "k_tp": (0.3, 3.0, "float"),
    "hold_bars": (2, 12, "int"),
}


def _vol_diaria_rezagada(df, n_vol):
    # Cierre diario a partir de las barras intradía (resample no exige freq
    # previo en el índice, así que no dispara NullFrequencyError).
    daily_close = df["close"].resample("D").last().dropna()
    daily_ret = daily_close.pct_change()
    vol_daily = daily_ret.rolling(window=n_vol, min_periods=n_vol).std()
    # Desplazamiento posicional (no de índice): solo usa el día previo ya
    # cerrado, nunca el día en curso.
    vol_daily_lag = vol_daily.shift(1)
    # Se propaga hacia adelante sobre el índice intradía irregular.
    vol_mapped = vol_daily_lag.reindex(df.index, method="ffill")
    return vol_mapped


def _componentes(df, n_vol, k_umbral, k_tp):
    close = df["close"]
    date = pd.Series(close.index.normalize(), index=df.index)
    dow = pd.Series(close.index.dayofweek, index=df.index)
    is_friday = dow == 4

    friday_open = close.groupby(date).transform("first")
    cum_ret_friday = pd.Series(np.nan, index=df.index)
    cum_ret_friday.loc[is_friday] = (
        (close[is_friday] - friday_open[is_friday]) / friday_open[is_friday]
    )

    vol_mapped = _vol_diaria_rezagada(df, n_vol)
    umbral_entrada = -k_umbral * vol_mapped

    entry_raw = (
        is_friday
        & cum_ret_friday.notna()
        & vol_mapped.notna()
        & (vol_mapped > 0)
        & (cum_ret_friday < umbral_entrada)
    ).fillna(False)

    # Solo la primera ruptura del umbral en cada viernes cuenta como entrada.
    conteo_dia = entry_raw.astype(int).groupby(date).cumsum()
    entry_dedup = entry_raw & (conteo_dia == 1)

    entry_group = entry_dedup.cumsum()
    entry_price = pd.Series(np.where(entry_dedup, close, np.nan), index=df.index)
    entry_price = entry_price.groupby(entry_group).ffill()
    entry_price = entry_price.where(entry_group > 0)

    bar_pos = pd.Series(np.arange(len(df)), index=df.index)
    bars_since_entry = bar_pos.groupby(entry_group).transform(lambda s: s - s.iloc[0])
    bars_since_entry = bars_since_entry.where(entry_group > 0)

    ret_since_entry = (close - entry_price) / entry_price

    vol_at_entry = pd.Series(np.where(entry_dedup, vol_mapped, np.nan), index=df.index)
    vol_at_entry = vol_at_entry.groupby(entry_group).ffill()
    vol_at_entry = vol_at_entry.where(entry_group > 0)

    take_profit_umbral = k_tp * vol_at_entry

    return {
        "cum_ret_friday": cum_ret_friday,
        "vol_mapped": vol_mapped,
        "umbral_entrada": umbral_entrada,
        "entry_dedup": entry_dedup,
        "bars_since_entry": bars_since_entry,
        "ret_since_entry": ret_since_entry,
        "take_profit_umbral": take_profit_umbral,
    }


def indicators(df, n_vol, k_umbral, k_tp, hold_bars):
    c = _componentes(df, n_vol, k_umbral, k_tp)
    out = pd.DataFrame(index=df.index)
    out["cum_ret_friday"] = c["cum_ret_friday"]
    out["vol_diaria_prev"] = c["vol_mapped"]
    out["umbral_entrada"] = c["umbral_entrada"]
    out["bars_since_entry"] = c["bars_since_entry"]
    out["ret_since_entry"] = c["ret_since_entry"]
    out["take_profit_umbral"] = c["take_profit_umbral"]
    return out


def generate_signals(df, n_vol, k_umbral, k_tp, hold_bars):
    c = _componentes(df, n_vol, k_umbral, k_tp)

    entries = c["entry_dedup"].fillna(False).astype(bool)

    bars_since_entry = c["bars_since_entry"]
    ret_since_entry = c["ret_since_entry"]
    take_profit_umbral = c["take_profit_umbral"]

    exit_por_tiempo = bars_since_entry >= hold_bars
    exit_por_tp = ret_since_entry >= take_profit_umbral

    exits = (
        (bars_since_entry.fillna(0) > 0)
        & (exit_por_tiempo.fillna(False) | exit_por_tp.fillna(False))
    )
    exits = exits.fillna(False).astype(bool)

    return entries, exits