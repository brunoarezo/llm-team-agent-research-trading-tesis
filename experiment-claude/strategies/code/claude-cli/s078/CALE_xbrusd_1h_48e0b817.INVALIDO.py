import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "umbral_caida": (0.1, 3.0, "float"),
    "vol_n": (5, 60, "int"),
    "hold_bars": (1, 48, "int"),
}


def _daily_trading_closes(df):
    """Cierre de cada día de trading presente en df (indexado por fecha normalizada)."""
    dates = df.index.normalize()
    daily_close = df["close"].groupby(dates).last()
    daily_dow = pd.Series(daily_close.index.dayofweek, index=daily_close.index)
    return daily_close, daily_dow


def indicators(df, hora_entrada, umbral_caida, vol_n, hold_bars):
    daily_close, daily_dow = _daily_trading_closes(df)

    # Cierre del día de trading inmediatamente anterior y del que le precede a ese.
    # shift(k) en la serie DIARIA solo usa cierres ya materializados: en la fila del
    # día D da el cierre de un día de trading estrictamente anterior a D, por lo
    # tanto es informacion conocida desde el instante en que abre D.
    prev_close = daily_close.shift(1)
    prev2_close = daily_close.shift(2)
    prev_dow = daily_dow.shift(1)
    prev2_dow = daily_dow.shift(2)

    # Volatilidad diaria historica: retorno diario calculado con cierres ya
    # cerrados, rolling std sobre esos retornos, y un shift(1) adicional para
    # que el valor usado en el dia D solo incorpore informacion hasta D-1.
    daily_ret = daily_close.pct_change()
    daily_vol = daily_ret.rolling(vol_n, min_periods=vol_n).std().shift(1)

    dates = df.index.normalize()
    monday_close_ref = prev_close.reindex(dates).to_numpy()
    friday_close_ref = prev2_close.reindex(dates).to_numpy()
    monday_dow_ref = prev_dow.reindex(dates).to_numpy()
    friday_dow_ref = prev2_dow.reindex(dates).to_numpy()
    vol_ref = daily_vol.reindex(dates).to_numpy()

    with np.errstate(divide="ignore", invalid="ignore"):
        monday_return = np.where(
            friday_close_ref != 0,
            (monday_close_ref - friday_close_ref) / friday_close_ref,
            np.nan,
        )
        monday_return_z = np.where(
            vol_ref > 0, monday_return / vol_ref, np.nan
        )

    # El patron solo es valido cuando el dia inmediatamente anterior es
    # efectivamente lunes y el que le precede es efectivamente viernes
    # (evita festivos/huecos que desalineen el emparejamiento).
    pattern_valid = (monday_dow_ref == 0) & (friday_dow_ref == 4)
    is_tuesday_entry_hour = (df.index.dayofweek == 1) & (df.index.hour == hora_entrada)

    out = pd.DataFrame(index=df.index)
    out["friday_close_ref"] = friday_close_ref
    out["monday_close_ref"] = monday_close_ref
    out["monday_return"] = monday_return
    out["daily_vol_ref"] = vol_ref
    out["monday_return_z"] = monday_return_z
    out["pattern_valid"] = pattern_valid.astype(float)
    out["is_tuesday_entry_hour"] = is_tuesday_entry_hour.astype(float)
    return out


def generate_signals(df, hora_entrada, umbral_caida, vol_n, hold_bars):
    ind = indicators(df, hora_entrada, umbral_caida, vol_n, hold_bars)

    is_slot = ind["is_tuesday_entry_hour"].to_numpy().astype(bool)
    pattern_valid = ind["pattern_valid"].to_numpy().astype(bool)
    z = ind["monday_return_z"].to_numpy()
    friday_ref = ind["friday_close_ref"].to_numpy()
    close = df["close"].to_numpy()

    valid = pattern_valid & ~np.isnan(z) & ~np.isnan(friday_ref)
    entry_condition = is_slot & valid & (z < -umbral_caida)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0
    friday_ref_at_entry = np.nan

    for i in range(n):
        if not in_position:
            if entry_condition[i]:
                entries[i] = True
                in_position = True
                bars_since_entry = 0
                friday_ref_at_entry = friday_ref[i]
        else:
            bars_since_entry += 1
            recovered = close[i] > friday_ref_at_entry
            if bars_since_entry >= hold_bars or recovered:
                exits[i] = True
                in_position = False
                friday_ref_at_entry = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits