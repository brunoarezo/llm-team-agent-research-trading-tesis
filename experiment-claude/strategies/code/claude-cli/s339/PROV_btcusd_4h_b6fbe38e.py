import pandas as pd
import numpy as np

PARAM_SPACE = {
    "caida_min": (0.3, 2.0, "float"),
    "ma_len": (60, 200, "int"),
    "stop_mult": (0.8, 3.0, "float"),
    "hora_fin_hueco": (4, 12, "int"),
    "hora_retorno_liquidez": (9, 16, "int"),
}


def indicators(df, caida_min, ma_len, stop_mult, hora_fin_hueco, hora_retorno_liquidez):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    dow = df.index.dayofweek  # 0=lunes ... 5=sabado, 6=domingo
    hour = df.index.hour

    # Tramo de baja liquidez: sabado, domingo, o lunes antes de hora_fin_hueco
    low_liquidity = pd.Series(
        (dow == 5) | (dow == 6) | ((dow == 0) & (hour < hora_fin_hueco)),
        index=df.index,
    )

    # Cierre del viernes de referencia: el ultimo cierre de un dia viernes (dow==4)
    is_friday = pd.Series(dow == 4, index=df.index)
    friday_close = close.where(is_friday).ffill()

    # Retorno acumulado desde el cierre del viernes hasta el cierre actual
    ret_from_friday = (close - friday_close) / friday_close

    # Media movil de regimen
    ma = close.rolling(ma_len, min_periods=ma_len).mean()

    # ATR(14) clasico
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["low_liquidity"] = low_liquidity
    out["friday_close"] = friday_close
    out["ret_from_friday"] = ret_from_friday
    out["ma"] = ma
    out["atr14"] = atr14
    out["hour"] = hour
    out["dow"] = dow
    return out


def generate_signals(df, caida_min, ma_len, stop_mult, hora_fin_hueco, hora_retorno_liquidez):
    ind = indicators(df, caida_min, ma_len, stop_mult, hora_fin_hueco, hora_retorno_liquidez)
    close = df["close"]

    low_liquidity = ind["low_liquidity"]
    ret_from_friday = ind["ret_from_friday"]
    ma = ind["ma"]
    atr14 = ind["atr14"]
    friday_close = ind["friday_close"]
    hour = ind["hour"]
    dow = ind["dow"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_condition = (
        low_liquidity
        & (ret_from_friday < -(caida_min / 100.0))
        & (close > ma)
        & ma.notna()
        & atr14.notna()
        & friday_close.notna()
    )

    in_position = False
    entry_price = np.nan
    ref_friday_close = np.nan
    entry_idx = -1

    # Para limitar a una entrada por fin de semana, rastreamos un identificador
    # de "bloque de fin de semana" basado en la fecha del viernes de referencia.
    last_friday_close_used_for_entry = None

    close_vals = close.values
    ret_vals = ret_from_friday.values
    ma_vals = ma.values
    atr_vals = atr14.values
    fc_vals = friday_close.values
    low_liq_vals = low_liquidity.values
    hour_vals = hour.values
    dow_vals = dow.values
    entry_cond_vals = entry_condition.values

    for i in range(n - 1):
        if not in_position:
            if entry_cond_vals[i]:
                fc = fc_vals[i]
                if last_friday_close_used_for_entry == fc:
                    continue
                # Entrada en la apertura de la barra siguiente
                entries.iloc[i + 1] = True
                in_position = True
                entry_price = df["open"].iloc[i + 1]
                ref_friday_close = fc
                entry_idx = i + 1
                last_friday_close_used_for_entry = fc
        else:
            j = i + 1
            bar_hour = hour_vals[j]
            bar_dow = dow_vals[j]
            bar_close = close_vals[j]

            stop_level = entry_price - stop_mult * atr_vals[entry_idx]

            hit_time_exit = (bar_dow == 0) and (bar_hour >= hora_retorno_liquidez)
            hit_target = bar_close >= ref_friday_close
            hit_stop = bar_close < stop_level

            if hit_time_exit or hit_target or hit_stop:
                exits.iloc[j] = True
                in_position = False
                entry_price = np.nan
                ref_friday_close = np.nan
                entry_idx = -1

    return entries, exits