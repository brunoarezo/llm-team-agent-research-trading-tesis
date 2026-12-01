import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_thr": (0.0005, 0.006, "float"),
    "atr_period": (10, 30, "int"),
    "hold_atr": (0.5, 3.0, "float"),
    "entry_hour": (4, 10, "int"),
    "eod_hour": (16, 23, "int"),
}


def _build(df, gap_thr, atr_period, hold_atr, entry_hour, eod_hour):
    idx = df.index
    date = idx.normalize()
    weekday = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    # Apertura de la sesion del dia (para el lunes: precio de apertura de la
    # semana). Solo usa datos de ese mismo dia hasta la barra actual, sin fuga.
    daily_open = df['open'].groupby(date).transform('first')

    # Cierre de cada dia calendario, desplazado un dia de negociacion para
    # obtener el cierre del viernes anterior en las barras del lunes. El
    # cierre de un dia solo queda "fijado" cuando ese dia ya paso, por lo que
    # el shift(1) referencia siempre informacion pasada, nunca futura.
    daily_close_by_date = df['close'].groupby(date).last()
    prev_close_by_date = daily_close_by_date.shift(1)
    friday_close = pd.Series(prev_close_by_date.reindex(date).to_numpy(), index=idx)

    prev_close = df['close'].shift(1)
    tr = pd.concat([
        df['high'] - df['low'],
        (df['high'] - prev_close).abs(),
        (df['low'] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    gap = (daily_open - friday_close) / friday_close

    # Primera barra del lunes con hora de servidor >= entry_hour (apertura de
    # Londres), identificada de forma causal contando ocurrencias dentro del dia.
    entry_mask_time = (weekday == 0) & (hour >= entry_hour)
    entry_count = entry_mask_time.astype(int).groupby(date).cumsum()
    first_entry_bar = entry_mask_time & (entry_count == 1)

    # Primera barra del lunes que alcanza la hora de cierre forzado de sesion.
    eod_mask_time = (weekday == 0) & (hour >= eod_hour)
    eod_count = eod_mask_time.astype(int).groupby(date).cumsum()
    first_eod_bar = eod_mask_time & (eod_count == 1)

    # Entrada: hueco bajista del fin de semana suficientemente grande Y la
    # barra actual ya cierra por encima de su propia apertura (la reversion
    # ha comenzado). Son dos condiciones independientes sobre la misma barra,
    # no se contradicen entre si.
    entries = first_entry_bar & (gap < -gap_thr) & (df['close'] > df['open'])

    # Precio y ATR de entrada propagados hacia adelante solo desde la ultima
    # entrada conocida (ffill mira hacia atras en el tiempo, no hacia delante).
    entry_price = df['close'].where(entries).ffill()
    atr_at_entry = atr.where(entries).ffill()
    stop_price = entry_price - hold_atr * atr_at_entry
    target_price = friday_close

    exit_target = entry_price.notna() & (df['close'] >= target_price)
    exit_stop = entry_price.notna() & (df['close'] <= stop_price)
    exits = exit_target | exit_stop | first_eod_bar

    out = pd.DataFrame(index=idx)
    out['gap'] = gap
    out['atr'] = atr
    out['daily_open'] = daily_open
    out['friday_close'] = friday_close
    out['entry_price'] = entry_price
    out['stop_price'] = stop_price
    out['target_price'] = target_price
    out['entries'] = entries
    out['exits'] = exits
    return out


def indicators(df, gap_thr, atr_period, hold_atr, entry_hour, eod_hour):
    res = _build(df, gap_thr, atr_period, hold_atr, entry_hour, eod_hour)
    return res[['gap', 'atr', 'daily_open', 'friday_close', 'entry_price',
                'stop_price', 'target_price']]


def generate_signals(df, gap_thr, atr_period, hold_atr, entry_hour, eod_hour):
    res = _build(df, gap_thr, atr_period, hold_atr, entry_hour, eod_hour)
    entries = res['entries'].fillna(False).astype(bool)
    exits = res['exits'].fillna(False).astype(bool)
    return entries, exits