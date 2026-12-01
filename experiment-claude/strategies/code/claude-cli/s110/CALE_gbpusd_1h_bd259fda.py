import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (11, 19, "int"),        # hora (columna .hour del índice) de la barra de entrada del viernes, tarde de Londres
    "exit_hour": (4, 14, "int"),          # hora de la barra de salida del lunes
    "umbral_ret": (0.0005, 0.008, "float"),  # retorno negativo minimo desde la apertura del viernes que confirma descarga de inventario
    "atr_mult": (1.0, 4.0, "float"),       # multiplo de ATR(14) para el stop
    "hold_bars": (12, 72, "int"),          # barras de fallback si la barra objetivo del lunes no existe (festivo)
}


def indicators(df, entry_hour, exit_hour, umbral_ret, atr_mult, hold_bars):
    idx = df.index
    hour = idx.hour
    day = idx.date

    # Apertura de la sesion de cada dia calendario (primer 'open' del dia, ya conocido
    # desde la primera barra de ese dia, por tanto sin fuga hacia el futuro)
    day_open = df.groupby(day)['open'].transform('first')

    # Retorno acumulado desde la apertura del dia hasta el cierre de la barra actual
    ret_since_day_open = df['close'] / day_open - 1.0

    # ATR de 14 barras (true range con datos ya cerrados)
    prev_close = df['close'].shift(1)
    tr = pd.concat([
        df['high'] - df['low'],
        (df['high'] - prev_close).abs(),
        (df['low'] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out['day_open'] = day_open
    out['ret_since_day_open'] = ret_since_day_open
    out['atr14'] = atr14
    out['stop_distance'] = atr14 * atr_mult
    out['is_entry_hour'] = (hour == entry_hour)
    out['is_exit_hour'] = (hour == exit_hour)
    out['hold_bars_param'] = float(hold_bars)
    out['umbral_ret_param'] = float(umbral_ret)
    return out


def generate_signals(df, entry_hour, exit_hour, umbral_ret, atr_mult, hold_bars):
    ind = indicators(df, entry_hour, exit_hour, umbral_ret, atr_mult, hold_bars)

    idx = df.index
    dayofweek = idx.dayofweek  # lunes=0, ..., viernes=4
    hour = idx.hour

    # --- ENTRADA ---
    # Barra del viernes cuyo cierre coincide con entry_hour (tarde de Londres)
    is_friday_entry_bar = (dayofweek == 4) & (hour == entry_hour)

    # Descarga de inventario confirmada: el retorno acumulado del viernes (desde su
    # apertura hasta esta barra ya cerrada) es negativo por debajo de -umbral_ret
    inventory_dump = ind['ret_since_day_open'] < -umbral_ret

    entries = (is_friday_entry_bar & inventory_dump).fillna(False).astype(bool)

    # --- SALIDA POR TIEMPO ---
    # Barra del lunes cuyo cierre coincide con exit_hour. Como tras un viernes el
    # siguiente dia con barras es el lunes (fin de semana sin operativa), esta barra
    # es, por construccion del calendario, la correspondiente al viernes de entrada.
    is_monday_exit_bar = (dayofweek == 0) & (hour == exit_hour)

    # --- SALIDA POR FALLBACK (festivo el lunes objetivo) ---
    # Conteo de barras transcurridas desde la ultima entrada (solo usa pasado/presente)
    entry_group = entries.cumsum()
    bars_since_entry = df.groupby(entry_group).cumcount()
    fallback_exit = (bars_since_entry == hold_bars) & (entry_group > 0)

    # --- SALIDA POR STOP (ATR de 14 barras medido en la entrada) ---
    entry_price = df['close'].where(entries).ffill()
    entry_atr = ind['atr14'].where(entries).ffill()
    stop_level = entry_price - atr_mult * entry_atr
    stop_hit = (df['low'] <= stop_level).fillna(False)

    exits = (is_monday_exit_bar | fallback_exit | stop_hit) & (entry_group > 0)
    exits = exits.fillna(False).astype(bool)

    return entries, exits