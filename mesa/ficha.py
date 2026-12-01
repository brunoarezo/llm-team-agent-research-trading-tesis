"""Lo que un analista sabría del instrumento antes de proponer nada.

Se calcula SOLO con el tramo de ajuste. No corre backtests: son estadísticas
descriptivas de las barras, para que el Investigador y los Escépticos puedan
razonar sobre cuántas operaciones caben, a qué horas hay mercado y cuánto se
mueve el precio (decisions/0126).
"""
from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict

from team_agent.config.costs import cost_for

NOTA = ("Las horas son las del bróker (hora de Nueva York + 7). La barra de las "
        "00:00 no se puede operar en el bróker real (decisions/0109). El coste "
        "de ida y vuelta lo paga cada operación cerrada, y el laboratorio exige "
        "que el edge sobreviva al doble ya en el tramo de ajuste.")


class FichaInstrumento(BaseModel):
    model_config = ConfigDict(extra="forbid")

    symbol: str
    timeframe: str
    barras_por_anio: int
    barras_en_el_tramo_de_ajuste: int
    anios_en_el_tramo_de_ajuste: float
    horas_con_barras: list[int]
    fraccion_de_barras_a_medianoche: float
    volatilidad_anualizada: float
    movimiento_medio_por_barra: float
    tiene_volumen: bool
    # Coste de ida y vuelta en puntos básicos del nocional (horquilla más
    # comisión, config/costs.py). Es config, no una medición del precio: no
    # cruza ninguna frontera (decisions/0146).
    coste_ida_y_vuelta_bps: float
    # El mismo coste expresado en la unidad con la que el modelo razona: cuántos
    # movimientos medios de barra hay que ganar solo para pagarlo. Con 3,0, una
    # estrategia que capture un movimiento de barra por operación pierde.
    coste_en_movimientos_de_barra: float
    nota: str


def ficha_instrumento(datos, symbol: str, timeframe: str) -> FichaInstrumento:
    symbol = symbol.lower()
    df = datos.get(symbol, timeframe).in_sample
    anios = max((df.index[-1] - df.index[0]).days / 365.25, 1e-9)
    barras_por_anio = int(round(len(df) / anios))
    r = np.log(df["close"]).diff().dropna()
    rt_bps = cost_for(symbol).round_trip_bps
    movimiento = float(df["close"].pct_change().abs().mean())
    return FichaInstrumento(
        symbol=symbol,
        timeframe=timeframe,
        barras_por_anio=barras_por_anio,
        barras_en_el_tramo_de_ajuste=int(len(df)),
        anios_en_el_tramo_de_ajuste=round(float(anios), 2),
        horas_con_barras=sorted(int(h) for h in set(df.index.hour)),
        fraccion_de_barras_a_medianoche=round(float((df.index.hour == 0).mean()), 4),
        volatilidad_anualizada=round(float(r.std() * np.sqrt(barras_por_anio)), 4),
        movimiento_medio_por_barra=round(movimiento, 6),
        tiene_volumen=bool((df["volume"] > 0).any()),
        coste_ida_y_vuelta_bps=round(rt_bps, 4),
        coste_en_movimientos_de_barra=(
            round((rt_bps / 1e4) / movimiento, 2) if movimiento > 0 else 0.0),
        nota=NOTA,
    )
