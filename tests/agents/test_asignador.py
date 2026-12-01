"""Asignador de Thompson sampling sobre celdas (decisions/0185)."""
from __future__ import annotations

import re
from collections import Counter

import pytest

from team_agent.agents.asignador import (
    ALFA0, Asignada, candidatas, cumple, describir_celda, posterior, sortear, tipo_sugerido)
from team_agent.agents.terreno import FAMILIAS, Celda, MapaTerreno
from team_agent.schemas.strategy import StrategyIdea


def c(f, tf, inst, envios, apr):
    return Celda(f, tf, inst, envios, apr, envios - apr, 0, 0)


def mapa(*celdas):
    return MapaTerreno(team="t", hasta_sesion=10, celdas=tuple(celdas))


def test_candidatas_cubren_familias_timeframes_e_instrumentos_y_los_pares_del_mapa():
    m = mapa(c("pares", "1h", "par:fx/fx", 40, 1))
    cs = candidatas(m)
    assert ("tendencia", "4h", "xauusd") in cs
    assert ("pares", "1h", "par:fx/fx") in cs
    assert not any(f == "otros" for f, _, _ in cs)
    # "pares" sobre un instrumento suelto no es una celda que se pueda pedir
    assert not any(f == "pares" and not i.startswith("par:") for f, _, i in cs)
    assert len(cs) == 8 * 5 * 35 + 1


def test_la_previa_de_una_celda_vacia_es_la_tasa_de_su_familia_en_ese_marco():
    from team_agent.agents.asignador import tasa_de_familia
    m = mapa(c("tendencia", "4h", "ndx", 98, 19))
    g = 20 / 100                                              # global (19+1)/(98+2)
    fam = (19 + ALFA0 * g) / (98 + ALFA0)
    assert tasa_de_familia(m, "tendencia", "4h") == pytest.approx(fam)
    a, b = posterior(("tendencia", "4h", "xauusd"), m)
    assert (a, b) == pytest.approx((ALFA0 * fam, ALFA0 * (1 - fam)))


def test_la_posterior_suma_lo_observado_en_la_celda():
    m = mapa(c("tendencia", "4h", "ndx", 98, 19))
    fam = (19 + ALFA0 * 0.2) / (98 + ALFA0)
    a, b = posterior(("tendencia", "4h", "ndx"), m)
    assert (a, b) == pytest.approx((ALFA0 * fam + 19, ALFA0 * (1 - fam) + 79))


def test_sin_marginal_usa_la_tasa_global():
    m = mapa(c("tendencia", "4h", "ndx", 48, 4))            # global (4+1)/(48+2) = 0,1, sin marginal
    a, b = posterior(("calendario", "15min", "eurusd"), m)
    assert (a, b) == pytest.approx((ALFA0 * 0.1, ALFA0 * 0.9))


def test_es_determinista_con_la_misma_semilla_y_cambia_con_otra():
    m = mapa(c("tendencia", "4h", "ndx", 98, 19), c("reversion", "1h", "eurusd", 50, 1))
    assert sortear(m, 20, "claude-cli:421") == sortear(m, 20, "claude-cli:421")
    assert sortear(m, 20, "claude-cli:421") != sortear(m, 20, "claude-cli:422")
    assert len(sortear(m, 20, "x")) == 20


def test_la_familia_buena_se_lleva_la_mayoria_y_una_celda_esteril_casi_nada():
    """Thompson con muchas celdas: la familia que aprueba concentra los envíos, pero
    dentro de ella explora instrumentos nuevos; una celda probada y estéril no sale."""
    celdas = [c("tendencia", "4h", "ndx", 100, 30)]
    celdas += [c(f, tf, "eurusd", 100, 2) for f in FAMILIAS if f not in ("otros", "pares")
               for tf in ("15min", "30min", "1h", "2h", "4h")]
    d = sortear(mapa(*celdas), 10_000, "s")
    assert sum(1 for x in d if (x.familia, x.timeframe) == ("tendencia", "4h")) > 5_000
    assert Counter(d)[("reversion", "1h", "eurusd")] < 100


def test_la_tasa_de_una_familia_con_pocos_envios_se_contrae_hacia_la_global():
    """Sin contraer, 0 de 3 daba 20% por el suavizado de Laplace (decisions/0187)."""
    from team_agent.agents.asignador import tasa_de_familia, tasa_global
    m = mapa(c("primas", "15min", "eurusd", 3, 0), c("tendencia", "4h", "ndx", 1000, 40))
    assert tasa_de_familia(m, "primas", "15min") < tasa_global(m)


def test_una_celda_vacia_de_una_familia_fuerte_sale_mas_que_una_de_una_esteril():
    m = mapa(c("tendencia", "4h", "ndx", 200, 40), c("calendario", "4h", "ndx", 200, 0))
    n = Counter(sortear(m, 20_000, "s"))
    assert n[("tendencia", "4h", "xauusd")] > 3 * max(1, n[("calendario", "4h", "xauusd")])


def test_el_texto_de_la_celda_no_lleva_decimales():
    for celda in [("tendencia", "4h", "xauusd"), ("pares", "1h", "par:fx/met")]:
        t = describir_celda(celda)
        assert not re.search(r"\d[.,]\d", t)
        assert tipo_sugerido(celda[0]) in t


def _idea(tipo, inst, tf):
    return StrategyIdea(name="x", source="self-generated", type=tipo, rationale="r",
                        entry_condition="e", exit_condition="s", instruments=inst, timeframe=tf,
                        risk_profile="moderate", regime_fit=["bull"], param_hints={})


def test_cumple_compara_familia_marco_e_instrumento_agregado():
    assert cumple(_idea("trend_following", ["XAUUSD"], "4h"), ("tendencia", "4h", "xauusd"))
    assert not cumple(_idea("mean_reversion", ["xauusd"], "4h"), ("tendencia", "4h", "xauusd"))
    assert not cumple(_idea("trend", ["xauusd"], "1h"), ("tendencia", "4h", "xauusd"))
    assert cumple(_idea("pairs_spread", ["eurusd", "gbpusd"], "1h"), ("pares", "1h", "par:fx/fx"))
    assert not cumple(_idea("pairs_spread", ["eurusd"], "1h"), ("pares", "1h", "par:fx/fx"))


def test_asignada_es_una_tupla_con_nombres():
    a = Asignada("tendencia", "4h", "xauusd")
    assert a == ("tendencia", "4h", "xauusd") and a.familia == "tendencia"
