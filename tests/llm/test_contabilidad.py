"""El gasto se reparte por rol, no solo por cliente.

En un equipo homogéneo los ocho roles comparten el mismo objeto cliente: el
total salía bien y el reparto no existía, así que no se podía responder cuánto
se lleva el Challenger frente al Evaluator (decisions/0041).
"""

from __future__ import annotations

import threading

import pytest

from team_agent.llm.client import RespuestaTruncada, Usage
from team_agent.llm.contabilidad import Contable, Libro, repartir


class ClienteFalso:
    """Contabiliza como el de verdad: acumula en `usage` en cada llamada."""

    def __init__(self, out=100, revienta=False):
        self.usage = Usage()
        self.model = "kimi-k3"
        self.out = out
        self.revienta = revienta

    def complete(self, prompt: str) -> str:
        self.usage.add(10, self.out)
        if self.revienta:
            raise RespuestaTruncada("parcial", 16000)
        return "ok"


def test_atribuye_cada_llamada_a_su_rol():
    compartido = ClienteFalso()
    por_rol, libro = repartir({"coder": compartido, "challenger": compartido})

    por_rol["coder"].complete("x")
    por_rol["coder"].complete("x")
    por_rol["challenger"].complete("x")

    g = libro.por_rol()
    assert g["coder"].calls == 2
    assert g["challenger"].calls == 1
    assert g["coder"].output_tokens == 200
    assert g["challenger"].output_tokens == 100


def test_el_total_coincide_con_el_del_cliente():
    """El reparto no puede perder ni inventar tokens."""
    compartido = ClienteFalso()
    por_rol, libro = repartir({"a": compartido, "b": compartido, "c": compartido})
    for rol in por_rol.values():
        rol.complete("x")

    assert libro.total().output_tokens == compartido.usage.output_tokens
    assert libro.total().calls == compartido.usage.calls


def test_una_llamada_fallida_se_cuenta_igual():
    """Se paga y se espera igual; un equipo que reintenta mucho es más caro."""
    por_rol, libro = repartir({"coder": ClienteFalso(revienta=True)})
    with pytest.raises(RespuestaTruncada):
        por_rol["coder"].complete("x")

    g = libro.por_rol()["coder"]
    assert g.calls == 1 and g.failures == 1
    assert g.output_tokens == 100, "los tokens gastados antes de reventar cuentan"


def test_mide_el_tiempo_de_cada_rol():
    import time

    class Lento(ClienteFalso):
        def complete(self, prompt):
            time.sleep(0.05)
            return super().complete(prompt)

    por_rol, libro = repartir({"coder": Lento()})
    por_rol["coder"].complete("x")
    # Margen por la granularidad del reloj en Windows (~15 ms): lo que se
    # comprueba es que se mide, no la precision del cronometro.
    assert libro.por_rol()["coder"].seconds >= 0.03


def test_es_seguro_entre_hilos():
    """Con las ideas en paralelo, varios roles anotan a la vez."""
    libro = Libro()
    hilos = [threading.Thread(target=lambda: [libro.anotar("coder", 1, 1, 0.0)
                                              for _ in range(500)])
             for _ in range(8)]
    for h in hilos:
        h.start()
    for h in hilos:
        h.join()
    assert libro.por_rol()["coder"].calls == 4000


def test_el_envoltorio_no_cambia_lo_que_ve_el_agente():
    """Cumple el mismo protocolo: los agentes no se enteran."""
    c = Contable(ClienteFalso(), "coder")
    assert c.complete("x") == "ok"
    assert c.model == "kimi-k3"
    assert c.usage.calls == 1


def test_el_reparto_es_correcto_con_los_roles_EN_PARALELO():
    """El fallo real que esto fija.

    `Contable` medía el acumulado del cliente antes y después de cada llamada.
    Con las ideas en paralelo (decisions/0035) los ocho roles comparten el mismo
    objeto, así que el delta de un hilo incluía lo que gastaron los otros
    mientras tanto.

    En una sesión de 20 ideas el reparto sumaba 830.497 tokens cuando el gasto
    real eran 362.811. **Las llamadas cuadraban** —53 en ambos— y eso es lo que
    hacía el error difícil de ver: solo los tokens estaban inflados.
    """
    from concurrent.futures import ThreadPoolExecutor

    compartido = ClienteFalso(out=100)
    por_rol, libro = repartir({f"rol{i}": compartido for i in range(4)})

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda kv: [kv[1].complete("x") for _ in range(25)],
                      por_rol.items()))

    total = libro.total()
    assert total.calls == compartido.usage.calls == 100
    assert total.output_tokens == compartido.usage.output_tokens == 10_000, (
        f"el reparto suma {total.output_tokens} y el gasto real es "
        f"{compartido.usage.output_tokens}"
    )
    # Y cada rol se queda exactamente con lo suyo.
    for g in libro.por_rol().values():
        assert g.calls == 25 and g.output_tokens == 2_500


def test_una_llamada_sin_consumo_no_hereda_la_anterior():
    """Un error antes de responder no debe cargar el gasto de la llamada previa."""
    class AVecesFalla(ClienteFalso):
        def __init__(self):
            super().__init__()
            self.n = 0

        def complete(self, prompt):
            self.n += 1
            if self.n == 2:
                raise RuntimeError("se cayo la red antes de responder")
            return super().complete(prompt)

    por_rol, libro = repartir({"coder": AVecesFalla()})
    por_rol["coder"].complete("x")
    with pytest.raises(RuntimeError):
        por_rol["coder"].complete("x")

    g = libro.por_rol()["coder"]
    assert g.calls == 2 and g.failures == 1
    assert g.output_tokens == 100, "la segunda llamada no gasto nada"
