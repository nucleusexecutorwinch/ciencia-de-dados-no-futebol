"""Testes sem rede: python3 -m unittest discover -s tests -v"""

import json
import math
import os
import random
import sys
import tempfile
import unittest
from datetime import date, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dados import (brasileirao_2025, chutes_do_evento, ler_openfootball,  # noqa: E402
                       nome_time, premier_league)
from src.models import (CASA, EMPATE, FORA, Elo, Partida, Poisson,  # noqa: E402
                        XGLogistico, angulo, atributos, brier, distancia,
                        log_loss, pmf_poisson, rps)

D0 = date(2024, 1, 1)


def jogo(m, v, gm, gv, dias=0, temporada=""):
    return Partida(D0 + timedelta(days=dias), m, v, gm, gv, temporada)


def amostra_poisson(rng, lam):
    """Knuth: suficiente para médias pequenas como as de gols."""
    limite, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= limite:
            return k
        k += 1


class TestElo(unittest.TestCase):
    def test_times_iguais_sem_mando(self):
        e = Elo(mando=0)
        self.assertAlmostEqual(e.expectativa("A", "B"), 0.5)
        casa, emp, fora = e.probabilidades("A", "B")
        self.assertAlmostEqual(casa + emp + fora, 1.0)
        self.assertAlmostEqual(casa, fora)

    def test_mando_favorece_o_mandante(self):
        e = Elo(mando=60)
        self.assertGreater(e.expectativa("A", "B"), 0.5)

    def test_atualizacao_soma_zero(self):
        e = Elo(k=20, mando=0)
        e.atualizar(jogo("A", "B", 2, 0))
        self.assertAlmostEqual(e.ratings["A"], 1510.0)
        self.assertAlmostEqual(e.ratings["B"], 1490.0)
        self.assertAlmostEqual(sum(e.ratings.values()), 3000.0)

    def test_empate_entre_iguais_nao_muda(self):
        e = Elo(mando=0)
        e.atualizar(jogo("A", "B", 1, 1))
        self.assertAlmostEqual(e.ratings["A"], 1500.0)

    def test_promovido_herda_media_de_quem_caiu(self):
        e = Elo(ratings={"A": 1600.0, "B": 1400.0, "C": 1380.0})
        e.nova_temporada({"A", "D"})
        self.assertEqual(set(e.ratings), {"A", "D"})
        self.assertAlmostEqual(e.ratings["D"], 1390.0)


class TestPoisson(unittest.TestCase):
    def test_pmf_soma_um(self):
        self.assertAlmostEqual(sum(pmf_poisson(k, 1.4) for k in range(40)), 1.0)

    def test_recupera_parametros(self):
        rng = random.Random(7)
        ataque = {"A": 1.5, "B": 1.0, "C": 0.8, "D": 0.7}
        defesa = {"A": 0.6, "B": 1.0, "C": 1.1, "D": 1.3}
        # normaliza como o modelo: média 1
        ma = sum(ataque.values()) / 4
        md = sum(defesa.values()) / 4
        ataque = {t: v / ma for t, v in ataque.items()}
        defesa = {t: v / md for t, v in defesa.items()}
        base, mando = 1.1, 1.3
        jogos, dia = [], 0
        for _ in range(400):
            for m in ataque:
                for v in ataque:
                    if m == v:
                        continue
                    gm = amostra_poisson(rng, base * mando * ataque[m] * defesa[v])
                    gv = amostra_poisson(rng, base * ataque[v] * defesa[m])
                    jogos.append(jogo(m, v, gm, gv, dia))
            dia += 1
        mod = Poisson(xi=0.0).ajustar(jogos)
        self.assertAlmostEqual(mod.mando, mando, delta=0.05)
        self.assertAlmostEqual(mod.base, base, delta=0.05)
        for t in ataque:
            self.assertAlmostEqual(mod.ataque[t], ataque[t], delta=0.05)
            self.assertAlmostEqual(mod.defesa[t], defesa[t], delta=0.05)

    def test_probabilidades_somam_um(self):
        jogos = [jogo("A", "B", 2, 1), jogo("B", "A", 0, 0, 7), jogo("A", "B", 1, 3, 14)]
        mod = Poisson().ajustar(jogos, peso_prior=1)
        p = mod.probabilidades("A", "B")
        self.assertAlmostEqual(sum(p), 1.0)
        self.assertTrue(all(0 < x < 1 for x in p))

    def test_prior_evita_ataque_zero(self):
        # A não marcou em dois jogos: sem prior, o ataque vai a zero
        jogos = [jogo("A", "B", 0, 2), jogo("B", "A", 1, 0, 7),
                 jogo("B", "C", 1, 1, 14), jogo("C", "B", 2, 1, 21)]
        self.assertLess(Poisson().ajustar(jogos).ataque["A"], 0.01)
        self.assertGreater(Poisson().ajustar(jogos, peso_prior=3).ataque["A"], 0.3)


class TestXG(unittest.TestCase):
    def test_geometria(self):
        self.assertAlmostEqual(distancia(108, 40), 12.0)
        # na linha do gol, entre as traves, o ângulo é pi
        self.assertAlmostEqual(angulo(119.999999, 40), math.pi, places=4)
        self.assertGreater(angulo(108, 40), angulo(108, 20))

    def test_recupera_coeficientes(self):
        rng = random.Random(3)
        verdade = [-0.5, -0.12, 1.6, -1.0]
        X, y = [], []
        for _ in range(20000):
            c = {"x": rng.uniform(85, 118), "y": rng.uniform(15, 65), "cabeca": rng.random() < 0.2}
            x = atributos(c)
            p = 1 / (1 + math.exp(-sum(a * b for a, b in zip(verdade, x))))
            X.append(x)
            y.append(1 if rng.random() < p else 0)
        m = XGLogistico(l2=0).ajustar(X, y)
        for a, b in zip(m.coef, verdade):
            self.assertAlmostEqual(a, b, delta=0.25)

    def test_chutes_do_evento(self):
        def ev(tipo, periodo=1, gol=False, parte="Right Foot"):
            e = {"type": {"name": tipo}, "period": periodo, "team": {"name": "X"},
                 "location": [100.0, 40.0]}
            if tipo == "Shot":
                e["shot"] = {"body_part": {"name": parte}, "type": {"name": "Open Play"},
                             "outcome": {"name": "Goal" if gol else "Saved"},
                             "statsbomb_xg": 0.1}
            return e
        eventos = [ev("Pass"), ev("Shot", gol=True), ev("Shot", parte="Head"), ev("Shot", periodo=5)]
        chutes = chutes_do_evento(eventos)
        self.assertEqual(len(chutes), 2)
        self.assertEqual([c["gol"] for c in chutes], [1, 0])
        self.assertEqual([c["cabeca"] for c in chutes], [False, True])


class TestMetricas(unittest.TestCase):
    def test_uniforme(self):
        probs = [(1 / 3, 1 / 3, 1 / 3)] * 3
        res = [CASA, EMPATE, FORA]
        self.assertAlmostEqual(log_loss(probs, res), math.log(3))
        self.assertAlmostEqual(brier(probs, res), 2 / 3)

    def test_perfeito(self):
        probs = [(1.0, 0.0, 0.0), (0.0, 0.0, 1.0)]
        res = [CASA, FORA]
        self.assertAlmostEqual(brier(probs, res), 0.0)
        self.assertAlmostEqual(rps(probs, res), 0.0)

    def test_rps_pune_mais_o_erro_distante(self):
        perto = rps([(0.0, 1.0, 0.0)], [CASA])
        longe = rps([(0.0, 0.0, 1.0)], [CASA])
        self.assertLess(perto, longe)


class TestDados(unittest.TestCase):
    def test_nome_time(self):
        self.assertEqual(nome_time("Chelsea FC"), "Chelsea")
        self.assertEqual(nome_time("AFC Bournemouth"), "AFC Bournemouth")
        self.assertEqual(nome_time("Sunderland AFC"), "Sunderland")

    def test_dois_formatos_de_placar(self):
        bruto = {"matches": [
            {"date": "2025-03-29", "team1": "A FC", "team2": "B", "score": [2, 1]},
            {"date": "2025-03-30", "team1": "B", "team2": "A", "score": {"ft": [0, 0]}},
            {"date": "2025-04-01", "team1": "A", "team2": "B"},
        ]}
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(bruto, f)
        try:
            ps = ler_openfootball(f.name)
        finally:
            os.unlink(f.name)
        self.assertEqual(len(ps), 2)
        self.assertEqual(ps[0].mandante, "A")
        self.assertEqual(ps[0].resultado, CASA)
        self.assertEqual(ps[1].resultado, EMPATE)

    def test_arquivos_do_repositorio(self):
        pl = premier_league()
        self.assertEqual(len(pl), 3800)
        self.assertEqual(len({p.temporada for p in pl}), 10)
        br = brasileirao_2025()
        self.assertEqual(len(br), 380)
        self.assertEqual(len({p.mandante for p in br}), 20)


if __name__ == "__main__":
    unittest.main()
