"""Tests for the flow-based structural causal model."""

import math

import pytest
import torch

from medlatents.causal import (
    CausalGraph,
    FlowSCM,
    TabularCodec,
    Variable,
    fill_gaps,
    refine_mechanisms,
)


def toy_graph() -> CausalGraph:
    return CausalGraph(
        [
            Variable("a"),
            Variable("c", "categorical", num_classes=2),
            Variable("b", parents=("a", "c")),
            Variable("k", "categorical", parents=("b",), num_classes=3),
        ]
    )


def toy_data(n: int, seed: int = 0) -> dict[str, torch.Tensor]:
    """b = 1.5 a + 2 c + 0.5 noise; k is b cut into three classes."""
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(n, generator=g)
    c = torch.randint(0, 2, (n,), generator=g)
    b = 1.5 * a + 2.0 * c + 0.5 * torch.randn(n, generator=g)
    k = (b > 0).long() + (b > 2).long()
    return {"a": a, "c": c, "b": b, "k": k}


class TestGraph:
    def test_order_puts_parents_first(self):
        graph = toy_graph()
        for name in graph.order:
            for parent in graph[name].parents:
                assert graph.order.index(parent) < graph.order.index(name)

    def test_cycle_is_rejected(self):
        with pytest.raises(ValueError, match="cycle"):
            CausalGraph([Variable("x", parents=("y",)), Variable("y", parents=("x",))])

    def test_unknown_parent_and_duplicates_are_rejected(self):
        with pytest.raises(ValueError, match="unknown parent"):
            CausalGraph([Variable("x", parents=("nope",))])
        with pytest.raises(ValueError, match="duplicate"):
            CausalGraph([Variable("x"), Variable("x")])
        with pytest.raises(ValueError, match="num_classes"):
            Variable("x", "categorical")

    def test_descendants(self):
        graph = toy_graph()
        assert graph.descendants(["a"]) == {"b", "k"}
        assert graph.descendants(["b"]) == {"k"}
        assert graph.descendants(["k"]) == set()


class TestFlowSCM:
    def test_loss_ignores_missing_values(self):
        torch.manual_seed(0)
        model = FlowSCM(toy_graph(), width=32, embed_dim=16)
        batch = toy_data(64)
        batch["b"][:20] = math.nan
        batch["c"][10:30] = -1
        loss, terms = model.loss(batch)
        assert torch.isfinite(loss)
        assert set(terms) == {"a", "c", "b", "k"}
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

    def test_abduction_inverts_generation(self):
        """Noise -> values -> noise -> values is the identity, trained or not."""
        torch.manual_seed(0)
        model = FlowSCM(toy_graph(), width=32, embed_dim=16, ode_steps=32)
        for p in model.velocity.parameters():  # a non-trivial, untrained vector field
            torch.nn.init.normal_(p, std=0.2)
        first = model.sample(128)
        again = model.generate(model.abduct(first))
        assert torch.allclose(first["a"], again["a"], atol=1e-3)
        assert torch.allclose(first["b"], again["b"], atol=1e-3)
        assert (first["c"] == again["c"]).all()
        assert (first["k"] == again["k"]).all()

    def test_counterfactual_leaves_non_descendants_untouched(self):
        torch.manual_seed(0)
        model = FlowSCM(toy_graph(), width=32, embed_dim=16)
        batch = toy_data(32)
        out = model.counterfactual(batch, {"b": batch["b"] + 1.0})
        assert torch.equal(out["a"], batch["a"])
        assert torch.equal(out["c"], batch["c"])
        assert torch.equal(out["b"], batch["b"] + 1.0)
        assert out["k"].shape == batch["k"].shape

    def test_counterfactual_imputes_missing_values(self):
        torch.manual_seed(0)
        model = FlowSCM(toy_graph(), width=32, embed_dim=16)
        batch = toy_data(32)
        batch["a"][:8] = math.nan
        batch["k"][4:12] = -1
        out = model.counterfactual(batch, {"c": torch.ones(32, dtype=torch.long)})
        assert not torch.isnan(out["a"]).any()
        assert torch.equal(out["a"][8:], batch["a"][8:])
        assert (out["k"] >= 0).all()

    def test_learns_mechanism_and_counterfactual(self):
        """After a short CPU fit: do(c) shifts b by 2, and do(a + 1) shifts b by 1.5."""
        torch.manual_seed(0)
        torch.set_num_threads(2)
        model = FlowSCM(toy_graph(), width=64, embed_dim=32, blocks=2, parent_dropout=0.0)
        opt = torch.optim.Adam(model.parameters(), lr=2e-3)
        data = toy_data(8192)
        for step in range(1200):
            idx = torch.randint(0, 8192, (512,), generator=torch.Generator().manual_seed(step))
            loss, _ = model.loss({k: v[idx] for k, v in data.items()})
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()

        on = model.sample(4000, {"c": torch.ones(4000, dtype=torch.long)})
        off = model.sample(4000, {"c": torch.zeros(4000, dtype=torch.long)})
        assert abs(float(on["b"].mean() - off["b"].mean()) - 2.0) < 0.3

        test = toy_data(1000, seed=1)
        out = model.counterfactual(test, {"a": test["a"] + 1.0})
        shift = out["b"] - test["b"]  # the additive-noise truth is exactly 1.5 for every row
        assert abs(float(shift.mean()) - 1.5) < 0.25
        assert float(shift.std()) < 0.35
        truth = ((test["b"] + 1.5) > 0).long() + ((test["b"] + 1.5) > 2).long()
        assert float((out["k"] == truth).float().mean()) > 0.85


def fit(model: FlowSCM, data: dict[str, torch.Tensor], steps: int, batch: int = 512) -> None:
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    n = len(next(iter(data.values())))
    for step in range(steps):
        idx = torch.randint(0, n, (batch,), generator=torch.Generator().manual_seed(step))
        loss, _ = model.loss({k: v[idx] for k, v in data.items()})
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()


class TestCategoricalAbduction:
    def test_posterior_noise_regenerates_the_class_and_varies(self):
        torch.manual_seed(0)
        model = FlowSCM(toy_graph(), width=32, embed_dim=16)
        for p in model.velocity.parameters():
            torch.nn.init.normal_(p, std=0.2)
        first = model.sample(256)
        one, two = model.abduct(first), model.abduct(first)
        assert not torch.equal(one["k"], two["k"])  # a draw, not a point
        assert torch.equal(one["a"], two["a"])  # continuous noise is unique
        for noise in (one, two):
            again = model.generate(noise)
            assert (again["c"] == first["c"]).all() and (again["k"] == first["k"]).all()

    def test_slice_sampling_moves_rows_rejection_cannot(self):
        """With rejection off, every row starts at the vertex inverse; slice steps must move it."""
        torch.manual_seed(0)
        model = FlowSCM(toy_graph(), width=32, embed_dim=16, posterior_tries=0)
        for p in model.velocity.parameters():
            torch.nn.init.normal_(p, std=0.2)
        first = model.sample(256)
        point = model.abduct(first, posterior=False)
        drawn = model.abduct(first)
        moved = (drawn["k"] - point["k"]).abs().amax(dim=1) > 1e-4
        assert moved.float().mean() > 0.9
        again = model.generate(drawn)
        assert (again["k"] == first["k"]).all()
        model.slice_steps = 0
        assert torch.equal(model.abduct(first)["k"], point["k"])

    def test_counterfactual_rate_matches_the_interventional_rate(self):
        """P(y=1) is 0.2 when x=0 and 0.7 when x=1; flipping x must give 0.7, not 1."""
        torch.manual_seed(0)
        torch.set_num_threads(2)
        graph = CausalGraph(
            [
                Variable("x", "categorical", num_classes=2),
                Variable("y", "categorical", parents=("x",), num_classes=2),
            ]
        )
        g = torch.Generator().manual_seed(0)
        x = torch.randint(0, 2, (8192,), generator=g)
        y = (torch.rand(8192, generator=g) < torch.where(x == 1, 0.7, 0.2)).long()
        model = FlowSCM(graph, width=64, embed_dim=32, blocks=2, parent_dropout=0.0)
        fit(model, {"x": x, "y": y}, 800)

        rows = {"x": torch.zeros(4000, dtype=torch.long)}
        rows["y"] = (torch.rand(4000, generator=g) < 0.2).long()
        do = {"x": torch.ones(4000, dtype=torch.long)}
        out = model.counterfactual(rows, do)
        assert abs(float(out["y"].float().mean()) - 0.7) < 0.06
        assert float(out["y"][rows["y"] == 1].float().mean()) > 0.97  # monotone: a 1 stays a 1
        point = model.generate(model.abduct(rows, posterior=False), do, keep=rows)
        # The vertex inverse moves every row of a class together, so its rate is far off.
        assert abs(float(point["y"].float().mean()) - 0.7) > 0.2


class TestOptionalVariables:
    @staticmethod
    def graph() -> CausalGraph:
        return CausalGraph(
            [
                Variable("seq", "categorical", num_classes=2),
                Variable("ti", parents=("seq",), optional=True),
                Variable("after", parents=("ti",)),
            ]
        )

    @staticmethod
    def data(n: int, seed: int = 0) -> dict[str, torch.Tensor]:
        """ti is recorded for every seq=1 row and for 10% of seq=0 rows."""
        g = torch.Generator().manual_seed(seed)
        seq = torch.randint(0, 2, (n,), generator=g)
        ti = 2.0 * seq + 0.3 * torch.randn(n, generator=g)
        ti[(seq == 0) & (torch.rand(n, generator=g) > 0.1)] = math.nan
        after = torch.nan_to_num(ti, nan=-3.0) + 0.2 * torch.randn(n, generator=g)
        return {"seq": seq, "ti": ti, "after": after}

    def test_loss_has_a_recorded_term(self):
        model = FlowSCM(self.graph(), width=32, embed_dim=16)
        loss, terms = model.loss(self.data(64))
        assert set(terms) == {"seq", "ti", "after", "ti?"} and torch.isfinite(loss)

    def test_samples_and_counterfactuals_follow_the_recorded_mechanism(self):
        torch.manual_seed(0)
        torch.set_num_threads(2)
        model = FlowSCM(self.graph(), width=64, embed_dim=32, blocks=2, parent_dropout=0.0)
        fit(model, self.data(8192), 800)

        s = model.sample(4000)
        rate = [float((~torch.isnan(s["ti"][s["seq"] == c])).float().mean()) for c in (0, 1)]
        assert abs(rate[0] - 0.1) < 0.05 and rate[1] > 0.95
        assert not torch.isnan(s["after"]).any()  # a non-optional child is always generated
        gap = torch.isnan(s["ti"])
        assert abs(float(s["after"][gap].mean()) + 3.0) < 0.3  # and it saw "ti is missing"

        rows = self.data(2000, seed=1)
        rows = {k: v[rows["seq"] == 0] for k, v in rows.items()}
        n = len(rows["seq"])
        same = model.counterfactual(rows, {"seq": torch.zeros(n, dtype=torch.long)})
        assert torch.equal(torch.isnan(same["ti"]), torch.isnan(rows["ti"]))  # no edit, same gaps
        out = model.counterfactual(rows, {"seq": torch.ones(n, dtype=torch.long)})
        assert float((~torch.isnan(out["ti"])).float().mean()) > 0.95  # ti appears
        assert abs(float(out["ti"].nanmean()) - 2.0) < 0.3
        off = model.counterfactual(rows, {"ti": torch.full((n,), math.nan)})  # do(not recorded)
        assert torch.isnan(off["ti"]).all() and abs(float(off["after"].mean()) + 3.0) < 0.3


class TestVectorVariables:
    def test_vector_round_trip_and_missing(self):
        torch.manual_seed(0)
        graph = CausalGraph(
            [Variable("where", size=5), Variable("size", parents=("where",), optional=True)]
        )
        model = FlowSCM(graph, width=32, embed_dim=16, ode_steps=32)
        for p in model.velocity.parameters():
            torch.nn.init.normal_(p, std=0.2)
        first = model.sample(64)
        assert first["where"].shape == (64, 5)
        again = model.generate(model.abduct(first))
        assert torch.allclose(first["where"], again["where"], atol=1e-3)
        assert torch.equal(torch.isnan(first["size"]), torch.isnan(again["size"]))

        batch = {"where": first["where"].clone(), "size": first["size"].clone()}
        batch["where"][:10] = math.nan
        loss, _ = model.loss(batch)
        assert torch.isfinite(loss)
        filled = model.impute(batch)
        assert not torch.isnan(filled["where"]).any()
        assert torch.equal(filled["where"][10:], batch["where"][10:])
        with pytest.raises(ValueError, match="size"):
            Variable("k", "categorical", num_classes=3, size=2)

    def test_binary_vector_follows_its_parent_in_counterfactuals(self):
        """A lesion's region flags must appear when the lesion is added.

        ``where`` is all -1 without a lesion and has a random sign pattern with
        one. Inverting the all -1 corner gives one extreme noise that stays near
        that corner under any parent, so only posterior abduction moves it.
        """
        torch.manual_seed(0)
        graph = CausalGraph(
            [
                Variable("lesion", "categorical", num_classes=2),
                Variable("where", parents=("lesion",), size=4, binary=True),
            ]
        )
        n = 4000
        lesion = (torch.rand(n) < 0.5).long()
        flags = torch.where(torch.rand(n, 4) < 0.5, 1.0, -1.0)
        where = torch.where(lesion[:, None] == 1, flags, -torch.ones(n, 4))
        model = FlowSCM(graph, width=64, embed_dim=16, ode_steps=32)
        fit(model, {"lesion": lesion, "where": where}, steps=1500)
        healthy = {"lesion": lesion[lesion == 0][:400], "where": where[lesion == 0][:400]}
        do = {"lesion": torch.ones(400, dtype=torch.long)}
        cf = model.counterfactual(healthy, do)
        share = (cf["where"] > 0).float().mean().item()
        assert 0.35 < share < 0.65, share  # about half the flags set, as in real lesions
        again = model.generate(model.abduct(healthy))
        assert torch.equal(again["where"] > 0, healthy["where"] > 0)
        sick = {"lesion": lesion[lesion == 1][:400], "where": where[lesion == 1][:400]}
        model.posterior_tries = 0  # only the slice sampler can move these rows
        noise = model.abduct(sick)
        assert torch.equal(model.generate(noise)["where"] > 0, sick["where"] > 0)
        point = model.abduct(sick, posterior=False)
        assert ((noise["where"] - point["where"]).abs().amax(dim=1) > 1e-4).float().mean() > 0.9
        with pytest.raises(ValueError, match="binary"):
            Variable("k", "categorical", num_classes=3, binary=True)


class TestTabularCodec:
    def test_round_trip_and_missing(self):
        graph = CausalGraph(
            [Variable("te"), Variable("sex", "categorical", num_classes=2), Variable("age")]
        )
        table = {
            "te": [2.0, 80.0, None, 100.0, 3.0],
            "sex": ["F", "M", "F", "", "F"],
            "age": [30, 41.5, 60, "", 25],
        }
        codec = TabularCodec(graph, log=("te",)).fit(table)
        batch = codec.encode(table)
        assert torch.isnan(batch["te"][2]) and torch.isnan(batch["age"][3])
        assert batch["sex"].tolist() == [0, 1, 0, -1, 0]
        back = codec.decode(batch)
        assert back["sex"] == ["F", "M", "F", None, "F"]
        assert back["te"][2] is None
        assert back["te"][1] == pytest.approx(80.0, rel=1e-4)
        assert back["age"][4] == pytest.approx(25.0, rel=1e-4)

        restored = TabularCodec(graph).load_state(codec.state())
        assert restored.encode(table)["sex"].tolist() == batch["sex"].tolist()
        assert torch.allclose(restored.encode(table)["te"], batch["te"], equal_nan=True)

    def test_vector_columns_pass_through(self):
        graph = CausalGraph([Variable("where", size=3), Variable("age")])
        where = torch.tensor([[1.0, -1.0, -1.0], [math.nan, math.nan, math.nan]])
        codec = TabularCodec(graph).fit({"where": where, "age": [30, 50]})
        batch = codec.encode({"where": where, "age": [30, 50]})
        assert torch.equal(batch["where"][0], where[0]) and torch.isnan(batch["where"][1]).all()
        assert codec.decode(batch)["where"] == [[1.0, -1.0, -1.0], None]
        assert codec.encode({"age": [30, 50]})["where"].shape == (2, 3)

    def test_class_count_must_match_graph(self):
        graph = CausalGraph([Variable("sex", "categorical", num_classes=3)])
        with pytest.raises(ValueError, match="classes in the data"):
            TabularCodec(graph).fit({"sex": ["F", "M"]})


class TestTiersAndForbiddenEdges:
    def test_tier_order_and_forbidden_edges(self):
        nodes = [
            Variable("source", "categorical", num_classes=3, tier=0),
            Variable("age", parents=("source",), tier=0),
            Variable("brain", parents=("age",), tier=2),
            Variable("slice_mm", parents=("source",), tier=4),
        ]
        graph = CausalGraph(nodes, forbidden=[("source", 2)])
        assert ("source", "slice_mm") in graph.edges()
        with pytest.raises(ValueError, match="forbidden"):
            CausalGraph(
                [*nodes[:2], Variable("brain", parents=("age", "source"), tier=2), nodes[3]],
                [("source", 2)],
            )
        with pytest.raises(ValueError, match="forbidden"):
            CausalGraph(nodes, forbidden=[("source", "slice_mm")])
        with pytest.raises(ValueError, match="back to tier"):
            CausalGraph([*nodes[:3], Variable("x", parents=("brain",), tier=1)])

    def test_without_edge(self):
        graph = toy_graph()
        smaller = graph.without_edge("c", "b")
        assert smaller["b"].parents == ("a",) and graph["b"].parents == ("a", "c")
        with pytest.raises(KeyError):
            graph.without_edge("k", "a")


class TestThresholdMechanism:
    def test_binary_variables_use_one_normal_noise(self):
        torch.manual_seed(0)
        model = FlowSCM(toy_graph(), width=32, embed_dim=16)
        assert model.thresholded == {"c"} and model.noise_dim("c") == 1
        assert "c" not in model.velocity and "c" in model.logit
        assert "c" in FlowSCM(toy_graph(), width=32, embed_dim=16, binary_mechanism="flow").velocity
        for p in model.parameters():
            torch.nn.init.normal_(p, std=0.2)
        rows = model.sample(512)
        one, two = model.abduct(rows), model.abduct(rows)
        assert one["c"].shape == (512, 1) and not torch.equal(one["c"], two["c"])
        assert torch.equal(model.generate(one)["c"], rows["c"])
        assert torch.equal(model.generate(model.abduct(rows, posterior=False))["c"], rows["c"])

    def test_learns_the_marginal_and_its_counterfactuals_are_monotone(self):
        torch.manual_seed(0)
        data = toy_data(8192)
        model = FlowSCM(toy_graph(), width=32, embed_dim=16, parent_dropout=0.0)
        fit(model, data, steps=300)
        rate = float(model.sample(4000)["c"].float().mean())
        assert abs(rate - float(data["c"].float().mean())) < 0.05
        # with a root variable, raising P(c = 1) can only turn 0s into 1s: check via the noise directly
        noise = model.abduct({k: v[:500] for k, v in data.items()})
        z, _ = model._cut("c", torch.zeros(500, model.embed_dim))
        assert torch.equal((noise["c"][:, 0] < z).long(), data["c"][:500])


class TestDiagnostics:
    def test_scores_noise_dependence_and_consistency(self):
        from medlatents.causal import consistency, noise_dependence, variable_scores

        torch.manual_seed(0)
        torch.set_num_threads(2)
        data = toy_data(8192)
        held = toy_data(300, seed=3)
        untrained = FlowSCM(toy_graph(), width=64, embed_dim=32, blocks=2, parent_dropout=0.0)
        before = {
            (r["child"], r["parent"]): r["p_value"]
            for r in noise_dependence(untrained, held, permutations=30)
        }
        assert (
            before[("b", "a")] < 0.05
        )  # the untrained flow leaves b's dependence on a in its noise
        model = FlowSCM(toy_graph(), width=64, embed_dim=32, blocks=2, parent_dropout=0.0)
        fit(model, data, steps=1200)
        after = {
            (r["child"], r["parent"]): r for r in noise_dependence(model, held, permutations=30)
        }
        assert (
            after[("b", "a")]["hsic"]
            < 0.2 * noise_dependence(untrained, held, permutations=1)[0]["hsic"]
        )
        scores = variable_scores(model, held)
        assert scores == variable_scores(model, held)  # deterministic
        assert scores["b"] < variable_scores(untrained, held)["b"]
        checks = consistency(model, held, {"c": 1 - held["c"]})
        assert set(checks) == {"b", "k"}
        assert checks["b"]["composition"] < 0.05 and checks["b"]["reversibility"] < 0.05


class TestSupport:
    """Source 0 records ``m``; source 1 never does, and ``y`` was trained there without it."""

    @staticmethod
    def data(n: int = 4096) -> dict[str, torch.Tensor]:
        g = torch.Generator().manual_seed(0)
        s = torch.randint(0, 2, (n,), generator=g)
        m = torch.randint(0, 2, (n,), generator=g)
        y = torch.where(s == 0, 3.0 * m, -2.0) + 0.1 * torch.randn(n, generator=g)
        v = torch.randn(n, 2, generator=g)
        v[s == 1] = float("nan")
        return {"s": s, "m": torch.where(s == 0, m, -1), "y": y, "v": v}

    @staticmethod
    def model() -> FlowSCM:
        torch.manual_seed(0)
        return FlowSCM(
            CausalGraph(
                [
                    Variable("s", "categorical", num_classes=2),
                    Variable("m", "categorical", parents=("s",), num_classes=2),
                    Variable("v", parents=("s",), size=2),
                    Variable("y", parents=("s", "m")),
                ]
            ),
            width=32,
            blocks=1,
            embed_dim=16,
            ode_steps=4,
        )

    def test_never_recorded_stays_missing(self):
        model, data = self.model(), self.data()
        assert not (model.sample(512)["m"] < 0).any()
        support = model.fit_support(data, "s")
        assert {k: v.tolist() for k, v in support.items()} == {
            "m": [True, False],
            "v": [True, False],
        }
        for out in (model.sample(512), model.impute({**data, "y": data["y"] * float("nan")})):
            assert torch.equal(out["m"] < 0, out["s"] == 1)
            assert torch.equal(torch.isnan(out["v"]).all(1), out["s"] == 1)
            assert not torch.isnan(out["y"]).any()

    def test_counterfactual_and_interventions(self):
        model, data = self.model(), self.data(256)
        model.fit_support(data, "s")
        same = model.counterfactual(data, {"s": data["s"]})
        assert torch.equal(same["m"], data["m"])
        moved = model.counterfactual(data, {"s": torch.zeros(256, dtype=torch.long)})
        assert not (moved["m"] < 0).any()
        forced = model.sample(64, {"m": torch.ones(64, dtype=torch.long)})
        assert (forced["m"] == 1).all()

    def test_exempt_and_bad_context(self):
        model, data = self.model(), self.data()
        assert set(model.fit_support(data, "s", exempt=("v",))) == {"m"}
        with pytest.raises(ValueError, match="without parents"):
            model.fit_support(data, "m")
        with pytest.raises(ValueError, match="unknown"):
            model.fit_support(data, "s", exempt=("nope",))


def _gated_graph() -> CausalGraph:
    """``detail`` is recorded exactly when ``disease`` is."""
    return CausalGraph(
        [
            Variable("disease", "categorical", (), num_classes=2, optional=True),
            Variable("detail", "categorical", ("disease",), num_classes=3, optional=True),
        ]
    )


def test_not_recorded_is_not_confused_with_dropped_parent():
    torch.manual_seed(0)
    n = 4000
    disease = torch.where(torch.rand(n) < 0.5, torch.randint(0, 2, (n,)), torch.full((n,), -1))
    detail = torch.where(disease >= 0, torch.randint(0, 3, (n,)), torch.full((n,), -1))
    scm = FlowSCM(_gated_graph(), embed_dim=16, width=32, blocks=1, parent_dropout=0.5, ode_steps=8)
    opt = torch.optim.Adam(scm.parameters(), 1e-2)
    for _ in range(400):
        idx = torch.randint(0, n, (512,))
        loss, _ = scm.loss({"disease": disease[idx], "detail": detail[idx]})
        opt.zero_grad()
        loss.backward()
        opt.step()
    s = scm.eval().sample(4000)
    without = s["disease"] < 0
    assert (s["detail"][without] >= 0).float().mean() < 0.05
    assert (s["detail"][~without] >= 0).float().mean() > 0.95


def test_loads_checkpoint_without_absent_embedding():
    scm = FlowSCM(_gated_graph(), embed_dim=8, width=16, blocks=1, ode_steps=2)
    old = {k: v for k, v in scm.state_dict().items() if not k.endswith("absent")}
    new = FlowSCM(_gated_graph(), embed_dim=8, width=16, blocks=1, ode_steps=2)
    new.load_state_dict(old)
    missing = torch.full((3,), -1)
    assert torch.equal(new.embed["disease"](missing)[0], old["embed.disease.table.weight"][0])


def test_mechanism_can_be_trained_alone_on_rows_weighted_by_its_parents():
    torch.manual_seed(0)
    n = 20000
    rare = (torch.rand(n) < 0.01).long()
    child = torch.where(rare == 1, torch.full((n,), 2), torch.randint(0, 2, (n,)))
    graph = CausalGraph(
        [
            Variable("rare", "categorical", (), num_classes=2),
            Variable("child", "categorical", ("rare",), num_classes=3),
        ]
    )
    scm = FlowSCM(graph, embed_dim=16, width=32, blocks=1, ode_steps=8)
    before = {k: v.clone() for k, v in scm.state_dict().items()}
    data = {"rare": rare, "child": child}
    weights = 1.0 / torch.bincount(rare)[rare]
    opt = torch.optim.Adam(scm.mechanism_parameters("child"), 1e-2)
    for _ in range(300):
        idx = torch.multinomial(weights, 256, replacement=True)
        loss, terms = scm.loss({k: v[idx] for k, v in data.items()}, names=["child"])
        assert set(terms) == {"child"}
        opt.zero_grad()
        loss.backward()
        opt.step()
    changed = {k for k, v in scm.state_dict().items() if not torch.equal(v, before[k])}
    assert changed and all(k.startswith("velocity.child") for k in changed)
    with torch.no_grad():
        out = scm.eval().generate(
            {"rare": torch.zeros(2000, 1), "child": torch.randn(2000, 3)},
            {"rare": torch.arange(2000) % 2},
        )
    on = out["rare"] == 1
    assert (out["child"][on] == 2).float().mean() > 0.95
    assert (out["child"][~on] == 2).float().mean() < 0.05


def test_refinement_fixes_parents_never_recorded_together():
    # Rows with a mask never record an age, and their type is 0 or 1. Rows without one do, and are type 2.
    torch.manual_seed(0)
    n = 20000
    mask = (torch.rand(n) < 0.03).long()
    age = torch.where(mask == 1, torch.full((n,), float("nan")), torch.randn(n))
    kind = torch.where(mask == 1, torch.randint(0, 2, (n,)), torch.full((n,), 2))
    graph = CausalGraph(
        [
            Variable("mask", "categorical", (), num_classes=2),
            Variable("age", "continuous", ()),
            Variable("kind", "categorical", ("mask", "age"), num_classes=3),
        ]
    )
    scm = FlowSCM(graph, embed_dim=16, width=32, blocks=1, ode_steps=8)
    data = {"mask": mask, "age": age, "kind": kind}
    train, held = {k: v[:16000] for k, v in data.items()}, {k: v[16000:] for k, v in data.items()}
    opt = torch.optim.Adam(scm.parameters(), 3e-3)
    for _ in range(500):
        idx = torch.randint(0, 16000, (256,))
        loss, _ = scm.loss({k: v[idx] for k, v in train.items()})
        opt.zero_grad()
        loss.backward()
        opt.step()

    def wrong() -> float:
        torch.manual_seed(3)
        out = scm.eval().sample(4000, {"mask": torch.ones(4000, dtype=torch.long)})
        return (out["kind"] == 2).float().mean().item()

    before, state = wrong(), {k: v.clone() for k, v in scm.state_dict().items()}
    done = refine_mechanisms(scm, train, held, steps=400, batch_size=256, lr=3e-3)
    assert [r.name for r in done] == ["kind"] and done[0].kept
    assert done[0].rare[1] < done[0].rare[0]
    after = wrong()
    assert before > 0.1 and after < 0.03, (before, after)
    changed = {k for k, v in scm.state_dict().items() if not torch.equal(v, state[k])}
    assert all(k.startswith("velocity.kind") for k in changed)


def test_fill_gaps_keeps_observed_values_and_settings():
    graph = CausalGraph(
        [
            Variable("a", "continuous", ()),
            Variable("b", "categorical", ("a",), num_classes=2, optional=True),
        ]
    )
    scm = FlowSCM(graph, embed_dim=8, width=16, blocks=1, ode_steps=5).train()
    a = torch.tensor([0.5, float("nan"), -1.0])
    b = torch.tensor([1, 0, -1])
    out = fill_gaps(scm, {"a": a, "b": b}, ode_steps=2, chunk=2)
    assert not out["a"].isnan().any() and torch.equal(out["a"][[0, 2]], a[[0, 2]])
    assert torch.equal(out["b"], b)  # an optional variable keeps its gaps
    assert scm.ode_steps == 5 and scm.training
