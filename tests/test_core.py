import unittest
from fractions import Fraction as F

from optctrl_lab.core import (
    control_stationarity,
    det2,
    direct_ocp,
    energy_ratio,
    indirect_explicit,
    indirect_leapfrog,
    indirect_ocp,
    max_diff,
    ocp_cost,
    rk_symplectic_defect,
    scheme_matrix,
    solve_linear,
    theta_jacobian_det,
)

THETAS = [F(0), F(1, 4), F(1, 2), F(3, 4), F(1)]


class TestLinearSolver(unittest.TestCase):
    def test_exact_solution(self):
        x = solve_linear([[F(2), F(1)], [F(1), F(3)]], [F(1), F(2)])
        self.assertEqual(x, [F(1, 5), F(3, 5)])

    def test_singular_raises(self):
        with self.assertRaises(ValueError):
            solve_linear([[F(1), F(1)], [F(2), F(2)]], [F(1), F(2)])


class TestThetaEquivalence(unittest.TestCase):
    def test_direct_equals_indirect_exactly(self):
        for theta in THETAS:
            for h, N in ((F(1, 2), 4), (F(1, 4), 8)):
                d = direct_ocp(N, h, theta)
                i = indirect_ocp(N, h, theta)
                self.assertEqual(max_diff(d["q"], i["q"]), 0)
                self.assertEqual(max_diff(d["v"], i["v"]), 0)
                self.assertEqual(max_diff(d["u"], i["u"]), 0)

    def test_free_terminal_still_equivalent(self):
        for theta in THETAS:
            d = direct_ocp(8, F(1, 4), theta, terminal_weight=F(0))
            i = indirect_ocp(8, F(1, 4), theta, terminal_weight=F(0))
            self.assertEqual(max_diff(d["q"], i["q"]), 0)
            self.assertEqual(max_diff(d["u"], i["u"]), 0)

    def test_covector_mapping_theta_one(self):
        # theta=1: lv_k = -mult_v[k] exactly; lq is a shifted combination,
        # not simply -mult_q.
        d = direct_ocp(8, F(1, 4), F(1))
        i = indirect_ocp(8, F(1, 4), F(1))
        for k in range(8):
            self.assertEqual(i["lv"][k], -d["mult_v"][k])
        self.assertNotEqual(i["lq"][0], -d["mult_q"][0])

    def test_quadrature_mismatch_breaks_equivalence(self):
        for theta in (F(0), F(1, 2), F(1)):
            i = indirect_ocp(8, F(1, 4), theta)
            for gamma in (F(0), F(1, 2), F(1)):
                d = direct_ocp(8, F(1, 4), theta, gamma=gamma)
                if gamma == theta:
                    self.assertEqual(max_diff(d["q"], i["q"]), 0)
                else:
                    self.assertGreater(max_diff(d["q"], i["q"]), 0)

    def test_theta_mismatch_breaks_equivalence(self):
        sols = {th: direct_ocp(8, F(1, 4), th) for th in THETAS}
        for a in THETAS:
            for b in THETAS:
                if a != b:
                    self.assertGreater(
                        max_diff(sols[a]["q"], sols[b]["q"]), 0)

    def test_constraint_scaling_rescales_multipliers_only(self):
        d1 = direct_ocp(8, F(1, 4), F(1))
        d4 = direct_ocp(8, F(1, 4), F(1), constraint_scale=F(4))
        self.assertEqual(max_diff(d1["q"], d4["q"]), 0)
        self.assertEqual(max_diff(d1["u"], d4["u"]), 0)
        for k in range(8):
            self.assertEqual(d1["mult_v"][k], 4 * d4["mult_v"][k])
            self.assertEqual(d1["mult_q"][k], 4 * d4["mult_q"][k])


class TestNonEquivalentSchemes(unittest.TestCase):
    def test_explicit_indirect_differs_and_shrinks_with_h(self):
        diffs = []
        for h, N in ((F(1, 2), 4), (F(1, 4), 8), (F(1, 8), 16)):
            ie = indirect_explicit(N, h)
            ise = indirect_ocp(N, h, F(1))
            diffs.append(max_diff(ie["q"], ise["q"]))
        self.assertTrue(all(d > 0 for d in diffs))
        self.assertGreater(diffs[0], diffs[1])
        self.assertGreater(diffs[1], diffs[2])
        # roughly first order: halving h cuts the gap by more than 3/2
        self.assertGreater(diffs[0] / diffs[1], F(3, 2))
        self.assertGreater(diffs[1] / diffs[2], F(3, 2))

    def test_leapfrog_symplectic_but_not_any_theta(self):
        lf = indirect_leapfrog(8, F(1, 4))
        for theta in THETAS:
            d = direct_ocp(8, F(1, 4), theta)
            self.assertGreater(max_diff(lf["q"], d["q"]), 0)
        # closest theta is the midpoint, still clearly different
        gaps = {th: max_diff(lf["q"], direct_ocp(8, F(1, 4), th)["q"])
                for th in THETAS}
        self.assertEqual(min(gaps, key=gaps.get), F(1, 2))


class TestSymplecticCensus(unittest.TestCase):
    def test_determinants(self):
        h = F(1, 2)
        self.assertEqual(det2(scheme_matrix("explicit_euler", h)), F(5, 4))
        self.assertEqual(det2(scheme_matrix("implicit_euler", h)), F(4, 5))
        for name in ("symplectic_euler_a", "symplectic_euler_b",
                     "implicit_midpoint", "gauss2"):
            self.assertEqual(det2(scheme_matrix(name, h)), 1, name)
        self.assertLess(det2(scheme_matrix("rk4", h)), 1)
        self.assertLess(det2(scheme_matrix("radau2", h)), 1)

    def test_energy_drift(self):
        h = F(1, 4)
        self.assertEqual(energy_ratio("implicit_midpoint", h, 100), 1)
        self.assertEqual(energy_ratio("gauss2", h, 100), 1)
        self.assertGreater(energy_ratio("explicit_euler", h, 20), 2)
        self.assertLess(energy_ratio("implicit_euler", h, 20), F(1, 2))
        # symplectic Euler: bounded oscillation, no secular drift
        for steps in (10, 50, 100, 200):
            r = energy_ratio("symplectic_euler_b", h, steps)
            self.assertGreater(r, F(4, 5))
            self.assertLess(r, F(6, 5))

    def test_theta_det_one_without_damping(self):
        for theta in THETAS:
            self.assertEqual(theta_jacobian_det(F(1, 4), theta), 1)

    def test_damping_breaks_symplecticity(self):
        for theta in THETAS:
            d = theta_jacobian_det(F(1, 4), theta, damping=F(1, 2))
            self.assertLess(d, 1)
            self.assertGreater(d, 0)


class TestRKCondition(unittest.TestCase):
    def test_symplectic_defects(self):
        cases = {
            "explicit_euler": ([[F(0)]], [F(1)], F(1)),
            "implicit_euler": ([[F(1)]], [F(1)], F(1)),
            "midpoint": ([[F(1, 2)]], [F(1)], F(0)),
            "trapezoidal": ([[F(0), F(0)], [F(1, 2), F(1, 2)]],
                            [F(1, 2), F(1, 2)], F(1, 4)),
            "rk4": ([[F(0), 0, 0, 0], [F(1, 2), 0, 0, 0],
                     [F(0), F(1, 2), 0, 0], [F(0), 0, F(1), 0]],
                    [F(1, 6), F(1, 3), F(1, 3), F(1, 6)], F(1, 9)),
            "radau2": ([[F(5, 12), F(-1, 12)], [F(3, 4), F(1, 4)]],
                       [F(3, 4), F(1, 4)], F(1, 16)),
        }
        for name, (A, b, expected) in cases.items():
            self.assertEqual(rk_symplectic_defect(A, b), expected, name)


class TestReconstructibility(unittest.TestCase):
    def test_quadratic_cost_unique(self):
        self.assertEqual(control_stationarity(F(1), F(3, 10)),
                         ("unique", F(3, 10)))
        self.assertEqual(control_stationarity(F(1, 100), F(3, 10)),
                         ("unique", F(30)))

    def test_linear_cost_singular(self):
        self.assertEqual(control_stationarity(F(0), F(3, 10)),
                         ("none", None))
        self.assertEqual(control_stationarity(F(0), F(0)), ("any", None))


class TestCostBehaviour(unittest.TestCase):
    def test_midpoint_cost_converges_from_above(self):
        costs = []
        for h, N in ((F(1, 2), 4), (F(1, 4), 8), (F(1, 8), 16)):
            costs.append(ocp_cost(direct_ocp(N, h, F(1, 2)), h, F(1, 2)))
        self.assertGreater(costs[0], costs[1])
        self.assertGreater(costs[1], costs[2])

    def test_theta_below_half_undershoots_cost(self):
        # theta<1/2 quadrature underestimates the true optimum at
        # moderate h: discrete cost below the fine midpoint value.
        fine = ocp_cost(direct_ocp(16, F(1, 8), F(1, 2)), F(1, 8), F(1, 2))
        coarse = ocp_cost(direct_ocp(8, F(1, 4), F(0)), F(1, 4), F(0))
        self.assertLess(coarse, fine)


if __name__ == "__main__":
    unittest.main()
