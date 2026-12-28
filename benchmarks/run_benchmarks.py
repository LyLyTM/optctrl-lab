"""Benchmark tables for optctrl-lab (exact Fraction arithmetic).

Run from the repo root:  PYTHONPATH=. python3 benchmarks/run_benchmarks.py
"""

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
    theta_jacobian_det,
)

THETAS = [F(0), F(1, 4), F(1, 2), F(3, 4), F(1)]


def dec(x, digits=4):
    return f"{float(x):.{digits}f}"


def table(title):
    print(f"\n== {title} ==")


def main():
    table("1. Theta family: direct (KKT) vs indirect (Pontryagin), T=2")
    for theta in THETAS:
        for h, N in ((F(1, 2), 4), (F(1, 4), 8)):
            d = direct_ocp(N, h, theta)
            i = indirect_ocp(N, h, theta)
            print(f"  theta={str(theta):>4} h={str(h):>4}  "
                  f"max|dq|={max_diff(d['q'], i['q'])}  "
                  f"max|dv|={max_diff(d['v'], i['v'])}  "
                  f"max|du|={max_diff(d['u'], i['u'])}  "
                  f"q(T)={dec(d['q'][N])}  J={dec(ocp_cost(d, h, theta))}")

    table("2. Quadrature mismatch gamma != theta breaks equivalence (h=1/4)")
    for theta in (F(0), F(1, 2), F(1)):
        i = indirect_ocp(8, F(1, 4), theta)
        cells = []
        for gamma in (F(0), F(1, 2), F(1)):
            d = direct_ocp(8, F(1, 4), theta, gamma=gamma)
            cells.append(f"gamma={str(gamma):>4}: {dec(max_diff(d['q'], i['q']), 6)}")
        print(f"  theta={str(theta):>4}  " + "  ".join(cells))

    table("3. Theta mismatch census: max|dq| direct(theta_a) vs direct(theta_b), h=1/4")
    sols = {th: direct_ocp(8, F(1, 4), th) for th in THETAS}
    print("        " + "  ".join(f"{str(th):>7}" for th in THETAS))
    for a in THETAS:
        print(f"  {str(a):>5} " + "  ".join(
            f"{dec(max_diff(sols[a]['q'], sols[b]['q'])):>7}" for b in THETAS))

    table("4. Explicit Euler indirect vs symplectic indirect (theta=1): O(h) gap")
    for h, N in ((F(1, 2), 4), (F(1, 4), 8), (F(1, 8), 16)):
        ie = indirect_explicit(N, h)
        ise = indirect_ocp(N, h, F(1))
        print(f"  h={str(h):>4}  max|dq|={dec(max_diff(ie['q'], ise['q']), 6)}"
              f"  max|du|={dec(max_diff(ie['u'], ise['u']), 6)}")

    table("5. Proper subset witness: leapfrog (Strang) indirect vs theta family, h=1/4")
    lf = indirect_leapfrog(8, F(1, 4))
    for theta in THETAS:
        d = direct_ocp(8, F(1, 4), theta)
        print(f"  theta={str(theta):>4}  max|dq|={dec(max_diff(lf['q'], d['q']), 6)}"
              f"  max|du|={dec(max_diff(lf['u'], d['u']), 6)}")
    print(f"  leapfrog q(T)={dec(lf['q'][8])}  midpoint q(T)="
          f"{dec(direct_ocp(8, F(1, 4), F(1, 2))['q'][8])}")

    table("6. Symplecticity census: det(Jacobian) and energy after 100 steps, h=1/4")
    for name in ("explicit_euler", "implicit_euler", "symplectic_euler_a",
                 "symplectic_euler_b", "implicit_midpoint", "rk4",
                 "gauss2", "radau2"):
        print(f"  {name:<20} det={str(det2(scheme_matrix(name, F(1, 4)))):>18}"
              f"  E100/E0={dec(energy_ratio(name, F(1, 4), 100), 6)}")

    table("7. RK symplectic condition defect max|b_i a_ij + b_j a_ji - b_i b_j|")
    methods = {
        "explicit_euler": ([[F(0)]], [F(1)]),
        "implicit_euler": ([[F(1)]], [F(1)]),
        "midpoint": ([[F(1, 2)]], [F(1)]),
        "trapezoidal": ([[F(0), F(0)], [F(1, 2), F(1, 2)]], [F(1, 2), F(1, 2)]),
        "rk4": ([[F(0), 0, 0, 0], [F(1, 2), 0, 0, 0],
                 [F(0), F(1, 2), 0, 0], [F(0), 0, F(1), 0]],
                [F(1, 6), F(1, 3), F(1, 3), F(1, 6)]),
        "radau2": ([[F(5, 12), F(-1, 12)], [F(3, 4), F(1, 4)]],
                   [F(3, 4), F(1, 4)]),
    }
    for name, (A, b) in methods.items():
        print(f"  {name:<16} defect={rk_symplectic_defect(A, b)}")

    table("8. Covector mapping: constraint rescaling (theta=1, h=1/4)")
    d1 = direct_ocp(8, F(1, 4), F(1))
    for s in (F(1), F(4), F(1, 4)):
        ds = direct_ocp(8, F(1, 4), F(1), constraint_scale=s)
        print(f"  scale={str(s):>4}  max|dq| vs scale=1: "
              f"{max_diff(d1['q'], ds['q'])}  mult_v[0]={dec(ds['mult_v'][0], 6)}"
              f"  mult_q[0]={dec(ds['mult_q'][0], 6)}")
    i = indirect_ocp(8, F(1, 4), F(1))
    print(f"  indirect lv[0]={dec(i['lv'][0], 6)} (= -mult_v[0] at scale=1),"
          f"  lq[0]={dec(i['lq'][0], 6)} vs -mult_q[0]={dec(-d1['mult_q'][0], 6)}")

    table("9. Reconstructibility: stationarity (r/2)u^2 - lv*u, lv=3/10")
    for r in (F(1), F(1, 10), F(1, 100), F(0)):
        kind, u = control_stationarity(r, F(3, 10))
        print(f"  r={str(r):>5}  {kind:<7} u={u}")

    table("10. Damping (general SODE) breaks symplecticity: det theta step, h=1/4")
    for damping in (F(0), F(1, 4), F(1, 2), F(1)):
        cells = "  ".join(
            f"th={str(th):>4}:{dec(theta_jacobian_det(F(1, 4), th, damping), 6)}"
            for th in (F(0), F(1, 2), F(1)))
        print(f"  damping={str(damping):>4}  {cells}")

    table("11. Cost convergence in h (T=2): theta<1/2 undershoots, midpoint order 2")
    for theta in THETAS:
        cells = []
        for h, N in ((F(1, 2), 4), (F(1, 4), 8), (F(1, 8), 16)):
            cells.append(dec(ocp_cost(direct_ocp(N, h, theta), h, theta), 6))
        print(f"  theta={str(theta):>4}  J(h=1/2,1/4,1/8) = {'  '.join(cells)}")


if __name__ == "__main__":
    main()
