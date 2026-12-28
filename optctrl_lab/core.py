"""Exact rational toy model of direct vs indirect optimal control.

Inspired only by the abstract of arXiv:2612.39265 (Konopik et al.,
23 Dec 2026): for unconstrained optimal control problems with second
order dynamics, the class of direct approaches is a proper subset of
the class of symplectic indirect approaches, with an explicit covector
mapping between KKT multipliers and costates, and s-stage Runge-Kutta
families as example constructions.

This lab does not reproduce the paper.  It formalises the surrounding
mechanisms with exact ``fractions.Fraction`` arithmetic on a linear
quadratic toy problem

    q'' = -q + u,   minimise  int (q^2 + u^2)/2 dt + (q(T)^2+v(T)^2)/2

so that every equivalence (or failure of equivalence) is checked to
the last rational digit:

* a one-parameter theta family of partitioned schemes where the direct
  transcription (discretise, then optimise: KKT system) and the
  indirect scheme (optimise, then discretise the Pontryagin system)
  agree *exactly* when the cost quadrature point matches theta;
* explicit Euler on both sides, which disagrees by O(h);
* symplecticity census (Jacobian determinants, energy drift) and the
  Runge-Kutta symplectic condition b_i a_ij + b_j a_ji = b_i b_j;
* covector mapping under constraint rescaling;
* reconstructibility: quadratic control cost vs singular linear cost;
* velocity-dependent (damped, general SODE) dynamics breaking
  symplecticity, unlike force-controlled Euler-Lagrange form.
"""

from fractions import Fraction as F

__all__ = [
    "solve_linear",
    "direct_ocp",
    "indirect_ocp",
    "indirect_explicit",
    "indirect_leapfrog",
    "ocp_cost",
    "max_diff",
    "scheme_matrix",
    "det2",
    "energy_ratio",
    "rk_symplectic_defect",
    "theta_jacobian_det",
    "control_stationarity",
]


def solve_linear(A, b):
    """Exact Gaussian elimination for a square Fraction system."""
    n = len(b)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for c in range(n):
        pivot = next((r for r in range(c, n) if M[r][c] != 0), None)
        if pivot is None:
            raise ValueError("singular system")
        M[c], M[pivot] = M[pivot], M[c]
        p = M[c][c]
        M[c] = [x / p for x in M[c]]
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c]
                M[r] = [x - f * y for x, y in zip(M[r], M[c])]
    return [M[i][n] for i in range(n)]


def _blank(n):
    return [[F(0)] * n for _ in range(n)], [F(0)] * n


def direct_ocp(N, h, theta, gamma=None, q0=F(1), v0=F(0),
               terminal_weight=F(1), constraint_scale=F(1)):
    """Direct transcription, solved exactly via its KKT system.

    Dynamics (theta partitioned scheme):
        q_{k+1} - q_k = h[(1-theta) v_k + theta v_{k+1}]
        v_{k+1} - v_k = h[-(theta q_k + (1-theta) q_{k+1}) + u_k]
    Cost: sum_k h/2 (qbar_k^2 + u_k^2) + w/2 (q_N^2 + v_N^2),
    qbar_k = gamma q_k + (1-gamma) q_{k+1} (default gamma = theta,
    the matching quadrature).  ``constraint_scale`` multiplies both
    dynamics constraints, which rescales the KKT multipliers but not
    the solution (covector mapping is transcription-dependent).
    """
    if gamma is None:
        gamma = theta
    alpha = 1 - theta          # weight of v_k in the q update
    beta = theta               # weight of q_k in the v update
    s = constraint_scale
    nq = nv = N + 1
    n = nq + nv + 3 * N
    A, rhs = _blank(n)
    row = 0
    Q = lambda k: k
    V = lambda k: nq + k
    U = lambda k: nq + nv + k
    MA = lambda k: nq + nv + N + k
    MB = lambda k: nq + nv + 2 * N + k

    def add(terms, val=F(0)):
        nonlocal row
        for idx, c in terms:
            A[row][idx] += c
        rhs[row] = val
        row += 1

    add([(Q(0), F(1))], q0)
    add([(V(0), F(1))], v0)
    for k in range(N):
        add([(Q(k + 1), s), (Q(k), -s),
             (V(k), -s * h * alpha), (V(k + 1), -s * h * (1 - alpha))])
    for k in range(N):
        add([(V(k + 1), s), (V(k), -s),
             (Q(k), s * h * beta), (Q(k + 1), s * h * (1 - beta)),
             (U(k), -s * h)])
    for k in range(N):  # stationarity in u_k
        add([(U(k), h), (MB(k), -s * h)])
    for k in range(1, N + 1):  # stationarity in q_k
        terms = [(Q(k - 1), h * gamma * (1 - gamma)),
                 (Q(k), h * (1 - gamma) ** 2)]
        if k < N:
            terms += [(Q(k), h * gamma ** 2),
                      (Q(k + 1), h * gamma * (1 - gamma))]
        else:
            terms.append((Q(N), terminal_weight))
        terms += [(MA(k - 1), s), (MB(k - 1), s * h * (1 - beta))]
        if k < N:
            terms += [(MA(k), -s), (MB(k), s * h * beta)]
        add(terms)
    for k in range(1, N + 1):  # stationarity in v_k
        terms = [(MA(k - 1), -s * h * (1 - alpha)), (MB(k - 1), s)]
        if k == N:
            terms.append((V(N), terminal_weight))
        if k < N:
            terms += [(MA(k), -s * h * alpha), (MB(k), -s)]
        add(terms)
    assert row == n
    x = solve_linear(A, rhs)
    return {
        "q": x[0:nq],
        "v": x[nq:nq + nv],
        "u": x[nq + nv:nq + nv + N],
        "mult_q": x[nq + nv + N:nq + nv + 2 * N],
        "mult_v": x[nq + nv + 2 * N:n],
    }


def indirect_ocp(N, h, theta, q0=F(1), v0=F(0), terminal_weight=F(1)):
    """Indirect scheme: theta partitioned discretisation of the
    Pontryagin Hamiltonian system

        q' = v,  v' = -q - lv,  lq' = -q + lv,  lv' = -lq,  u = -lv

    with the same theta weights as :func:`direct_ocp` and transversality
    lq_N = w q_N, lv_N = w v_N.  The control on step k is the theta
    average u_k = -(theta lv_k + (1-theta) lv_{k+1}).
    """
    n = 4 * N + 2
    A, rhs = _blank(n)
    row = 0
    Q = lambda k: k - 1
    V = lambda k: N + k - 1
    LQ = lambda k: 2 * N + k
    LV = lambda k: 3 * N + 1 + k
    th = theta

    def add(terms, val=F(0)):
        nonlocal row
        for idx, c in terms:
            A[row][idx] += c
        rhs[row] = val
        row += 1

    for k in range(N):
        t = [(Q(k + 1), F(1)), (V(k + 1), -h * th)]
        if k > 0:
            t += [(Q(k), F(-1)), (V(k), -h * (1 - th))]
            add(t)
        else:
            add(t, q0 + h * (1 - th) * v0)
        t = [(V(k + 1), F(1)), (Q(k + 1), h * (1 - th)),
             (LV(k), h * th), (LV(k + 1), h * (1 - th))]
        if k > 0:
            t += [(V(k), F(-1)), (Q(k), h * th)]
            add(t)
        else:
            add(t, v0 - h * th * q0)
        t = [(LQ(k + 1), F(1)), (LQ(k), F(-1)), (Q(k + 1), h * (1 - th)),
             (LV(k), -h * th), (LV(k + 1), -h * (1 - th))]
        if k > 0:
            t.append((Q(k), h * th))
            add(t)
        else:
            add(t, -h * th * q0)
        add([(LV(k + 1), F(1)), (LV(k), F(-1)),
             (LQ(k), h * (1 - th)), (LQ(k + 1), h * th)])
    add([(LQ(N), F(1)), (Q(N), -terminal_weight)])
    add([(LV(N), F(1)), (V(N), -terminal_weight)])
    assert row == n
    x = solve_linear(A, rhs)
    lv = x[3 * N + 1:4 * N + 2]
    return {
        "q": [q0] + x[0:N],
        "v": [v0] + x[N:2 * N],
        "lq": x[2 * N:3 * N + 1],
        "lv": lv,
        "u": [-(th * lv[k] + (1 - th) * lv[k + 1]) for k in range(N)],
    }


def indirect_explicit(N, h, q0=F(1), v0=F(0), terminal_weight=F(1)):
    """Explicit Euler applied to the Hamiltonian system (not symplectic)."""
    n = 4 * N + 2
    A, rhs = _blank(n)
    row = 0
    Q = lambda k: k - 1
    V = lambda k: N + k - 1
    LQ = lambda k: 2 * N + k
    LV = lambda k: 3 * N + 1 + k

    def add(terms, val=F(0)):
        nonlocal row
        for idx, c in terms:
            A[row][idx] += c
        rhs[row] = val
        row += 1

    for k in range(N):
        t = [(Q(k + 1), F(1))]
        if k > 0:
            t += [(Q(k), F(-1)), (V(k), -h)]
            add(t)
        else:
            add(t, q0 + h * v0)
        t = [(V(k + 1), F(1)), (LV(k), h)]
        if k > 0:
            t += [(V(k), F(-1)), (Q(k), h)]
            add(t)
        else:
            add(t, v0 - h * q0)
        t = [(LQ(k + 1), F(1)), (LQ(k), F(-1)), (LV(k), -h)]
        if k > 0:
            t.append((Q(k), h))
            add(t)
        else:
            add(t, -h * q0)
        add([(LV(k + 1), F(1)), (LV(k), F(-1)), (LQ(k), h)])
    add([(LQ(N), F(1)), (Q(N), -terminal_weight)])
    add([(LV(N), F(1)), (V(N), -terminal_weight)])
    assert row == n
    x = solve_linear(A, rhs)
    lv = x[3 * N + 1:4 * N + 2]
    return {
        "q": [q0] + x[0:N],
        "v": [v0] + x[N:2 * N],
        "lq": x[2 * N:3 * N + 1],
        "lv": lv,
        "u": [-lv[k] for k in range(N)],
    }


def indirect_leapfrog(N, h, q0=F(1), v0=F(0), terminal_weight=F(1)):
    """Symplectic indirect scheme outside the theta family: Strang
    composition (half-step theta=1, half-step theta=0) applied to the
    Hamiltonian system, i.e. 2N half steps of size h/2 alternating
    theta = 1, 0, 1, 0, ...  Symplectic, second order, but it is not
    any single theta scheme, so no direct transcription in the theta
    family reproduces it (proper-subset witness)."""
    # Build the composed system directly: 2N substeps, state/costate
    # nodes at every half step; control per macro step from the
    # half-step theta averages.
    M = 2 * N
    hh = h / 2
    thetas = [F(1) if j % 2 == 0 else F(0) for j in range(M)]
    n = 4 * M + 2
    A, rhs = _blank(n)
    row = 0
    Q = lambda k: k - 1
    V = lambda k: M + k - 1
    LQ = lambda k: 2 * M + k
    LV = lambda k: 3 * M + 1 + k

    def add(terms, val=F(0)):
        nonlocal row
        for idx, c in terms:
            A[row][idx] += c
        rhs[row] = val
        row += 1

    for k in range(M):
        th = thetas[k]
        t = [(Q(k + 1), F(1)), (V(k + 1), -hh * th)]
        if k > 0:
            t += [(Q(k), F(-1)), (V(k), -hh * (1 - th))]
            add(t)
        else:
            add(t, q0 + hh * (1 - th) * v0)
        t = [(V(k + 1), F(1)), (Q(k + 1), hh * (1 - th)),
             (LV(k), hh * th), (LV(k + 1), hh * (1 - th))]
        if k > 0:
            t += [(V(k), F(-1)), (Q(k), hh * th)]
            add(t)
        else:
            add(t, v0 - hh * th * q0)
        t = [(LQ(k + 1), F(1)), (LQ(k), F(-1)), (Q(k + 1), hh * (1 - th)),
             (LV(k), -hh * th), (LV(k + 1), -hh * (1 - th))]
        if k > 0:
            t.append((Q(k), hh * th))
            add(t)
        else:
            add(t, -hh * th * q0)
        add([(LV(k + 1), F(1)), (LV(k), F(-1)),
             (LQ(k), hh * (1 - th)), (LQ(k + 1), hh * th)])
    add([(LQ(M), F(1)), (Q(M), -terminal_weight)])
    add([(LV(M), F(1)), (V(M), -terminal_weight)])
    assert row == n
    x = solve_linear(A, rhs)
    lv = x[3 * M + 1:4 * M + 2]
    q_all = [q0] + x[0:M]
    v_all = [v0] + x[M:2 * M]
    u_half = [-(thetas[k] * lv[k] + (1 - thetas[k]) * lv[k + 1])
              for k in range(M)]
    return {
        "q": q_all[::2],
        "v": v_all[::2],
        "lq": x[2 * M:3 * M + 1][::2],
        "lv": lv[::2],
        "u": [(u_half[2 * k] + u_half[2 * k + 1]) / 2 for k in range(N)],
    }


def ocp_cost(sol, h, gamma, terminal_weight=F(1)):
    """Discrete cost of a solution under quadrature weight gamma."""
    q, v, u = sol["q"], sol["v"], sol["u"]
    N = len(u)
    total = sum(h / 2 * ((gamma * q[k] + (1 - gamma) * q[k + 1]) ** 2
                         + u[k] ** 2) for k in range(N))
    return total + terminal_weight / 2 * (q[N] ** 2 + v[N] ** 2)


def max_diff(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def scheme_matrix(name, h):
    """One-step matrix on (q, v) for the uncontrolled oscillator
    q'' = -q under a named scheme.  Exact Fraction entries."""
    if name == "explicit_euler":
        return [[F(1), h], [-h, F(1)]]
    if name == "implicit_euler":
        d = 1 + h * h
        return [[1 / d, h / d], [-h / d, 1 / d]]
    if name == "symplectic_euler_b":   # v first, then q with new v
        return [[1 - h * h, h], [-h, F(1)]]
    if name == "symplectic_euler_a":   # q first, then v with new q
        return [[F(1), h], [-h, 1 - h * h]]
    if name == "implicit_midpoint":
        d = 1 + h * h / 4
        return [[(1 - h * h / 4) / d, h / d], [-h / d, (1 - h * h / 4) / d]]
    if name == "rk4":
        # R(hA) for A = [[0,1],[-1,0]], A^2 = -I
        c = 1 - h * h / 2 + h ** 4 / 24
        s = h - h ** 3 / 6
        return [[c, s], [-s, c]]
    if name == "gauss2":
        # 2-stage Gauss collocation stability R(z) = (1+z/2+z^2/12)/(1-z/2+z^2/12)
        # applied to the oscillator: R(ih) has modulus exactly 1.
        a = 1 - h * h / 12
        d = a * a + h * h / 4
        c = (a * a - h * h / 4) / d
        s = h * a / d
        return [[c, s], [-s, c]]
    if name == "radau2":
        # Radau IIA 2-stage: R(z) = (1+z/3)/(1-2z/3+z^2/6)
        d = (1 - h * h / 6) ** 2 + (2 * h / 3) ** 2
        c = ((1 - h * h / 6) * 1 - (2 * h / 3) * (h / 3)) / d
        s = ((1 - h * h / 6) * (h / 3) + (2 * h / 3) * 1) / d
        return [[c, s], [-s, c]]
    raise ValueError(name)


def det2(M):
    return M[0][0] * M[1][1] - M[0][1] * M[1][0]


def energy_ratio(name, h, steps, q0=F(1), v0=F(0)):
    """E_steps / E_0 for the uncontrolled oscillator, exact."""
    M = scheme_matrix(name, h)
    q, v = q0, v0
    for _ in range(steps):
        q, v = M[0][0] * q + M[0][1] * v, M[1][0] * q + M[1][1] * v
    e0 = (q0 * q0 + v0 * v0) / 2
    return (q * q + v * v) / 2 / e0


def rk_symplectic_defect(A, b):
    """Max |b_i a_ij + b_j a_ji - b_i b_j| over i, j (0 iff the RK
    method is symplectic for general Hamiltonians)."""
    s = len(b)
    return max(abs(b[i] * A[i][j] + b[j] * A[j][i] - b[i] * b[j])
               for i in range(s) for j in range(s))


def theta_jacobian_det(h, theta, damping=F(0)):
    """Determinant of one theta step for q'' = -q - damping*v
    (force-controlled Euler-Lagrange when damping = 0; a general
    velocity-dependent SODE otherwise)."""
    # q1 = q0 + h[(1-th)v0 + th v1]
    # v1 = v0 + h[-(th q0 + (1-th)q1) - damping*(th v0 + (1-th)v1)]
    # Solve the 2x2 linear system symbolically via exact elimination
    # on basis vectors.
    cols = []
    for q0, v0 in ((F(1), F(0)), (F(0), F(1))):
        # unknowns q1, v1:
        # q1 - h th v1 = q0 + h(1-th)v0
        # h(1-th) q1 + (1 + h damping (1-th)) v1
        #     = v0 - h th q0 - h damping th v0
        M = [[F(1), -h * theta],
             [h * (1 - theta), 1 + h * damping * (1 - theta)]]
        rhs = [q0 + h * (1 - theta) * v0,
               v0 - h * theta * q0 - h * damping * theta * v0]
        cols.append(solve_linear(M, rhs))
    return cols[0][0] * cols[1][1] - cols[1][0] * cols[0][1]


def control_stationarity(r, lv):
    """Stationarity of the discrete control Lagrangian in u:
    cost (r/2) u^2 - lv u  =>  u = lv / r if r > 0 (reconstructible),
    no finite stationary point if r = 0 and lv != 0 (singular /
    bang-bang regime), every u stationary if r = 0 and lv = 0."""
    if r > 0:
        return ("unique", lv / r)
    if lv != 0:
        return ("none", None)
    return ("any", None)
