from scipy.integrate import solve_ivp

def lorenz(t, s, sigma=10.0, rho=28.0, beta=8/3):
    x, y, z = s
    return [sigma*(y - x), x*(rho - z) - y, x*y - beta*z]

def rossler(t, s, a=0.2, b=0.2, c=5.7):
    x, y, z = s
    return [-y - z, x + a*y, b + z*(x - c)]

def van_der_pol(t, s, mu=2.0):
    x, y = s
    return [y, mu*(1 - x**2)*y - x]

def simulate(f, x0, t):
    sol = solve_ivp(f, (t[0], t[-1]), x0, t_eval=t, rtol=1e-10, atol=1e-10)
    return sol.y.T

if __name__ == "__main__":
    import numpy as np
    t = np.arange(0, 20, 0.002)
    for f, x0 in [(lorenz, [-8, 8, 27]), (rossler, [1, 1, 1]), (van_der_pol, [2, 0])]:
        print(f.__name__, simulate(f, x0, t).shape)