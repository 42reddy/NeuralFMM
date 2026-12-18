"""Generalized Born: the pair formula of Still et al. (1990) and two sets of Born radii.

    R_ij = -(1/eps_in - 1/eps_out) / f_ij
    f_ij = sqrt(r^2 + B_i B_j exp(-r^2 / 4 B_i B_j))
"""
import numpy as np

# screening factors of the OBC model (Onufriev, Bashford & Case 2004)
SCREEN = {"H": 0.85, "C": 0.72, "N": 0.79, "O": 0.85, "S": 0.96}
OFFSET = 0.09


def obc_radii(x, radii, elements, alpha=1.0, beta=0.8, gamma=4.85):
    """Born radii from the OBC II approximation, as used in molecular dynamics."""
    rho = radii - OFFSET
    s = rho * np.array([SCREEN[e] for e in elements])
    r = np.linalg.norm(x[:, None] - x[None], axis=2)
    np.fill_diagonal(r, np.inf)
    born = np.empty(len(x))
    for i in range(len(x)):
        # integral of 1/(4 pi d^4) over each other atom's sphere, outside atom i
        j = np.isfinite(r[i]) & (r[i] + s > rho[i])
        d, a = r[i, j], s[j]
        lower, upper = np.maximum(rho[i], np.abs(d - a)), d + a
        integral = 0.5 * (1 / lower - 1 / upper - np.log(upper / lower) / (2 * d)
                          + (d**2 - a**2) / (4 * d) * (1 / upper**2 - 1 / lower**2))
        # atom j so large that it covers whole shells around atom i
        covering = a - d > rho[i]
        integral[covering] += 1 / rho[i] - 1 / (a - d)[covering]
        psi = integral.sum() * rho[i]
        born[i] = 1 / (1 / rho[i] - np.tanh(alpha * psi - beta * psi**2 + gamma * psi**3) / radii[i])
    return born


def perfect_radii(R, eps_in=1.0, eps_out=80.0):
    """The radii that reproduce the PB self energies R_ii exactly."""
    return (1 / eps_in - 1 / eps_out) / -np.diag(R)


def matrix(x, born, eps_in=1.0, eps_out=80.0):
    r2 = ((x[:, None] - x[None]) ** 2).sum(axis=2)
    bb = np.outer(born, born)
    return -(1 / eps_in - 1 / eps_out) / np.sqrt(r2 + bb * np.exp(-r2 / (4 * bb)))
