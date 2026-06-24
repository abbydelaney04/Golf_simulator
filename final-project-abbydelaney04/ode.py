import numpy as np
import scipy.integrate as spi

def euler_step(f, x, t, h):
    """
    Take a single time step using Euler's method

    Parameters
    ----------
    f : function
        The function to integrate
    x : float
        The current value of the dependent variable
    t : float
        The current value of the independent variable
    h : float
        The step to take
    
    Returns
    -------
    float
        The value of the dependent variable at time t+h
    """
    
    return h*f(x, t)
    raise NotImplementedError

def rk2_step(f, x, t, h):
    """
    Take a single time step using the second-order Runge-Kutta method
    
    Parameters
    ----------
    f : function
        The function to integrate
    x : float
        The current value of the dependent variable
    t : float
        The current value of the independent variable
    h : float
        The step to take

    Returns
    -------
    float
        The value of the dependent variable at time t+h
    """
    k1 = h * f(x, t)
    k2 = h * f(x + 0.5 * k1, t + 0.5 * h)
    return k2

    raise NotImplementedError

def pendulum(h,tmax,l,g,theta0,omega0):
    """
    Returns the angular position and speed of a pendulum using RK2 method over time

    Parameters
    ----------
    h : float
        The time step
    tmax : float
        The maximum time to integrate to
    l : float
        The length of the pendulum
    g : float
        The acceleration due to gravity
    theta0 : float
        The initial angular position
    omega0 : float
        The initial angular speed

    Returns
    ------- 
    tuple
        A tuple containing the time values, angular positions, and angular speeds
    """
    def deriv(theta, omega):
        return omega, - (g / l) * np.sin(theta)
    
    ts = np.arange(0, tmax + h, h)
    thetas = np.zeros(len(ts))
    omegas = np.zeros(len(ts))
    
    thetas[0] = theta0
    omegas[0] = omega0
    
    for i in range(len(ts) - 1):
        k1_theta, k1_omega = deriv(thetas[i], omegas[i])
        k2_theta, k2_omega = deriv(
            thetas[i] + h * k1_theta / 2, 
            omegas[i] + h * k1_omega / 2
        )
        
        thetas[i + 1] = thetas[i] + h * k2_theta
        omegas[i + 1] = omegas[i] + h * k2_omega
    
    return ts, thetas, omegas

    raise NotImplementedError()


def period(times, thetas):
    """
    Returns the period of the pendulum, defined as the time between two successive maxima
    
    Parameters
    ----------
    times : list
        A list of times
    thetas : list
        A list of angular positions
    
    Returns
    -------
    float
        The period of the pendulum
    """
    maxima = []
    for i in range(1, len(thetas) - 1):
        if thetas[i] > thetas[i - 1] and thetas[i] > thetas[i + 1]:
            maxima.append(times[i])
    
    if len(maxima) < 2:
        return np.nan  # Not enough maxima to determine a period
    
    return maxima[1] - maxima[0]

def period_int(theta0, l, g):
    """
    Returns the period of the pendulum using an integral method

    Parameters
    ----------
    theta0 : float
        The initial angular position
    l : float
        The length of the pendulum
    g : float   
        The acceleration due to gravity

    Returns
    -------
    float
        The period of the pendulum
    """
    def integrand(u, theta0):
        m = np.sin(theta0 / 2) ** 2
        return 1 / np.sqrt(1 - m * np.sin(u) ** 2)
    
    integral, _ = spi.quad(integrand, 0, np.pi / 2, args=(theta0,))
    return 4 * np.sqrt(l / g) * integral

    raise NotImplementedError()

def energy_pendulum(theta, omega, l, g):
    """
    Returns the energy/mass of the pendulum given its position and speed
    """

    kinetic_energy = 0.5 * l**2 * np.array(omega)**2
    potential_energy = g * l * (1 - np.cos(theta))
    return kinetic_energy + potential_energy
    raise NotImplementedError()

def rk4_step(f, x, t, h, args = None):
    """
    Take a single time step using the fourth-order Runge-Kutta method
    
    Parameters
    ----------
    f : function
        The function to integrate
    x : float
        The current value of the dependent variable
    t : float
        The current value of the independent variable
    h : float
        The step to take

    Returns
    -------
    float
        The value of the dependent variable at time t+h
    """

    if args == None:
        f2 = lambda x, t: f(x, t)
    else:
        f2 = lambda x, t: f(x, t, args)

    k1 = h * f2(x, t)
    k2 = h * f2(x + 0.5 * k1, t + 0.5 * h)
    k3 = h * f2(x + 0.5 * k2, t + 0.5 * h)
    k4 = h * f2(x + k3, t + h)
    
    return (k1 + 2 * k2 + 2 * k3 + k4) / 6

    raise NotImplementedError()

def rk4_solve(f, x0, tmax, h, args = None):
    """
    Solve an ODE using the fourth-order Runge-Kutta method
    
    Parameters
    ----------
    f : function
        The function to integrate
    x0 : float
        The initial value of the dependent variable
    tmax : float
        The maximum time to integrate to
    h : float
        The step to take

    Returns
    -------
    tuple
        A tuple containing the time values and the values of the dependent variable
    """
    if not isinstance(x0, np.ndarray):
        return rk4_solve_1D(f, x0, tmax, h, args)

    ts = np.arange(0, tmax + h, h)
    xs = np.zeros((len(x0), len(ts)))
    
    xs[:, 0] = x0
    
    for i in range(len(ts) - 1):
        xs[:, i + 1] = xs[:, i] + rk4_step(f, xs[:, i], ts[i], h, args)
    
    return ts, xs
    raise NotImplementedError()

def rk4_solve_1D(f, x0, tmax, h, args = None):
    """
    Solve an ODE using the fourth-order Runge-Kutta method
    
    Parameters
    ----------
    f : function
        The function to integrate
    x0 : float
        The initial value of the dependent variable
    tmax : float
        The maximum time to integrate to
    h : float
        The step to take

    Returns
    -------
    tuple
        A tuple containing the time values and the values of the dependent variable
    """
    ts = np.arange(0, tmax + h, h)
    xs = np.zeros(len(ts))
    xs[0] = x0
    
    for i in range(len(ts) - 1):
        xs[i + 1] = xs[i] + rk4_step(f, xs[i], ts[i], h, args)
    
    return ts, xs
    raise NotImplementedError()

g = 9.81
mu = 0.05
slope_angle_deg = 2.0
dt = 0.01

def deriv(pos, vel):
    vhat = vel / np.linalg.norm(vel) if np.linalg.norm(vel) != 0 else np.array([0.0, 0.0])
    a_friction = -mu * g * vhat
    a_slope = np.array([0.0, -g * np.sin(slope_angle)])
    return vel, a_friction + a_slope

def rk4_step_wrapped(state, t, args):
    pos, vel = state[:2], state[2:]
    v, a = deriv(pos, vel)
    return np.concatenate((v, a))