import numpy as np
import math

# Non-preconditioned matrix
def CG_function(A, x0, b, TOL, max_iter):
    '''
    Usage notes: please import numpy as np first, thank you so much
    ----------
    A : Array
        The matrix of your system of linear equations
    x0 : initial value
        Initial value
    b : Right-hand side vector

    TOL : tolerance
        The max degree you can accept (also the convergence condition)( ˘･з･)
    max_iter : Maximum number of iterations
        After all you don't want your computer to blow up either, right (´_ゝ`)...
    Returns
    -------
    x0 : Final solution

    k : Number of iterations

    abc : Infinity norm

    '''
    abc = 1
    k = 0
    r0 = b - A.dot(x0)
    P0 = r0
    while k < max_iter and abc > TOL:
        alpha = (r0.dot(r0)) / (A.dot(P0).dot(P0))
        x1 = x0 + alpha * P0
        r1 = r0 - alpha * A.dot(P0)
        beta = (r1.dot(r1)) / (r0.dot(r0))
        P1 = r1 + beta * P0
        abc = np.linalg.norm(r1, ord=np.inf)
        x0 = x1  # Update x0
        r0 = r1  # Update r0
        P0 = P1  # Update P0
        k += 1
    return x0,k,abc

# Preconditioned matrix

def PCG_function(A, x0, b, TOL, max_iter):
    '''

    Parameters
    ----------
    A : Matrix coefficients
    x0 : Initial value
    b : Right-hand side vector
    TOL : Tolerance value
    max_iter : Maximum number of iterations

    Returns
    -------
    x0 : Approximate solution
    r : Residual
    k : How many iterations it took

    '''
    CI = np.zeros_like(A)
    count = 0
    for i in A:
        CI[count][count] = 1/((A[count][count])**(1/2))
        count += 1
    r = b - A.dot(x0)
    w = CI.dot(r)
    v = CI.dot(w)
    alpha = w.dot(w)
    k = 1
    while k < max_iter :
        u = A.dot(v)
        t = alpha/(v.dot(u))

        x0 = x0 + t*v
        r  = r  - t*u

        w = CI.dot(r)

        beta = w.dot(w)

        if math.sqrt(beta) < TOL:
            break

        S = beta/alpha

        z = CI.dot(w)

        v = z + S*v
        alpha = beta

        k += 1

    return x0,k


### Mie-pu-mie
# Mic test
A = np.array([[0.2, 0.1, 1, 1, 0],
             [0.1, 4, -1, 1, -1],
             [1, -1, 60, 0, -2],
             [1, 1, 0, 8, 4],
             [0, -1, -2, 4, 700]])

b = np.array([1,2,3,4,5])
x0 = np.zeros_like(b)
TOL = 0.01
max_iter = 1000


## Textbook test results
solution,k,abc = CG_function(A, x0, b, TOL, max_iter)  # Result without preconditioning
Psolution,pk = PCG_function(A, x0, b, TOL, max_iter) # Preconditioned result
print(f"Final solution is: {solution}\nMax number of runs is: {k}\ninfinity norm is: {abc}\n")
print(f"Final solution is: {Psolution}\nMax number of runs is: {pk}")




### Official liftoff
n = 40
A = np.zeros((n, n))
b = np.zeros(n)
for i in range(n):
    for j in range(n):
        if i == j:
            A[i, j] = 2 * (i + 1)
        elif i == j + 1 or i + 1 == j: # a12... or a21...
            A[i, j] = -1

for i in range(n):
    b[i] = 1.5*(i+1) - 6

x0 = np.zeros_like(b)
TOL = 0.00001
max_iter = 1000

# Unpreconditioned CG method
solution,k,abc = CG_function(A, x0, b, TOL, max_iter)
print(f"Final solution without preconditioning is: {solution}\nMax number of runs is: {k}\ninfinity norm is: {abc}")


# Preconditioned CG method

Psolution,r,pk = PCG_function(A, x0, b, TOL, max_iter) # Preconditioned result
print(f"Final solution with preconditioning is: {Psolution}\nMax number of runs is: {pk}")




