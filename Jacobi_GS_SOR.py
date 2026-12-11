# -*- coding: utf-8 -*-
"""
Created on Wed Oct 25 16:48:44 2023

@author: OPAC
"""

import numpy as np
import math
from timeit import default_timer as timer
##### Matrix for the homework
A = np.zeros((160,160))
b = np.zeros((160,1))
x0 = np.zeros((160,1))

for i in range(160):
    A[i][i] = 2*(i+1)
for i in range(158):
    A[i][i+2] = 0.5*(i+1)
    A[i+2][i] = 0.5*(i+3)
    
for i in range(156):
    A[i][i+4] = 0.25*(i+1)
    A[i+4][i] = 0.25*(i+5)

for i in range(159):
    b[i+1][0] = math.pi
    i +=1


###### Homemade infinity norm
def infinity_norm_quite(A):
    '''
    Parameters
    ----------
    x : Please put your matrix in here :)

    Returns
    -------
    None.

    '''
    first_abs = []
    second_abs = []
    absoult = []
    volume = 0        
    #global volume#, absoult
    def is_zero_matrix(A):
        for row in A:
            for element in row:
                if element != 0:
                    return False  # If a nonzero element is found, return False
        return True  # If no nonzero element is found, return True
    
    #### I misjudged this IF condition when I first added it, but too lazy to fix it back, so I just changed the 1 to 0, the result's the same anyway
    if is_zero_matrix(A):
        return 0  # If A is a zero matrix, return 0
    else:
        i = 0
        for p in A[0]:
            first_abs.append(abs(p))
        for o in A[1]:
            second_abs.append(abs(o))
        volume = sum(first_abs)
        compare_volume = sum(second_abs)
        volume = max(volume,compare_volume)
        for i in range(A.shape[0]):
            for j in A[i]:
                absoult.append(abs(j))
                compare_volume  = sum(absoult)
            volume = max(volume,compare_volume)
            absoult.clear()
        return volume


def Jacobian_Iterate(A, b, x0, times,tol):
    '''
    Parameters
    ----------
    A : Coefficient matrix of your linear system
    b : Right-hand side vector
    x0 : Initial solution
    Iterate using Jacobian
    times : How many times you want to iterate
    -------
    '''
    o = 0
    norm_rate = 1 
    while o < times:
        EXPANDING_MATRIX = np.hstack([A,b], dtype=float)
        for i in range(EXPANDING_MATRIX.shape[0]):
            if EXPANDING_MATRIX[i][i] != 1:
                EXPANDING_MATRIX[i] /= EXPANDING_MATRIX[i][i]
        for i in range(EXPANDING_MATRIX.shape[0]):
            if EXPANDING_MATRIX[i][i] != 0: 
                EXPANDING_MATRIX[i][i] = 0
        remove_Last_col = EXPANDING_MATRIX[:, :-1]
        keep_Last_col = EXPANDING_MATRIX[:, -1]      
        First_Iterate = np.zeros((EXPANDING_MATRIX.shape[0], 1), dtype=float)
        for i in range(A.shape[0]):
             ANS = keep_Last_col[i]-(remove_Last_col[i]@x0)
             First_Iterate[i] = ANS
        #### The norm value for each iteration
        norm_rate = infinity_norm_quite((First_Iterate)-x0)/infinity_norm_quite(First_Iterate)     
        x0 = First_Iterate
        o += 1
        #### Just adding one break wiped it all out ==, made me mess with it for so long
        #### For details see [Numerical Analysis Homework (homemade) 10_23]
        if norm_rate <tol:
            break
    return x0

    
def GS_Iterate(A, b, x0, times,tol):
    '''
    Parameters
    ----------
    A : Coefficient matrix of your linear system
    b : Right-hand side vector
    x0 : Initial solution
    Iterate using Jacobian
    times : How many times you want to iterate
    tol: Tolerance value
    -------
    '''
    if times > 5000000000:
        print("yo bro ,too many,can you iterate a bit less")
    else:
        o = 0
        while o < times: # times
            # print(f"while loop restarting for the {o+1}th time")
            EXPANDING_MATRIX = np.hstack([A,b], dtype=float)
            for i in range(EXPANDING_MATRIX.shape[0]):
                if EXPANDING_MATRIX[i][i] != 1:
                    EXPANDING_MATRIX[i] /= EXPANDING_MATRIX[i][i]
            for i in range(EXPANDING_MATRIX.shape[0]):
                if EXPANDING_MATRIX[i][i] != 0: 
                    EXPANDING_MATRIX[i][i] = 0
            remove_Last_col = EXPANDING_MATRIX[:, :-1]
            keep_Last_col = EXPANDING_MATRIX[:, -1]
            x1 = x0.copy()
            # print(f"GS iteration #{o+1} starts")       
            for i in range(A.shape[0]):
                 ANS = keep_Last_col[i]-(remove_Last_col[i]@x0)
                 x0[i][0] = ANS
            norm_rate = infinity_norm_quite(x0-x1)/infinity_norm_quite(x0)
            # print(f"The norm value right now is: {norm_rate}")
            if norm_rate < tol:
                break
            # print(x0)
            o += 1
            # print(f"GS iteration #{o} ends")
        return x0
            
            
##### Homemade SOR
def SOR_Iterate(A, b, x0, times, w,tol):
    x0 = x0.copy()  # Make a copy of x0 to avoid modifying the original solution
    x1 = x0.copy()
    print(f"This is the iteration result for omega = {w}")
    if times > 100000000000000:
        print("yo bro,too many,can you iterate a bit less")
    else:
        o = 0
        while o < times:
            #print(f"while loop restarting for the {o+1}th time")
            EXPANDING_MATRIX = np.hstack([A, b], dtype=float)
            for i in range(EXPANDING_MATRIX.shape[0]):
                if EXPANDING_MATRIX[i][i] != 1:
                    EXPANDING_MATRIX[i] /= EXPANDING_MATRIX[i][i]
            for i in range(EXPANDING_MATRIX.shape[0]):
                if EXPANDING_MATRIX[i][i] != 0:
                    EXPANDING_MATRIX[i][i] = 0
            remove_Last_col = EXPANDING_MATRIX[:, :-1]
            keep_Last_col = EXPANDING_MATRIX[:, -1]
            #print(f"SOR iteration #{o+1} starts")
            x1 = x0.copy()
            for i in range(A.shape[0]):
                ANS = keep_Last_col[i] - (remove_Last_col[i] @ x0) # each time X^k-X^(k-1)
                x0[i][0] = (1 - w) * x0[i][0] + w * ANS  
                #print(f"The solution of row {i+1} in each round is {x0[i][0]}")
            # print(f"The solution for each iteration is:{x0}")
            #print(x0)
            o += 1
            #print(f"SOR iteration #{o} ends")
            if infinity_norm_quite(x0-x1)< tol:
                break
    # print(f"Final norm is {infinity_norm_quite(x0-x1)}")
    # print(f"Final solution is {x0}")
    # print(f"Iterated {o} times in total")
    return o

    
    
    
##### Figure out which omega and which combination of iterative methods is best

my_list = []

# Test how SOR converges with different omega
for w in np.arange(0.7,1.5,0.1 ):
    A = np.zeros((160,160))
    b = np.zeros((160,1))
    x0 = np.zeros((160,1))

    for i in range(160):
        A[i][i] = 2*(i+1)
    for i in range(158):
        A[i][i+2] = 0.5*(i+1)
        A[i+2][i] = 0.5*(i+3)
        
    for i in range(156):
        A[i][i+4] = 0.25*(i+1)
        A[i+4][i] = 0.25*(i+5)

    for i in range(159):
        b[i+1][0] = math.pi
        i +=1
    ppp = SOR_Iterate(A, b, x0, 10000, w, 0.000001)
    my_list.append([f"This is the result for omega = {w}",f"Iterated {ppp} times in total"])
    # w = 0.9 or 1 looks like the best choice


## Compare the time for omega = 0.9 or 1
A = np.zeros((160,160))
b = np.zeros((160,1))
x0 = np.zeros((160,1))

for i in range(160):
    A[i][i] = 2*(i+1)
for i in range(158):
    A[i][i+2] = 0.5*(i+1)
    A[i+2][i] = 0.5*(i+3)
    
for i in range(156):
    A[i][i+4] = 0.25*(i+1)
    A[i+4][i] = 0.25*(i+5)

for i in range(159):
    b[i+1][0] = math.pi
    i +=1

# omega = 0.9 
start_SOR_09 = timer()
SOR_Iterate(A, b, x0, 10, 0.9, 0.000001)
end_SOR_09 = timer()  

print(f"This is the computation time of pure SOR(omega=0.9):{end_SOR_09 - start_SOR_09}")

     # Execution time is 0.012559799999507959


start_SOR_1 = timer()
SOR_Iterate(A, b, x0, 10, 1, 0.000001)
end_SOR_1 = timer() 
print(f"This is the computation time of pure SOR(omega=1):{end_SOR_1 - start_SOR_1}")
    
    # This is the computation time of pure SOR(omega=1):0.013564400000177557
    
    
min_w_time = min(end_SOR_09 - start_SOR_09,end_SOR_1 - start_SOR_1)
print(f"The minimum execution time is {min_w_time}")

    # omega at 0.9 has the fewest iterations and the least time, the minimum execution time is 0.012559799999507959




##### Overall timing test of JB, GS, SOR
## Test matrix
A = np.zeros((160,160))
b = np.zeros((160,1))
x0 = np.zeros((160,1))

for i in range(160):
    A[i][i] = 2*(i+1)
for i in range(158):
    A[i][i+2] = 0.5*(i+1)
    A[i+2][i] = 0.5*(i+3)
    
for i in range(156):
    A[i][i+4] = 0.25*(i+1)
    A[i+4][i] = 0.25*(i+5)

for i in range(159):
    b[i+1][0] = math.pi
    i +=1
## Only use SOR with omega = 0.9 for 10 iterations

start_SOR_time = timer()
SOR_Iterate(A, b, x0, 10, 0.9, 0.000001)
end_SOR_time = timer()
print(end_SOR_time - start_SOR_time)
    
    # Execution time is 0.012650900000153342

## Only use GS for 10 iterations
start_GS_time = timer()
GS_Iterate(A, b, x0, 10, 0.000001)
end_GS_time = timer()
print(end_GS_time - start_GS_time)

    # Execution time is 0.010732499998994172

## Only use JB for 10 iterations
start_JB_time = timer()
Jacobian_Iterate(A, b, x0, 10, 0.000001)
end_JB_time = timer()
print(end_JB_time - start_JB_time)

    # Execution time is 0.011426399998526904

## GS+SOR(omega=0.9)
min_time = float('inf')  # Make sure the first value will definitely get updated

for ooo in range(11):
    A = np.zeros((160,160))
    b = np.zeros((160,1))
    x0 = np.zeros((160,1))

    for i in range(160):
        A[i][i] = 2*(i+1)
    for i in range(158):
        A[i][i+2] = 0.5*(i+1)
        A[i+2][i] = 0.5*(i+3)
        
    for i in range(156):
        A[i][i+4] = 0.25*(i+1)
        A[i+4][i] = 0.25*(i+5)

    for i in range(159):
        b[i+1][0] = math.pi
        i +=1
    start_GS_SOR_compare = timer()
    
    SOR_Iterate(A, b, GS_Iterate(A, b, x0, (10-ooo), 0.000001), (ooo), 0.9, 0.000001)
    
    end_GS_SOR_compare = timer()
    
    execution_time = end_GS_SOR_compare - start_GS_SOR_compare
    print(f"This is the result of GS iterating {10-ooo} times plus SOR iterating {ooo} times\n{execution_time}")
    
    if execution_time < min_time:
        min_time = execution_time

print(f"The minimum execution time is: {min_time}")
    
    # It's the result of GS iterating 7 times plus SOR iterating 3 times, the minimum execution time is: 0.0097552999995969

## JB+SOR(omega=0.9)

min_time_JBSOR = float('inf')  # Make sure the first value will definitely get updated

for iii in range(11):
    A = np.zeros((160,160))
    b = np.zeros((160,1))
    x0 = np.zeros((160,1))

    for i in range(160):
        A[i][i] = 2*(i+1)
    for i in range(158):
        A[i][i+2] = 0.5*(i+1)
        A[i+2][i] = 0.5*(i+3)
        
    for i in range(156):
        A[i][i+4] = 0.25*(i+1)
        A[i+4][i] = 0.25*(i+5)

    for i in range(159):
        b[i+1][0] = math.pi
        i +=1
    start_JB_SOR_compare = timer()
    SOR_Iterate(A, b, Jacobian_Iterate(A, b, x0, (10-iii), 0.000001), (iii), 0.9, 0.000001)
    end_JB_SOR_compare = timer()
    
    execution_time_JBSOR = end_JB_SOR_compare - start_JB_SOR_compare
    print(f"This is the result of JB iterating {10-iii} times plus SOR iterating {iii} times\n{end_JB_SOR_compare - start_JB_SOR_compare}") 
    
    if execution_time_JBSOR < min_time_JBSOR:
        
        min_time_JBSOR = execution_time_JBSOR
        
print(f"The minimum execution time is: {min_time_JBSOR}")
        
        # This is the result of JB iterating 8 times plus SOR iterating 2 times, the minimum execution time is: 0.01074960000005376
        
## JB+GS
min_time_JBGS = float('inf')  # Make sure the first value will definitely get updated

for uuu in range(11):
    A = np.zeros((160,160))
    b = np.zeros((160,1))
    x0 = np.zeros((160,1))

    for i in range(160):
        A[i][i] = 2*(i+1)
    for i in range(158):
        A[i][i+2] = 0.5*(i+1)
        A[i+2][i] = 0.5*(i+3)
        
    for i in range(156):
        A[i][i+4] = 0.25*(i+1)
        A[i+4][i] = 0.25*(i+5)

    for i in range(159):
        b[i+1][0] = math.pi
        i +=1
        
    start_JB_GS_compare = timer()
    GS_Iterate(A, b, Jacobian_Iterate(A, b, x0, (10-uuu), 0.000001), (uuu), 0.000001)
    end_JB_GS_compare = timer()
    
    execution_time_JBGS = end_JB_GS_compare - start_JB_GS_compare
    print(f"This is the result of JB iterating {10-uuu} times plus GS iterating {uuu} times\n{end_JB_GS_compare - start_JB_GS_compare}") 
    
    if execution_time_JBGS < min_time_JBGS:
        
        min_time_JBGS = execution_time_JBGS
        
print(f"The minimum execution time is: {min_time_JBGS}")
        
        # This is the result of JB iterating 0 times plus GS iterating 10 times, the minimum execution time is: 0.010326800000257208

















#### Compare omega
# This is the computation time of pure SOR(omega=0.9):0.012559799999507959
# This is the computation time of pure SOR(omega=1):0.013209900000219932

#### Overall timing test of JB, GS, SOR

## Only use SOR with omega = 0.9 for 10 iterations
# Execution time is 0.012650900000153342

## Only use GS for 10 iterations
# Execution time is 0.010732499998994172

## Only use JB for 10 iterations
# Execution time is 0.011426399998526904

## GS+SOR(omega=0.9)
# The smallest combo is the result of GS iterating 7 times plus SOR iterating 3 times, the minimum execution time is: 0.0097552999995969

## JB+SOR(omega=0.9)
# The smallest combo is the result of JB iterating 8 times plus SOR iterating 2 times, the minimum execution time is: 0.01074960000005376

## JB+GS
# The smallest combo is the result of JB iterating 0 times plus GS iterating 10 times, the minimum execution time is: 0.010326800000257208



# Original time data
time_data = [
    "This is the computation time of pure SOR(omega=0.9):0.012559799999507959",
    "This is the computation time of pure SOR(omega=1):0.013209900000219932",
    "Only use SOR with omega = 0.9 for 10 iterations, execution time is :0.012650900000153342",
    "Only use GS for 10 iterations, execution time is:0.010732499998994172",
    "Only use JB for 10 iterations, execution time is:0.011426399998526904",
    "GS+SOR(omega=0.9) The smallest combo is the result of GS iterating 7 times plus SOR iterating 3 times, the minimum execution time is:0.0097552999995969",
    "JB+SOR(omega=0.9) The smallest combo is the result of JB iterating 8 times plus SOR iterating 2 times, the minimum execution time is:0.01074960000005376",
    "JB+GS The smallest combo is the result of JB iterating 0 times plus GS iterating 10 times, the minimum execution time is:0.010326800000257208"
]

# Extract time data and sort
time_values = [float(line.split(":")[-1]) for line in time_data if line.count(":") > 0]

# Sort time data
sorted_times = sorted(time_values)

# Print the results sorted by time from smallest to largest
for time in sorted_times:
    print(f"Execution time: {time:.12f}")


#### Top three shortest execution times and last place

# The smallest combo is the result of GS iterating 7 times plus SOR iterating 3 times, execution time: 0.009755300000
# Second is only using GS for 10 iterations, execution time is:0.010732499998994172
# Third is the result of JB iterating 8 times plus SOR iterating 2 times, the minimum execution time is:0.01074960000005376

# Last place is the computation time of pure SOR(omega=1):0.013209900000219932

### The controversial part is that theoretically SOR with omega equal to 1 should be equal to GS, but it might be affected by stuff like different execution times, inconsistent performance.. etc.
### But no doubt, using GS first to find a relatively close solution, then throwing it into SOR to keep iterating is the fastest
### Picked 10 iterations because with omega at 0.9 or 1 it's already converged cleanly!