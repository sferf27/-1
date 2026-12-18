# cython: boundscheck=False, wraparound=False
def sum_of_squares_cy(double[:] arr):
    cdef Py_ssize_t i, n = arr.shape[0]
    cdef double total = 0.0
    for i in range(n):
        total += arr[i] * arr[i]
    return total
