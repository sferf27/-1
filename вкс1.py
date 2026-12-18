import os
import time
import subprocess
import sys
import numpy as np
from scipy import sparse

# ЗАДАЧА 1
arr_f32 = np.array([0.1, 0.2, 0.3], dtype=np.float32)
sum_f32 = np.sum(arr_f32)
exact_sum = 0.6

eps_f32 = np.finfo(np.float32).eps
eps_f64 = np.finfo(np.float64).eps

a = np.float64(1.0000001)
b = np.float64(1.0000000)
diff_exact = 1e-7
diff_calc = a - b

x32 = np.float32(1000000.1)
y32 = np.float32(1000000.0)
diff32_calc = x32 - y32

print("ЗАДАЧА 1:")
print(f"Сумма [0.1, 0.2, 0.3] в float32: {sum_f32:.10f} | Точное: {exact_sum} | Ошибка: {abs(float(sum_f32) - exact_sum):.10e}")
print(f"Машинное эпсилон: float32 = {eps_f32:.3e} | float64 = {eps_f64:.3e}")
print(f"Катастрофическая отмена (float64): {a} - {b} = {diff_calc:.16e} (ожидалось {diff_exact:.16e})")
print(f"Катастрофическая отмена (float32): {x32} - {y32} = {diff32_calc:.10f} (ожидалось 0.1)")


# ЗАДАЧА 2
np.random.seed(42)
A = np.random.randint(-10, 15, size=(4, 5))

row_2 = A[1, :]
col_3 = A[:, 3]
sub_arr = A[1:4, 2:5]
fancy_sub = A[np.ix_([0, 2, 3], [1, 4])]

A_pos = A.copy()
A_pos[A_pos < 0] = 0

B = np.array([[10], [20], [30], [40]])
C = np.array([[1, 2, 3, 4, 5]])
broadcast_sum = B + C

print("ЗАДАЧА 2:")
print("Исходный массив A (4x5):")
print(A)
print("\nВторая строка A[1, :]:", row_2)
print("Столбец с индексом 3 A[:, 3]:", col_3)
print("Подмассив (строки 1-3, столбцы 2-4):")
print(sub_arr)
print("\nFancy-индексация (строки [0, 2, 3], столбцы [1, 4]):")
print(fancy_sub)
print("\nПосле замены отрицательных элементов на 0:")
print(A_pos)
print("\nBroadcasting B(4,1) + C(1,5):")
print(broadcast_sum)


# ЗАДАЧА 3
mmap_file = 'large_array.dat'
shape = (1000, 1000)

mm_write = np.memmap(mmap_file, dtype='float64', mode='w+', shape=shape)
mm_write[:] = np.random.rand(*shape)
mm_write.flush()
del mm_write

mm_read = np.memmap(mmap_file, dtype='float64', mode='r', shape=shape)
single_row = mm_read[500, :].copy()
single_col = mm_read[:, 500].copy()

n_repeats = 20

t0 = time.perf_counter()
for _ in range(n_repeats):
    s_row = 0.0
    for i in range(shape[0]):
        s_row += mm_read[i, :].sum()
t_row_major = (time.perf_counter() - t0) / n_repeats

t0 = time.perf_counter()
for _ in range(n_repeats):
    s_col = 0.0
    for j in range(shape[1]):
        s_col += mm_read[:, j].sum()
t_col_major = (time.perf_counter() - t0) / n_repeats

print("ЗАДАЧА 3:")
print(f"Прочитана строка 500 (первые 5 значений): {single_row[:5]}")
print(f"Прочитан столбец 500 (первые 5 значений): {single_col[:5]}")
print(f"Среднее время обхода по строкам (row-major, C-order):  {t_row_major:.5f} сек")
print(f"Среднее время обхода по столбцам (column-major):       {t_col_major:.5f} сек")
print("Объяснение: NumPy по умолчанию хранит массивы в памяти построчно (C-order). При обходе по строкам")
print("данные читаются из кэш-линий процессора последовательно (cache hit), а при обходе по столбцам")
print("происходят постоянные скачки по памяти и промахи кэша (cache miss).")


# ЗАДАЧА 4
M_csr = sparse.random(5, 5, density=0.2, format='csr', random_state=42)

M_coo = M_csr.tocoo()
M_csc = M_csr.tocsc()

vec = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
vec_res = M_csr.dot(vec)

big_sparse = sparse.random(1000, 1000, density=0.01, format='csr', random_state=42)
big_dense = big_sparse.toarray()

t0 = time.perf_counter()
_ = big_sparse @ big_sparse
t_sparse_mul = time.perf_counter() - t0

t0 = time.perf_counter()
_ = big_dense @ big_dense
t_dense_mul = time.perf_counter() - t0

print("ЗАДАЧА 4:")
print("CSR матрица (5x5, плотность ~20%):")
print(M_csr.toarray().round(3))
print(f"Ненулевых элементов: {M_csr.nnz} | Форматы: {type(M_csr).__name__}, {type(M_coo).__name__}, {type(M_csc).__name__}")
print("Результат умножения M_csr @ vec:", np.round(vec_res, 3))
print(f"\nУмножение 1000x1000 (плотность 0.01): CSR = {t_sparse_mul:.5f} сек | Dense = {t_dense_mul:.5f} сек")
print(f"Ускорение: в {t_dense_mul / max(t_sparse_mul, 1e-9):.1f} раз")


# ЗАДАЧА 5
def sum_of_squares_py(arr):
    total = 0.0
    for x in arr:
        total += x * x
    return total

pyx_code = """# cython: boundscheck=False, wraparound=False
def sum_of_squares_cy(double[:] arr):
    cdef Py_ssize_t i, n = arr.shape[0]
    cdef double total = 0.0
    for i in range(n):
        total += arr[i] * arr[i]
    return total
"""

setup_code = """from setuptools import setup
from Cython.Build import cythonize

setup(
    ext_modules=cythonize("sum_sq_cy.pyx", language_level="3")
)
"""

with open('sum_sq_cy.pyx', 'w', encoding='utf-8') as f:
    f.write(pyx_code)
with open('setup.py', 'w', encoding='utf-8') as f:
    f.write(setup_code)

print(" ЗАДАЧА 5:")
n_cy = 10_000_000
data_np = np.arange(n_cy, dtype=np.float64)

try:
    subprocess.run([sys.executable, 'setup.py', 'build_ext', '--inplace'], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    from sum_sq_cy import sum_of_squares_cy

    t0 = time.perf_counter()
    res_py = sum_of_squares_py(data_np)
    t_py = time.perf_counter() - t0

    t0 = time.perf_counter()
    res_cy = sum_of_squares_cy(data_np)
    t_cy = time.perf_counter() - t0

    print(f"Python цикл (10^7 эл.): {t_py:.4f} сек | Результат: {res_py:.4e}")
    print(f"Cython (10^7 эл.):      {t_cy:.4f} сек | Результат: {res_cy:.4e}")
    print(f"Ускорение Cython: в {t_py / max(t_cy, 1e-9):.1f} раз")
except Exception as e:
    print("Файлы sum_sq_cy.pyx и setup.py созданы, но автоматическая компиляция не выполнена.")
    print("Для ручной компиляции выполните в терминале: python setup.py build_ext --inplace")
    print(f"Причина: {e}")
    t0 = time.perf_counter()
    res_py = sum_of_squares_py(data_np)
    t_py = time.perf_counter() - t0
    print(f"Время обычного Python-цикла (10^7 эл.): {t_py:.4f} сек | Результат: {res_py:.4e}")