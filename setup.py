from setuptools import setup
from Cython.Build import cythonize

setup(
    ext_modules=cythonize("sum_sq_cy.pyx", language_level="3")
)
