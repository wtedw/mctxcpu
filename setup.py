"""Build the Cython hot-loop extension for mctxcpu.

Metadata lives in ``pyproject.toml``; this file only declares the compiled
extension. If Cython is unavailable at build time we skip the extension and the
package falls back to its pure-numpy implementation (``mctxcpu.search._cy is
None``), so an install never hard-fails on a machine without a C toolchain.
"""

from setuptools import setup

try:
  from Cython.Build import cythonize
  ext_modules = cythonize(
      ["mctxcpu/_search_cy.pyx"],
      language_level=3,
      compiler_directives={
          "boundscheck": False,
          "wraparound": False,
          "cdivision": True,
      },
  )
except Exception as e:  # noqa: BLE001  (Cython missing or compile setup failed)
  print(f"[mctxcpu setup] Cython extension skipped ({e!r}); using numpy fallback.")
  ext_modules = []

setup(ext_modules=ext_modules)
