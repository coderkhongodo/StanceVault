"""Code for the second-round reviewer requests (explore_10.12).

The package name is ``sv1012`` because ``explore_10.12`` is not a valid Python
identifier. Entry scripts in ``explore_10.12/`` call :func:`sv1012.paths.bootstrap`
so that ``sv1012``, ``explore`` (archived supplementary engine) and
``bird_stance`` (``src/``) are importable without installing anything.

Pure-Python modules (``stats``, ``allocation``, ``orders``, ``noise``,
``yamlio``) have no third-party dependency and run on any Python >= 3.9.
Torch-dependent modules (``memory``, ``engine``, ``olora``) are imported only
by training entry points.
"""
