"""Configuration: everything read from the environment (and the project's .env).

Values are read once, when a module is first imported, so every process of a run
(including the vector-env workers, which import the package themselves) sees the same
settings. A run's single source of truth is the environment it launches with.
"""
