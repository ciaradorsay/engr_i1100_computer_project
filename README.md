# ENGR I1100 Computer Project Fall 2026 #
## Instructor: Dr. Jeffrey Morris, City College of New York ##

>"This project addresses the heat equation as well as the wave equation, both in 1D on a finite	domain."

# Setting up
```
# Make, activate virtual environment
python3 -m venv .venv
source .venv/bin/activate
pipx install poetry

# Linting
pipx install pre-commit
pre-commit install

# Set up environment
poetry lock
poetry install

# Run solver
poetry run python -m src.main -plot_path /Users/ciaradorsay/Documents/Git_repos/engr_i1100_computer_project/plots
```

## 1D Heat equation	with constant coefficients:	validation of code predictions against analytical solution
## Nonlinear heat transfer,	k(T)
