"""Validate that the runtime environment is correctly configured."""
import importlib.util
import sys

REQUIRED_PACKAGES = ["torch", "sklearn", "mlflow", "dvc", "pydantic_settings"]


def validate_environment() -> list[str]:
    """Return a list of environment problems (empty means healthy)."""
    problems: list[str] = []
    for package in REQUIRED_PACKAGES:
        if importlib.util.find_spec(package) is None:
            problems.append(f"missing package: {package}")
    if sys.version_info < (3, 11):  # noqa: UP036
        problems.append("python 3.11+ required")
    return problems


def main() -> int:
    """Print problems and return a process exit code."""
    problems = validate_environment()
    for problem in problems:
        print(problem)
    if not problems:
        print("environment OK")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
