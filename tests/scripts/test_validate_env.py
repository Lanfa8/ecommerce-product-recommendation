from scripts.validate_env import validate_environment


def test_validate_environment_returns_list():
    problems = validate_environment()
    assert isinstance(problems, list)
