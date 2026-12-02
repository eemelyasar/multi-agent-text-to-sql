from dataclasses import replace

from backend.config import Settings


TEST_SECRET = "synthetic-test-secret-123456"


def test_api_key_hidden_from_repr():

    settings = Settings(
        groq_api_key=TEST_SECRET,
    )

    assert TEST_SECRET not in repr(settings)


def test_api_key_hidden_from_str():

    settings = Settings(
        groq_api_key=TEST_SECRET,
    )

    assert TEST_SECRET not in str(settings)


def test_api_key_remains_accessible():

    settings = Settings(
        groq_api_key=TEST_SECRET,
    )

    assert settings.groq_api_key == TEST_SECRET


def test_replaced_api_key_remains_hidden():

    settings = Settings(
        groq_api_key=TEST_SECRET,
    )

    updated = replace(
        settings,
        groq_api_key="another-test-secret",
    )

    assert "another-test-secret" not in repr(updated)

    assert updated.groq_api_key == "another-test-secret"


def test_nonsecret_configuration_remains_visible():

    settings = Settings(
        groq_api_key=TEST_SECRET,
        groq_model="test-model",
    )

    assert "test-model" in repr(settings)
    assert TEST_SECRET not in repr(settings)
