from src import config


def test_models_default_and_env_override(monkeypatch):
    assert config.get_chat_model() == config.DEFAULT_OPENAI_MODEL
    assert config.get_embedding_model() == config.DEFAULT_OPENAI_EMBEDDING_MODEL
    assert config.get_local_embedding_model() == config.DEFAULT_LOCAL_EMBEDDING_MODEL

    monkeypatch.setenv("OPENAI_MODEL", "my-chat-model")
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "my-embedding-model")
    monkeypatch.setenv("LOCAL_EMBEDDING_MODEL", "my-local-model")
    assert config.get_chat_model() == "my-chat-model"
    assert config.get_embedding_model() == "my-embedding-model"
    assert config.get_local_embedding_model() == "my-local-model"
