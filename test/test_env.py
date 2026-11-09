import os

from lib.env import load_env


def test_load_env_expands_and_respects_shell(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text("# comment\nNGD_T_ROOT=/a/b\nNGD_T_DATA=${NGD_T_ROOT}/data   # inline\n"
                 "export NGD_T_Q='quoted'\nNGD_T_SHELL=from_file\n")
    for k in ("NGD_T_ROOT", "NGD_T_DATA", "NGD_T_Q"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("NGD_T_SHELL", "from_shell")
    v = load_env(f)
    assert v["NGD_T_DATA"] == "/a/b/data"
    assert v["NGD_T_Q"] == "quoted"
    assert os.environ["NGD_T_SHELL"] == "from_shell"


def test_missing_file_is_not_an_error(tmp_path):
    assert load_env(tmp_path / "missing.env") == {}
