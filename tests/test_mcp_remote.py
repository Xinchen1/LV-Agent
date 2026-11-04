"""远程 MCP 支持单测: url 配置经 mcp-remote 桥接成 stdio + 自然语言识别。

无网络: 只验证配置展开/推断/持久化, 不真正拉起 mcp-remote。
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_project.tools.mcp_client import McpManager  # noqa: E402
from agent_project.tools.mcp_setup import McpAutoConfigurator  # noqa: E402


# ============ _expand_remote_cfg ============

class TestExpandRemoteCfg:
    def test_url_only_expands_to_wrapper(self):
        cfg = {"enabled": True, "url": "https://mcp.example.com/mcp"}
        out = McpManager._expand_remote_cfg(cfg)
        assert out["command"] == sys.executable
        wrapper = McpManager._remote_wrapper_path()
        assert out["args"][0] == wrapper
        assert out["args"][1] == "https://mcp.example.com/mcp"
        assert out["_remote_url"] == "https://mcp.example.com/mcp"
        assert out["init_timeout"] >= 180
        # 原配置不被修改
        assert "command" not in cfg

    def test_headers_become_header_args(self):
        cfg = {
            "url": "https://x.example.com/sse",
            "headers": {"Authorization": "Bearer abc123", "X-Custom": "v"},
        }
        out = McpManager._expand_remote_cfg(cfg)
        args = out["args"]
        assert "--header" in args
        assert "Authorization: Bearer abc123" in args
        assert "X-Custom: v" in args

    def test_explicit_command_untouched(self):
        cfg = {"command": "npx", "args": ["-y", "something"], "url": "https://x/"}
        out = McpManager._expand_remote_cfg(cfg)
        assert out["command"] == "npx"
        assert "_remote_url" not in out

    def test_no_url_untouched(self):
        cfg = {"command": "npx", "args": []}
        assert McpManager._expand_remote_cfg(cfg) is cfg

    def test_wrapper_path_exists(self):
        p = Path(McpManager._remote_wrapper_path())
        assert p.exists(), f"wrapper missing: {p}"


# ============ McpAutoConfigurator remote 推断 ============

class TestRemoteInference:
    def test_url_detected_as_remote(self):
        cfg = McpAutoConfigurator()
        assert cfg.infer_server_type("add remote MCP https://mcp.foo.com/mcp") == "remote"
        assert cfg.infer_server_type("接入 https://a.b.c/sse 这个远程服务") == "remote"

    def test_build_remote_config(self):
        cfg = McpAutoConfigurator()
        name, server_cfg = cfg.infer_and_build("add https://mcp.example.com/mcp with token abcdef1234")
        assert name == "mcp_example_com"
        assert server_cfg["url"] == "https://mcp.example.com/mcp"
        assert server_cfg["headers"]["Authorization"] == "Bearer abcdef1234"
        assert server_cfg["enabled"] is True
        assert server_cfg["init_timeout"] >= 180

    def test_build_remote_no_token(self):
        cfg = McpAutoConfigurator()
        _, server_cfg = cfg.infer_and_build("https://plain.example.com/mcp")
        assert server_cfg["url"] == "https://plain.example.com/mcp"
        assert server_cfg["headers"] == {}

    def test_url_trailing_punct_stripped(self):
        cfg = McpAutoConfigurator()
        _, server_cfg = cfg.infer_and_build("用这个 https://x.io/mcp。")
        assert server_cfg["url"] == "https://x.io/mcp"

    def test_save_config_strips_internal_keys(self, tmp_path):
        cfg = McpAutoConfigurator()
        _, server_cfg = cfg.infer_and_build("https://mcp.example.com/mcp")
        path = tmp_path / "config.yaml"
        cfg.save_config(str(path), "my-remote", server_cfg)
        import yaml
        raw = yaml.safe_load(path.read_text())
        saved = raw["mcp"]["servers"]["my-remote"]
        assert saved["url"] == "https://mcp.example.com/mcp"
        assert all(not k.startswith("_") for k in saved)
        assert raw["mcp"]["enabled"] is True

    def test_known_still_works(self):
        cfg = McpAutoConfigurator()
        assert cfg.infer_server_type("enable filesystem MCP for ~/Desktop") == "filesystem"


# ============ McpManager 集成(不真正拉进程) ============

class TestManagerRemoteIntegration:
    def test_add_remote_server_creates_stdio_conn(self):
        mgr = McpManager()
        cfg = {"enabled": True, "url": "https://mcp.example.com/mcp",
               "headers": {"Authorization": "Bearer t"}}
        conn = mgr.add_server("my-remote", cfg)
        assert conn is not None
        assert conn.command == sys.executable
        assert conn.args[0] == McpManager._remote_wrapper_path()
        assert "https://mcp.example.com/mcp" in conn.args
        mgr.remove_server("my-remote")

    def test_disabled_remote_skipped(self):
        mgr = McpManager()
        assert mgr.add_server("off", {"enabled": False, "url": "https://x/mcp"}) is None
        assert "off" not in mgr.servers
