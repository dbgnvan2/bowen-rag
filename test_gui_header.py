"""Desktop GUI header line: model, thinking mode and estimated tokens used."""
import unittest

import bowen_rag_gui as gui


class TestLLMStatusText(unittest.TestCase):
    def test_estimate_tokens(self):
        self.assertEqual(gui.estimate_tokens(""), 0)
        self.assertEqual(gui.estimate_tokens(None), 0)
        self.assertEqual(gui.estimate_tokens("abcd"), 1)
        self.assertEqual(gui.estimate_tokens("abcde"), 2)

    def test_claude_shows_adaptive_effort(self):
        t = gui.llm_status_text("claude", "claude-opus-5-5", 12345)
        self.assertIn("claude · claude-opus-5-5", t)
        self.assertIn(f"adaptive, effort {gui.THINKING_EFFORT}", t)
        self.assertIn("~12,345 tokens", t)
        self.assertIn("estimate", t)

    def test_each_provider_has_a_thinking_label(self):
        for p in ("claude", "openai", "deepseek", "ollama"):
            self.assertNotIn("thinking: unknown", gui.llm_status_text(p, "m", 0), p)


class TestHeaderWiring(unittest.TestCase):
    """Build the real window (hidden) and check the line follows provider and tokens."""

    def setUp(self):
        try:
            self.root = gui.tk.Tk()
        except gui.tk.TclError as e:
            self.skipTest(f"no display: {e}")
        self.root.withdraw()
        self.app = gui.App(self.root)

    def tearDown(self):
        self.root.destroy()

    def test_line_follows_provider_and_tokens(self):
        self.app.provider.set("deepseek")
        self.app.deepseek_mdl.set("deepseek-v4-pro")
        self.assertIn("deepseek · deepseek-v4-pro", self.app.llm_info.get())
        self.app._add_tokens(1000)
        self.app._add_tokens(234)
        self.assertIn("~1,234 tokens", self.app.llm_info.get())


if __name__ == "__main__":
    unittest.main()


class TestModeHelp(unittest.TestCase):
    """Search, Report and Chat share one mode help text in each app."""

    def test_both_apps_use_shared_help_on_three_pages(self):
        from pathlib import Path
        here = Path(__file__).parent
        for name in ("bowen_rag_gui.py", "streamlit_app.py"):
            src = (here / name).read_text()
            uses = src.count("RETRIEVAL_MODE_HELP") - 1   # minus the definition
            self.assertEqual(uses, 3, name)

    def test_help_explains_embedding_and_hybrid(self):
        self.assertIn("Embedding", gui.RETRIEVAL_MODE_HELP)
        self.assertIn("Hybrid", gui.RETRIEVAL_MODE_HELP)
        self.assertNotIn("Exact phrase", gui.RETRIEVAL_MODE_HELP)
