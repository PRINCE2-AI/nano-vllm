import unittest

try:
    from nanovllm.server.api_server import IncrementalDecoder, ChatMessage, _prompt_token_ids
except ImportError:
    IncrementalDecoder = None


@unittest.skipIf(IncrementalDecoder is None, "Server dependencies required")
class StreamingTests(unittest.TestCase):
    def test_chat_template_accepts_mapping(self):
        from types import SimpleNamespace
        class Tokenizer:
            def apply_chat_template(self, *args, **kwargs):
                return {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1]}
        engine = SimpleNamespace(engine=SimpleNamespace(model_runner=SimpleNamespace(tokenizer=Tokenizer())))
        self.assertEqual(_prompt_token_ids(engine, [ChatMessage(role="user", content="hello")]), [1, 2, 3])

    def test_waits_for_incomplete_unicode(self):
        class Tokenizer:
            def decode(self, tokens, **kwargs):
                return {(): "", (1,): "\ufffd", (1, 2): "é", (1, 2, 3): "é!"}[tuple(tokens)]

        decoder = IncrementalDecoder(Tokenizer())
        self.assertEqual(decoder.push(1), "")
        self.assertEqual(decoder.push(2), "é")
        self.assertEqual(decoder.push(3), "!")
        self.assertEqual(decoder.push(final=True), "")


if __name__ == "__main__":
    unittest.main()
