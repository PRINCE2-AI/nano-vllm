# Nano-vLLM: a short walkthrough

The following response was observed during the Qwen2.5-1.5B-Instruct GPU
validation, using the in-process chat API with greedy decoding:

```
User: What is the capital of France?
Assistant: The capital of France is Paris.
```

The same validation compared four responses produced serially and concurrently;
they matched. A separate run completed 100 requests and released all KV-cache
blocks. These are small tests, not a claim of production readiness.

To try the API yourself, start the server and send the example request in the
[README](../README.md#setup). The animated walkthrough summarizes the request
flow and the measured fixed-batch comparison; it is an illustration, not a
recording of a live session.

![Illustrated walkthrough](demo.gif)
