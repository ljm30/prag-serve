import torch
from transformers import LlamaConfig, LlamaForCausalLM

from prag_serve.backends.hf import HFBackend
from prag_serve.lora import concat, init_lora, load_tensors, merge_into, save_tensors
from prag_serve.train import Trainer

X = torch.tensor([[1, 2, 3, 4, 5]])


def tiny():
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=2)
    return LlamaForCausalLM(config).eval()


def random_lora(seed):
    lora = init_lora(tiny(), rank=2, alpha=32, seed=seed)
    g = torch.Generator().manual_seed(seed)
    for n in lora.B:
        lora.B[n] = 0.05 * torch.randn(lora.B[n].shape, generator=g)
    return lora


def logits(backend, loras):
    with backend.attached(loras), torch.no_grad():
        return backend.model(X).logits


def test_merge_uses_every_document():
    backend = HFBackend.from_model(tiny(), None)
    a, b, c = random_lora(1), random_lora(2), random_lora(3)
    assert not torch.allclose(logits(backend, [(a, 1.0), (b, 1.0), (c, 1.0)]), logits(backend, [(a, 1.0)]))


def test_no_residue_between_requests():
    backend = HFBackend.from_model(tiny(), None)
    a, b = random_lora(1), random_lora(2)
    base = logits(backend, [])
    first = logits(backend, [(a, 1.0)])
    logits(backend, [(b, 1.0)])
    assert torch.equal(first, logits(backend, [(a, 1.0)]))
    assert torch.equal(base, logits(backend, []))


def test_concat_equals_sum():
    backend = HFBackend.from_model(tiny(), None)
    loras = [(random_lora(1), 1.0), (random_lora(2), 0.5), (random_lora(3), 2.0)]
    merged = concat(loras)
    assert merged.rank == 6
    torch.testing.assert_close(logits(backend, loras), logits(backend, [(merged, 1.0)]))


def test_storage_roundtrip(tmp_path):
    lora = random_lora(1)
    save_tensors(lora, tmp_path / "x.safetensors")
    back = load_tensors(tmp_path / "x.safetensors")
    assert back.alpha == lora.alpha
    assert back.A.keys() == lora.A.keys()
    assert all(torch.equal(back.A[n], lora.A[n]) and torch.equal(back.B[n], lora.B[n]) for n in lora.A)


def test_training_is_independent_per_document():
    init = init_lora(tiny(), rank=2, alpha=32)
    doc1, doc2 = [[1, 2, 3, 4], [5, 6, 7]], [[8, 9, 10, 11, 12]]
    trainer = Trainer(tiny(), init)
    trainer.train(doc1)
    after_other = trainer.train(doc2)
    alone = Trainer(tiny(), init).train(doc2)
    assert any(after_other.B[n].abs().sum() > 0 for n in after_other.B)
    assert all(torch.equal(after_other.B[n], alone.B[n]) for n in alone.B)


def test_task_lora_mounted_equals_merged_into_base():
    """OSD trains documents on base + task; serving mounts the task LoRA instead of merging it."""
    task, doc = random_lora(1), random_lora(2)
    mounted = logits(HFBackend.from_model(tiny(), None), [(task, 1.0), (doc, 1.0)])
    merged = tiny()
    merge_into(merged, task)
    torch.testing.assert_close(mounted, logits(HFBackend.from_model(merged, None), [(doc, 1.0)]))


def test_orthogonality_loss_separates_document_from_task():
    init, task = init_lora(tiny(), rank=2, alpha=32), random_lora(3)
    task.A = {n: init.A[n] + 0.01 * torch.randn_like(init.A[n]) for n in init.A}  # overlaps the init
    doc = [[1, 2, 3, 4, 5, 6]] * 20
    overlap = lambda l: sum((l.A[n] @ task.A[n].T).pow(2).sum() for n in l.A)
    plain = Trainer(tiny(), init, lr=1e-2).train(doc)
    ortho = Trainer(tiny(), init, lr=1e-2, ortho=task.A, lambda_orth=10.0).train(doc)
    assert overlap(ortho) < 0.1 * overlap(plain)


def test_regrad_adapter_is_init_minus_scaled_gradient_sum():
    from prag_serve.regrad import MetaLearner

    init, g1, g2 = random_lora(1), random_lora(2), random_lora(3)
    steps = {f"{n}.{k}": torch.tensor(0.1 * (i + 1)) for i, n in enumerate(init.A) for k in "AB"}
    learner = MetaLearner(init, steps, "{question}")
    out = learner.adapter([g1, g2], gamma=2.0)
    for n in init.A:
        torch.testing.assert_close(out.A[n], init.A[n] - 2.0 * steps[f"{n}.A"] * (g1.A[n] + g2.A[n]))
        torch.testing.assert_close(out.B[n], init.B[n] - 2.0 * steps[f"{n}.B"] * (g1.B[n] + g2.B[n]))
    assert all(torch.equal(learner.adapter([]).A[n], init.A[n]) for n in init.A)


def test_regrad_prompt_slots():
    from prag_serve.regrad import MetaLearner, prompt_ids

    class Chars:  # a tokenizer whose ids are the characters
        encode = staticmethod(lambda text, add_special_tokens=False: list(text))

    fill = lambda template, *args: "".join(prompt_ids(Chars, template, *args))
    assert fill("Q: {question}", "{context}?") == "Q: {context}?"  # inserted text is not filled again
    assert fill("{context}|{question}", "q", ["p1", "p2"]) == "p1\np2|q"  # joined as in the original
    assert MetaLearner(None, {}, "{context}{question}").uses_context
    try:
        fill("{question}", "q", ["p"])
        assert False, "passages need a {context} slot"
    except ValueError:
        pass


def test_boolean_settings_are_switches():
    import argparse

    from prag_serve.config import add_args, from_args

    parser = argparse.ArgumentParser()
    add_args(parser, "regrad")
    assert from_args(parser.parse_args([]), "regrad").context is False
    assert from_args(parser.parse_args(["--regrad-context"]), "regrad").context is True
    assert from_args(parser.parse_args(["--regrad-batch-size", "4"]), "regrad").batch_size == 4


def test_server_answers_ask_and_openai_chat():
    import pytest

    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from prag_serve.library import Answer
    from prag_serve.server import create_app

    class FakeLibrary:
        def ask(self, backend, question, *, k, mode, max_new_tokens):
            if mode == "combine":
                raise ValueError("not for this library")
            return Answer(f"{question}|{k}|{max_new_tokens}", ["d1", "d2"][:k])

    client = TestClient(create_app(FakeLibrary(), None, "lib"))
    r = client.post("/ask", json={"question": "q", "k": 1}).json()
    assert r == {"answer": "q|1|None", "doc_ids": ["d1"]}
    r = client.post("/v1/chat/completions", json={
        "model": "lib", "max_tokens": 5, "temperature": 0,
        "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": [{"type": "text", "text": "q"}]}],
    }).json()
    assert r["choices"][0]["message"]["content"] == "q|3|5" and r["doc_ids"] == ["d1", "d2"]
    assert client.post("/ask", json={"question": "q", "mode": "combine"}).status_code == 400
    assert client.get("/v1/models").json()["data"][0]["id"] == "lib"
