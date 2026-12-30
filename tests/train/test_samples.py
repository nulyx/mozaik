def test_samples_show_why_generation_stopped():
    from mozaik.train.samples import format_samples

    text = format_samples(
        [
            {"lang": "tr", "prompt": "Bir varmış", "output": " bir yokmuş.", "stop": "eos"},
            {"lang": "en", "prompt": "Once", "output": " upon\na", "stop": "limit"},
            {"lang": "tr", "prompt": "Sen kimsin?", "output": "Ben Mozaik.", "stop": "end"},
        ],
        "adım 10",
    )
    lines = text.splitlines()
    assert lines[1].endswith("bir yokmuş. (eos)")
    assert lines[2].endswith("upon ⏎ a (sınır)")
    assert lines[3].endswith("→ Ben Mozaik. (end)")


def test_every_prompt_has_its_own_fixed_seed(monkeypatch):
    """One shared seed made the prompts draw the same random numbers, so completions ended alike."""
    from mozaik.inference.generator import Generator
    from mozaik.train.samples import BASE_PROMPTS, SFT_PROMPTS, generate_samples

    seeds = []

    def record(self, *args, seed=None, **kwargs):
        seeds.append(seed)
        return ""

    monkeypatch.setattr(Generator, "__init__", lambda self, model: setattr(self, "last_stop", None))
    monkeypatch.setattr(Generator, "complete", record)
    monkeypatch.setattr(Generator, "chat_reply", record)
    for stage, prompts in (("base", BASE_PROMPTS), ("sft", SFT_PROMPTS)):
        seeds.clear()
        generate_samples(None, stage)
        first = list(seeds)
        assert len(set(first)) == len(prompts)  # a different seed for every prompt
        seeds.clear()
        generate_samples(None, stage)
        assert seeds == first == [1234 + i for i in range(len(prompts))]  # same at every step
