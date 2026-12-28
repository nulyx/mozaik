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
