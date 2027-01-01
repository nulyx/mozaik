"""``scripts/sft/chat.py``: interactive chat with the SFT model."""

from __future__ import annotations

import argparse

from mozaik.cli import (
    PROFILES,
    add_common_args,
    add_model_args,
    add_sampling_args,
    load_generator,
    resolve_checkpoint,
    sampling_kwargs,
    seed_everything,
    stop_cleanly,
)

HELP = """Komutlar:
  /clear              konuşmayı sıfırla
  /system <metin>     sistem mesajını değiştir
  /set anahtar=değer  örnekleme ayarı (ör. /set temperature=0.5)
  /save <dosya>       konuşmayı JSON olarak kaydet
  /quit               çık"""


def _parse_setting(raw: str):
    raw = raw.strip()
    low = raw.lower()
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    return float(raw) if any(c in raw for c in ".eE") else int(raw)


@stop_cleanly()
def main(profile_name: str = "sft", argv: list[str] | None = None) -> None:
    from mozaik.inference import ChatSession, stop_mark

    profile = PROFILES[profile_name]
    parser = argparse.ArgumentParser(description=f"{profile.title} ile etkileşimli sohbet.")
    add_model_args(parser, profile)
    parser.add_argument("--system", help="system prompt (default: the built-in Mozaik prompt)")
    add_sampling_args(parser)
    add_common_args(parser)
    args = parser.parse_args(argv)
    seed_everything(args.seed)
    _, checkpoint = resolve_checkpoint(args)
    session = ChatSession(
        load_generator(checkpoint, args.device, args.precision, compile=args.compile),
        args.system,
        args.max_bytes,
        **sampling_kwargs(args),
    )
    print(f"{profile.title} · {checkpoint.name}\n{HELP}")
    while True:
        try:
            text = input("\nSen: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not text:
            continue
        if text.startswith("/"):
            cmd, _, rest = text.partition(" ")
            if cmd == "/quit":
                return
            if cmd == "/clear":
                session.reset()
                print("(konuşma sıfırlandı)")
            elif cmd == "/system":
                session.set_system(rest or None)
                print("(sistem mesajı değişti)")
            elif cmd == "/set" and "=" in rest:
                key, _, value = rest.partition("=")
                try:
                    parsed = _parse_setting(value)
                    session.set(**{key.strip(): parsed})
                except ValueError as exc:
                    print(f"(geçersiz ayar: {exc})")
                else:
                    print(f"({key.strip()} = {parsed})")
            elif cmd == "/save" and rest:
                session.save(rest)
                print(f"(kaydedildi: {rest})")
            else:
                print(HELP)
            continue
        print("Mozaik: ", end="", flush=True)
        try:
            for piece in session.ask(text):
                print(piece, end="", flush=True)
        except ValueError as exc:
            print(f"(hata: {exc})")
            continue
        print(f" {stop_mark(session.last_stop)}")
