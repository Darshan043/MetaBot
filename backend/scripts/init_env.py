"""Create .env from .env.example with a generated admin password and secret key.

Never overwrites an existing .env.
"""

import secrets
from pathlib import Path

from cryptography.fernet import Fernet

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    target = ROOT / ".env"
    if target.exists():
        print(f"{target} already exists; nothing changed.")
        return
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    text = text.replace("ADMIN_PASSWORD=\n", f"ADMIN_PASSWORD={secrets.token_urlsafe(15)}\n")
    text = text.replace("SECRET_KEY=\n", f"SECRET_KEY={Fernet.generate_key().decode()}\n")
    target.write_text(text, encoding="utf-8")
    print(f"Created {target}. The admin password is the ADMIN_PASSWORD line in it.")


if __name__ == "__main__":
    main()
