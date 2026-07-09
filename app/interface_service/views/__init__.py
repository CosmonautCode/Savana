"""Rich-based views: menu, chat, train wizard, resume picker, training run."""

from app.interface_service.views import (
    chat,
    main_menu,
    resume_picker,
    train_setup,
    training_run,
)
from app.interface_service.views.theme import BRAND, make_console

__all__ = [
    "BRAND",
    "chat",
    "main_menu",
    "make_console",
    "resume_picker",
    "train_setup",
    "training_run",
]
