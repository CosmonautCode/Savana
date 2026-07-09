"""InterfaceService: Rich-based menu loop and view dispatch."""

from __future__ import annotations

from app.config import AppSettings
from app.interface_service.views import (
    chat,
    main_menu,
    make_console,
    resume_picker,
    train_setup,
    training_run,
)


class InterfaceService:
    """Open the Savana interface. Optionally jump to a specific view."""

    def __init__(self, settings: AppSettings):
        self.settings = settings
        self.console = make_console()

    def run(self, initial: str = "main") -> None:
        """`initial` is one of: main, chat, train, resume."""
        if initial == "chat":
            chat.run(self.console, self.settings)
            return
        if initial == "train":
            self._run_training_flow(train_setup.show)
            return
        if initial == "resume":
            self._run_training_flow(resume_picker.show)
            return
        self._main_loop()

    def _main_loop(self) -> None:
        while True:
            choice = main_menu.show(self.console, self.settings)
            if choice == "chat":
                chat.run(self.console, self.settings)
            elif choice == "train":
                self._run_training_flow(train_setup.show)
            elif choice == "resume":
                self._run_training_flow(resume_picker.show)
            elif choice == "quit":
                break

    def _run_training_flow(self, picker) -> None:
        stage = picker(self.console, self.settings)
        if stage:
            training_run.run(self.console, self.settings, stage)
